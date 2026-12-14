"""EP2 expert gradient averaging and local L2 norm in one pass over the BF16 gradients."""

import functools

import torch

# Match PyTorch 2.11's aligned CUDA foreach L2 reduction (ForeachReduceOp.cu and MultiTensorApply.cuh).
# The norm must see the BF16 value the optimizer will read, including subnormal rounding.
_CHUNK = 65536
_THREADS = 512
_SOURCE = r"""
__device__ float block_sum(float x) {
    __shared__ float warps[16];
    const unsigned tid = threadIdx.x;
    for (int delta = 16; delta; delta >>= 1)
        x += __shfl_down_sync(0xffffffff, x, delta);
    if (!(tid & 31)) warps[tid / 32] = x;
    __syncthreads();
    if (tid < 32) {
        x = tid < 16 ? warps[tid] : 0.f;
        for (int delta = 16; delta; delta >>= 1)
            x += __shfl_down_sync(0xffffffff, x, delta);
    }
    return x;
}

extern "C" __global__ void average_chunks(ushort4 *grad, int groups, float *partial) {
    constexpr int width = 65536 / 4;
    const int start = blockIdx.x * width;
    const int end = min(start + width, groups);
    float accum[4] = {};
    #pragma unroll 4
    for (int i = start + threadIdx.x; i < end; i += 512) {
        ushort4 v = grad[i];
        unsigned short lanes[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = __uint_as_float(unsigned(lanes[j]) << 16) * 0.5f;
            asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(lanes[j]) : "f"(x));
            float rounded = __uint_as_float(unsigned(lanes[j]) << 16);
            accum[j] += rounded * rounded;
        }
        grad[i] = make_ushort4(lanes[0], lanes[1], lanes[2], lanes[3]);
    }
    float sum = block_sum(accum[0] + accum[1] + accum[2] + accum[3]);
    if (!threadIdx.x) partial[blockIdx.x] = sum;
}

extern "C" __global__ void tensor_norms(const float *partial, int stride, float *norms) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < stride; i += 512)
        sum += partial[(long long)blockIdx.x * stride + i];
    float total = block_sum(sum);
    if (!threadIdx.x) norms[blockIdx.x] = sqrtf(total);
}
"""


@functools.cache
def _kernels(device: torch.device):
    with torch.cuda.device(device):
        return tuple(torch.cuda._compile_kernel(_SOURCE, name) for name in ("average_chunks", "tensor_norms"))


def _supported(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.__version__.startswith("2.11.")
        and torch.version.cuda is not None
        and torch.cuda.get_device_capability(device) == (9, 0)
        and hasattr(torch.cuda, "_compile_kernel")
    )


def halve_and_norm_sq_(grads: list[torch.Tensor]) -> torch.Tensor | None:
    """Return the local squared norm after halving in place, or None without any writes on unsupported inputs."""
    if not grads or not _supported(grads[0].device):
        return None
    device = grads[0].device
    spans = []
    for grad in grads:
        if (
            type(grad) is not torch.Tensor
            or grad.device != device
            or grad.dtype != torch.bfloat16
            or grad.requires_grad
            or grad.layout != torch.strided
            or not grad.is_contiguous()
            or grad.is_neg()
            or grad.is_inference()
            or grad.numel() < _CHUNK
            or grad.numel() % 4
            or grad.numel() >= 2**31
            or grad.data_ptr() % 8
        ):
            return None
        spans.append((grad.data_ptr(), grad.data_ptr() + grad.nbytes))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:], strict=False)):
        return None
    with torch.cuda.device(device):
        average, finish = _kernels(device)
        chunks = [(g.numel() + _CHUNK - 1) // _CHUNK for g in grads]
        stride = max(chunks)
        partial = torch.zeros((len(grads), stride), dtype=torch.float32, device=device)
        norms = torch.empty(len(grads), dtype=torch.float32, device=device)
        for grad, count, row in zip(grads, chunks, partial.unbind(), strict=True):
            average(grid=(count, 1, 1), block=(_THREADS, 1, 1), args=[grad, grad.numel() // 4, row])
            torch.autograd.graph.increment_version(grad)
        finish(grid=(len(grads), 1, 1), block=(_THREADS, 1, 1), args=[partial, stride, norms])
        return torch.linalg.vector_norm(norms).pow(2)


def warmup_expert_norm(device: torch.device) -> bool:
    """Compile and launch both kernels before the first backward."""
    if not _supported(device):
        return False
    sample = torch.zeros(_CHUNK, device=device, dtype=torch.bfloat16)
    return halve_and_norm_sq_([sample]) is not None
