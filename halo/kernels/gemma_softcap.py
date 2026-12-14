"""BF16 softcap, blockwise log-sum-exp and the combined CE and softcap derivative."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.kernels.lowp.fake_quant_triton import mul_rn

_LOG2_E = tl.constexpr(1.4426950408889634)


@triton.jit
def _rounded(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _forward(Z, T, LOGITS, n, cap, inv_cap, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(Z + i, i < n, 0.0).to(tl.float32)
    a = _rounded(mul_rn(z, inv_cap))
    # For this range tanh(a) rounds back to a. Preserve signed zero and denormals
    # even if libdevice flushes inputs.
    t = _rounded(tl.where(tl.abs(a) < 1.0e-12, a, libdevice.tanh(a)))
    tl.store(T + i, t.to(tl.bfloat16), i < n)
    tl.store(LOGITS + i, mul_rn(t, cap).to(tl.bfloat16), i < n)


def softcap_forward(z, cap):
    assert z.is_contiguous() and z.dtype == torch.bfloat16 and 0 < z.numel() < 2**31
    t = torch.empty_like(z)
    logits = torch.empty_like(t)
    _forward[(triton.cdiv(z.numel(), 1024),)](z, t, logits, z.numel(), float(cap), 1.0 / cap, BLOCK=1024)
    return t, logits


@triton.jit
def _mass_kernel(scores, maxima, sums, VOCAB: tl.constexpr, WIDTH: tl.constexpr):
    block, row = tl.program_id(0), tl.program_id(1)
    col = block * WIDTH + tl.arange(0, WIDTH)
    values = tl.load(scores + row * VOCAB + col, col < VOCAB, -float("inf")).to(tl.float32)
    peak = tl.max(values, axis=0)
    mass = tl.sum(tl.exp2((values - peak) * _LOG2_E), axis=0)
    index = row * tl.num_programs(0) + block
    tl.store(maxima + index, peak)
    tl.store(sums + index, mass)


@triton.jit
def _row_kernel(
    target_scores,
    maxima,
    sums,
    peak_out,
    mass_out,
    loss_out,
    BLOCKS: tl.constexpr,
    PADDED: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.arange(0, PADDED)
    ids = row * BLOCKS + block
    maxima_local = tl.load(maxima + ids, block < BLOCKS, -float("inf"))
    mass_local = tl.load(sums + ids, block < BLOCKS, 0.0)
    peak = tl.max(maxima_local, axis=0)
    mass = tl.sum(mass_local * tl.exp2((maxima_local - peak) * _LOG2_E), axis=0)
    log_mass = tl.log(mass)
    score = tl.load(target_scores + row).to(tl.float32)
    tl.store(peak_out + row, peak)
    tl.store(mass_out + row, mass)
    tl.store(loss_out + row, (peak - score) + log_mass)


@triton.jit
def _gradient_kernel(
    scores, bounded, labels, peak, mass, upstream, out, cap, inv_cap, VOCAB: tl.constexpr, WIDTH: tl.constexpr
):
    block, row = tl.program_id(0), tl.program_id(1)
    col = block * WIDTH + tl.arange(0, WIDTH)
    idx = row * VOCAB + col
    score = tl.load(scores + idx, col < VOCAB, 0.0).to(tl.float32)
    t = tl.load(bounded + idx, col < VOCAB, 0.0).to(tl.float32)
    target = tl.load(labels + row)
    m = tl.load(peak + row)
    normalizer = tl.load(mass + row)
    scale = tl.load(upstream)
    # The first normalized probability of the loss path. Only the coefficient
    # of the target changes. Scale in FP32 before any BF16 conversion.
    # Match the FP32 exp2 and division order of Halo's Liger CE. Folding
    # log(mass) into the exponent can flip BF16 ties before tanh_backward.
    p = tl.exp2((score - m) * _LOG2_E) / normalizer
    g = p - (col == target).to(tl.float32)
    dy = _rounded(mul_rn(_rounded(mul_rn(g, scale)), cap))
    # Hopper aten.tanh_backward rounds both multiply and subtract to BF16.
    deriv = _rounded(1.0 - _rounded(mul_rn(t, t)))
    dt = _rounded(mul_rn(dy, deriv))
    tl.store(out + idx, mul_rn(dt, inv_cap).to(tl.bfloat16), col < VOCAB)


def loss_rows(scores, targets):
    n, vocab = scores.shape
    assert 0 < scores.numel() < 2**31 and n <= 65535
    assert scores.dtype == torch.bfloat16 and scores.is_contiguous()
    assert targets.shape == (n,) and targets.dtype == torch.int64 and targets.is_contiguous()
    width = min(4096, max(32, triton.next_power_of_2(vocab)))
    blocks = triton.cdiv(vocab, width)
    maxima = scores.new_empty(n, blocks, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    peak, mass, losses = [maxima.new_empty(n) for _ in range(3)]
    _mass_kernel[(blocks, n)](scores, maxima, sums, VOCAB=vocab, WIDTH=width, num_warps=32 if blocks == 1 else 4)
    # gather checks the class indices, including malformed negative labels.
    target_scores = scores.gather(1, targets[:, None])
    _row_kernel[(n,)](
        target_scores,
        maxima,
        sums,
        peak,
        mass,
        losses,
        BLOCKS=blocks,
        PADDED=max(32, triton.next_power_of_2(blocks)),
        num_warps=1,
    )
    return peak, mass, losses


def loss_backward(scores, bounded, targets, peak, mass, grad_output, cap, out):
    """Form the normalized derivative once and keep BF16 rounding at each softcap boundary."""
    vocab = scores.size(1)
    _gradient_kernel[(triton.cdiv(vocab, 1024), len(scores))](
        scores,
        bounded,
        targets,
        peak,
        mass,
        grad_output,
        out,
        float(cap),
        1.0 / cap,
        VOCAB=vocab,
        WIDTH=1024,
        num_warps=4,
    )
