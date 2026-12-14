"""Gemma 4 half-split BF16 rotary embeddings, one launch per projection and direction."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn


@triton.jit
def _product(x, y):
    # Each torch.mul rounds separately, before the two products meet.
    return mul_rn(x, y).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _add(x, y):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [x, y], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _negative(x):
    return tl.inline_asm_elementwise("neg.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


# Each width has one binary per direction across lengths, table broadcasts and attention gradient layouts.
@triton.jit(
    do_not_specialize=["seq", "stride_b", "stride_s", "stride_h", "table_stride_b"],
    do_not_specialize_on_alignment=["x_ptr", "cos_ptr", "sin_ptr"],
)
def _rope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    seq,
    stride_b,
    stride_s,
    stride_h,
    table_stride_b,
    HALF: tl.constexpr,
    GROUP: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    token = tl.program_id(0)
    batch, pos = token // seq, token % seq
    heads = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    cols = tl.arange(0, HALF)
    table = batch * table_stride_b + pos * (2 * HALF) + cols
    c0 = tl.broadcast_to(tl.load(cos_ptr + table).to(tl.float32)[None, :], (GROUP, HALF))
    c1 = tl.broadcast_to(tl.load(cos_ptr + table + HALF).to(tl.float32)[None, :], (GROUP, HALF))
    s0 = tl.broadcast_to(tl.load(sin_ptr + table).to(tl.float32)[None, :], (GROUP, HALF))
    s1 = tl.broadcast_to(tl.load(sin_ptr + table + HALF).to(tl.float32)[None, :], (GROUP, HALF))
    base = batch * stride_b + pos * stride_s + heads[:, None] * stride_h + cols[None, :]
    x0 = tl.load(x_ptr + base).to(tl.float32)
    x1 = tl.load(x_ptr + base + HALF).to(tl.float32)
    if BACKWARD:
        # Each SliceBackward pads its other half with +0. The add preserves the sign of zero after accumulation.
        zero = tl.full((GROUP, HALF), 0.0, tl.float32)
        a = _add(_product(x1, s1), zero)
        b = _add(_negative(_product(x0, s0)), zero)
    else:
        a = _product(_negative(x1), s0)
        b = _product(x0, s1)
    out = (token * tl.num_programs(1) * GROUP + heads[:, None]) * (2 * HALF) + cols[None, :]
    tl.store(out_ptr + out, _add(_product(x0, c0), a).to(tl.bfloat16))
    tl.store(out_ptr + out + HALF, _add(_product(x1, c1), b).to(tl.bfloat16))


def _rotate(x, cos, sin, *, backward):
    batch, seq, heads, width = x.shape
    group = 1024 // width
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _rope_kernel[(batch * seq, heads // group)](
        x,
        cos,
        sin,
        out,
        seq,
        *x.stride()[:3],
        0 if cos.size(0) == 1 else seq * width,
        HALF=width // 2,
        GROUP=group,
        BACKWARD=backward,
        num_warps=4,
    )
    return out


class GemmaRope(torch.autograd.Function):
    """BF16 contiguous [batch, sequence, heads, width] with fixed cos/sin tables and whole groups of heads."""

    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(x, cos, sin, backward=False)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        if (
            torch.is_grad_enabled()
            or type(grad) is not torch.Tensor
            or grad.is_neg()
            or not (grad.is_contiguous() or grad.transpose(1, 2).is_contiguous())
        ):
            # Keep higher derivatives and arbitrary view layouts in PyTorch.
            left, right = (grad * sin.unsqueeze(2)).chunk(2, dim=-1)
            dx = grad * cos.unsqueeze(2) + torch.cat((right + 0.0, -left + 0.0), dim=-1)
        else:
            dx = _rotate(grad, cos, sin, backward=True)
        return dx, None, None
