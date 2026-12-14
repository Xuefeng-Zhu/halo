"""Gemma 4 text RoPE on Hopper. Only layouts warmed for an actual text attention module use the kernel."""

from functools import wraps

import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.kernels.gemma_rope import GemmaRope
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_stock_rope = modeling_gemma4.apply_rotary_pos_emb
_warmed: set[tuple[torch.device, int]] = set()


def _warm_rope(model):
    for layer in model.modules():
        if not isinstance(layer, modeling_gemma4.Gemma4TextAttention):
            continue
        device, width = layer.q_proj.weight.device, layer.head_dim
        if device.type != "cuda" or width not in (256, 512) or (device, width) in _warmed:
            continue
        if torch.cuda.get_device_capability(device) != (9, 0):
            continue
        with torch.cuda.device(device):
            x = torch.zeros((1, 2, 1024 // width, width), dtype=torch.bfloat16, device=device, requires_grad=True)
            cos = x.new_ones(1, 2, width)
            sin = x.new_zeros(1, 2, width)
            torch.autograd.grad(GemmaRope.apply(x, cos, sin), x, torch.ones_like(x))
        _warmed.add((device, width))


@wraps(_stock_rope)
def _text_rope(x, cos, sin, unsqueeze_dim=1):
    if (
        not torch.compiler.is_compiling()
        and unsqueeze_dim == 2
        and torch.is_grad_enabled()
        and type(x) is type(cos) is type(sin) is torch.Tensor
        and x.requires_grad
        and not cos.requires_grad
        and not sin.requires_grad
        and x.ndim == 4
        and cos.ndim == 3
        and (x.device, x.size(3)) in _warmed
        and x.device.index == torch.cuda.current_device()
        and x.device == cos.device == sin.device
        and x.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and 0 < x.numel() < 2**31
        and x.shape[2:] in ((16, 256), (8, 256), (16, 512), (2, 512))
        and cos.shape == sin.shape
        and cos.size(0) in (1, x.size(0))
        and cos.shape[1:] == (x.size(1), x.size(3))
        and x.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
        and not torch._C._are_functorch_transforms_active()
        and all(not t.is_neg() and torch.autograd.forward_ad.unpack_dual(t).tangent is None for t in (x, cos, sin))
    ):
        return GemmaRope.apply(x, cos, sin)
    return _stock_rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim)


def patch_gemma_rope() -> None:
    """Replace only Gemma 4's own rotary helper, leaving any external replacement in place."""
    if not env_flag("HALO_GEMMA_ROPE", True) or not is_hopper_gpu():
        return
    if modeling_gemma4.apply_rotary_pos_emb is not _stock_rope or _stock_rope.__module__ != modeling_gemma4.__name__:
        return
    verify_upstream_parameters(_stock_rope, ("x", "cos", "sin", "unsqueeze_dim"), "Gemma 4 RoPE")
    register_kernel_warmup(_warm_rope)
    modeling_gemma4.apply_rotary_pos_emb = _text_rope
