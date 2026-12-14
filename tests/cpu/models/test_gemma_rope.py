"""The Gemma 4 rotary replacement stays local to the family and defers unsupported calls to Transformers."""

import inspect
from unittest.mock import Mock

import pytest
import torch
from transformers import Gemma4Config, Gemma4TextConfig, LlamaConfig
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.llama import modeling_llama

from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention import gemma_rope


def test_only_gemma4_registers_once_on_hopper(monkeypatch):
    register = Mock()
    monkeypatch.setattr(gemma_rope, "register_kernel_warmup", register)
    monkeypatch.setattr(gemma_rope, "is_hopper_gpu", lambda: False)
    stock = gemma_rope._stock_rope
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", stock)
    llama = modeling_llama.apply_rotary_pos_emb
    text = Gemma4TextConfig()
    composite = Gemma4Config(text_config=text)
    monkeypatch.setenv("HALO_GEMMA_ROPE", "1")
    apply_family_patches(composite, None)
    monkeypatch.setattr(gemma_rope, "is_hopper_gpu", lambda: True)
    apply_family_patches(LlamaConfig(), None)
    monkeypatch.setenv("HALO_GEMMA_ROPE", "0")
    apply_family_patches(text, None)
    register.assert_not_called()
    assert modeling_gemma4.apply_rotary_pos_emb is stock
    monkeypatch.setenv("HALO_GEMMA_ROPE", "1")
    apply_family_patches(composite, None)
    patched = modeling_gemma4.apply_rotary_pos_emb
    assert patched is not stock and inspect.signature(patched) == inspect.signature(stock)
    apply_family_patches(text, None)
    register.assert_called_once_with(gemma_rope._warm_rope)
    assert modeling_gemma4.apply_rotary_pos_emb is patched
    assert modeling_llama.apply_rotary_pos_emb is llama
    other = Mock()
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", other)
    apply_family_patches(text, None)
    assert modeling_gemma4.apply_rotary_pos_emb is other


@pytest.mark.parametrize("axis", [1, 2])
def test_cpu_keeps_input_and_table_gradients(axis):
    x = torch.randn(2, 7, 8, 256, dtype=torch.bfloat16)
    if axis == 1:
        x = x.transpose(1, 2)
    tables = [torch.randn(1, 7, 256, dtype=x.dtype) for _ in range(2)]
    inputs = [v.requires_grad_() for v in [x, *tables]]
    upstream = torch.randn_like(x)

    def run(fn):
        y = fn(x=x, cos=tables[0], sin=tables[1], unsqueeze_dim=axis)
        return y, *torch.autograd.grad(y, inputs, upstream)

    torch.testing.assert_close(run(gemma_rope._text_rope), run(gemma_rope._stock_rope), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
