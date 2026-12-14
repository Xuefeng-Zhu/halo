#!/usr/bin/env python
"""Gemma4 retains the resident path below budget and preserves the upstream layer hooks."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.expert_parallel.families import gemma4
from tests.common.fake_cuda import CudaLike, fake_gpu


def test_budget_scales_with_tokens_width_and_device_capacity():
    config = SimpleNamespace(
        num_hidden_layers=30, hidden_size=2816, vocab_size=262144, top_k_experts=8, moe_intermediate_size=704
    )
    gpu = 140 * 2**30
    plan = gemma4.offloaded_layers
    assert plan(config, 0, gpu) == plan(config, 4096, gpu) == 0
    middle = plan(config, 7800, gpu)
    assert 0 < middle < plan(config, 15800, gpu) <= config.num_hidden_layers
    assert plan(config, 7800, 2 * gpu) < middle
    config.top_k_experts *= 2
    assert plan(config, 7800, gpu) > middle


def test_activation_allowance_uses_only_one_complete_controller(tmp_path):
    allowance = gemma4._activation_allowance
    assert allowance(tmp_path, 2048) == 0
    legacy = tmp_path / "memory"
    legacy.mkdir()
    (legacy / "memory.limit_in_bytes").write_text("1152")
    assert allowance(tmp_path, 2048) == 0
    (legacy / "memory.usage_in_bytes").write_text("128")
    assert allowance(tmp_path, 2048) == 384
    assert allowance(tmp_path, 512) == 192
    assert allowance(tmp_path, 0) == 0

    (tmp_path / "memory.max").write_text("640")
    assert allowance(tmp_path, 2048) == 0
    (tmp_path / "memory.current").write_text("128")
    assert allowance(tmp_path, 2048) == 192
    for value in ("-1", "bad", "1024"):
        (tmp_path / "memory.current").write_text(value)
        assert allowance(tmp_path, 2048) == 0
    (tmp_path / "memory.max").write_text("max")
    assert allowance(tmp_path, 2048) == 768


def test_cpu_store_preserves_aliases_and_gradients():
    dense = nn.Linear(8, 5, bias=False)
    x = torch.randn(4, 8, requires_grad=True)
    store = gemma4.ActivationStore(dense, 0)
    with store:
        assert store.pack(dense.weight.t()).untyped_storage() is dense.weight.untyped_storage()
        result = dense(x).sum()
    result.backward()
    torch.testing.assert_close(x.grad, dense.weight.detach().sum(0).expand_as(x))
    torch.testing.assert_close(dense.weight.grad, x.detach().sum(0).expand_as(dense.weight))
    assert not store.copied and not store.weights


def test_layer_wrapper_preserves_explicit_checkpoint_and_avoids_nested_hooks():
    class Decoder(GradientCheckpointingLayer):
        def forward(self, hidden_states):
            return hidden_states.square()

    gemma4._install_store(Decoder)
    installed = Decoder.forward
    gemma4._install_store(Decoder)
    assert Decoder.forward is installed
    layer = Decoder()
    x = torch.randn(3, requires_grad=True)
    called = []
    layer.gradient_checkpointing = True

    def checkpointed(function, *args):
        called.append(True)
        return function(*args)

    layer._gradient_checkpointing_func = checkpointed
    with patch.object(gemma4, "ActivationStore", side_effect=AssertionError("unexpected store")):
        layer(x).sum().backward()
    assert called == [True]
    torch.testing.assert_close(x.grad, 2 * x)


def test_offload_requires_single_trainable_bf16_expert_pair(monkeypatch):
    x = torch.empty(2, 5, 8, dtype=torch.bfloat16).as_subclass(CudaLike)
    experts = Mock(spec=gemma4.EPGemma4MoELayer)
    experts.ep_config = SimpleNamespace(
        stage_world_size=2,
        ep_size=2,
        expert_tp_size=1,
        num_ep_groups=1,
        node_local=True,
        fp32_experts=False,
        fp32_router=False,
        experts_fsdp_managed=False,
        expert_lora=None,
    )
    experts._lowp = None
    experts._use_grouped_mm = True
    experts.gate_up_proj = nn.Parameter(torch.empty(2, 8, 16, dtype=x.dtype))
    experts.down_proj = nn.Parameter(torch.empty(2, 8, 8, dtype=x.dtype))
    attn = type("Gemma4TextAttention", (), {})()
    attn.head_dim = 4
    attn.q_proj = nn.Linear(8, 8, bias=False, dtype=x.dtype)
    layer = SimpleNamespace(
        training=True,
        gradient_checkpointing=False,
        config=SimpleNamespace(num_attention_heads=2),
        experts=experts,
        self_attn=attn,
    )
    monkeypatch.setattr(gemma4, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with fake_gpu((9, 0), 232448):
        assert gemma4._eligible(layer, x)
        assert not gemma4._eligible(layer, x.half())
        with torch.no_grad():
            assert not gemma4._eligible(layer, x)
        for attr, value in (
            ("stage_world_size", 4),
            ("num_ep_groups", 2),
            ("fp32_experts", True),
            ("expert_tp_size", 2),
            ("expert_lora", object()),
        ):
            with patch.object(experts.ep_config, attr, value):
                assert not gemma4._eligible(layer, x)
        with patch.object(layer, "gradient_checkpointing", True):
            assert not gemma4._eligible(layer, x)
        with patch.object(gemma4, "get_global_world_size", return_value=4):
            assert not gemma4._eligible(layer, x)
        experts.down_proj.requires_grad_(False)
        assert not gemma4._eligible(layer, x)
        experts.down_proj.requires_grad_(True)
    with fake_gpu((10, 0), 232448):
        assert not gemma4._eligible(layer, x)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
