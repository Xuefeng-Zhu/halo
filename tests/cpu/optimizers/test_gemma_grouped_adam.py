#!/usr/bin/env python
"""The Gemma 4 MoE launch width on Hopper stays local to the trainer's optimizer."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig

from halo.optimizers import adamw_bf16 as adam

_WIDTH = adam._MAX_TENSORS_PER_LAUNCH
_ARGS = SimpleNamespace(weight_decay=0.01, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8)


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self):
        return True


@pytest.fixture(autouse=True)
def _device(monkeypatch):
    adam._tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    yield
    adam._tensors_per_launch.cache_clear()


def _model(count=_WIDTH):
    model = nn.ParameterList(_CudaParameter(torch.zeros(16, dtype=torch.bfloat16)) for _ in range(count))
    text = Gemma4TextConfig(enable_moe_block=True, num_experts=8, top_k_experts=2)
    model.config = Gemma4Config(text_config=text)
    return model


def test_grouped_and_direct_optimizers_share_a_device_without_sharing_their_width(monkeypatch, caplog):
    model = _model(_WIDTH + 1)
    device = model[0].device
    assert adam._tensors_per_launch(device) == 1
    with caplog.at_level("INFO", logger=adam.logger.name):
        grouped = adam.adamw_bf16_optimizer_from_args(model, _ARGS, ["0"])
    assert f"up to {_WIDTH} per launch" in caplog.text
    direct = adam.AdamWBF16(model.named_parameters())
    launches = []

    def record(updates, index, hparams, num_programs, grad_scale, skip, table_size):
        launches.append((len(updates), table_size, tuple(update.seed for update in updates)))

    monkeypatch.setattr(adam, "_launch_fused", record)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    for p in model:
        p.grad = torch.ones_like(p)
    grouped.step()
    assert [(n, width) for n, width, _ in launches] == [(_WIDTH, _WIDTH), (1, _WIDTH)]
    seeds = [seed for _, _, group in launches for seed in group]
    launches.clear()
    direct.step()
    assert launches == [(1, 1, (seed,)) for seed in seeds]
    assert adam._tensors_per_launch(device) == 1


@pytest.mark.parametrize("case", ["other", "dense", "no_experts", "small", "mixed", "non_hopper"])
def test_outside_the_hopper_gate_keeps_single_launches(monkeypatch, case):
    model = _model()
    if case == "other":
        model.config = SimpleNamespace(model_type="other", enable_moe_block=True, num_experts=8)
    elif case == "dense":
        model.config.get_text_config().enable_moe_block = False
    elif case == "no_experts":
        model.config.get_text_config().num_experts = None
    elif case == "small":
        model[-1].requires_grad_(False)
    elif case == "mixed":
        model.append(_CudaParameter(torch.zeros(16, dtype=torch.float32)))
    elif case == "non_hopper":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    optimizer = adam.adamw_bf16_optimizer_from_args(model, _ARGS, [])
    assert optimizer._launch_width(model[0].device) == 1


def test_text_config_on_non_logging_rank(monkeypatch):
    model = _model()
    model.config = model.config.get_text_config()
    monkeypatch.setattr(adam, "is_global_main_process", lambda: False)
    optimizer = adam.adamw_bf16_optimizer_from_args(model, _ARGS, [])
    assert optimizer._launch_width(model[0].device) == _WIDTH


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
