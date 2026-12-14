#!/usr/bin/env python
"""Single-group EP on CPU divides every active expert once, then norms only the gradients selected for clipping."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.trainers.parallelism import grad_clipping, grad_sync
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from tests.common.ep_stubs import StubEPLayerBase
from tests.common.parallelism import built_ep_config, make_parallelism_config


def _parameter(grad: float | None) -> nn.Parameter:
    param = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
    if grad is not None:
        param.grad = torch.full_like(param, grad)
    return param


class _Trainer(EPLayersMixin, GradientClippingMixin, GradientSyncMixin):
    def __init__(self):
        self.parallelism_config = make_parallelism_config(world_size=2, gpus_per_node=2, ep_size=2)
        self._ep_config = built_ep_config(self.parallelism_config)
        # The divide sees both ranks. Only the local shard contributes to the norm in these tests.
        self._ep_config.dispatch_ep_group = None
        self.model = StubEPLayerBase()
        self.model.ep_config = self._ep_config
        self.model.gate_proj = _parameter(6)
        self.model.up_proj = _parameter(None)
        self.model.down_proj = _parameter(-24)
        self.model.gate = _parameter(4)
        self.state = SimpleNamespace(global_step=0)
        self.accelerator = SimpleNamespace()
        self._param_id_caches = {}
        self._fsdp_wrapped = False
        self._device_mesh = None
        self._pp_chain_group = None
        self._install_ep_clip()

    def _top_level_model(self):
        return self.model


@pytest.fixture
def cpu_fusion(monkeypatch):
    """Exercise the trainer's reuse decision with a CPU stand-in for the GPU kernel."""
    calls = []

    def halve_and_norm(grads):
        calls.append([id(g) for g in grads])
        return sum(g.div_(2).float().square().sum() for g in grads)

    monkeypatch.setattr(grad_clipping, "warmup_expert_norm", lambda device: True)
    monkeypatch.setattr(grad_sync, "halve_and_norm_sq_", halve_and_norm)
    return calls


def test_cpu_sweep_divides_once_and_preserves_missing_grads():
    trainer = _Trainer()
    layer = trainer.model
    params = list(layer.parameters())
    assert trainer._run_deferred_grad_sweep(clip_params=params) is None
    with pytest.raises(RuntimeError, match="ran twice"):
        trainer._run_deferred_grad_sweep()
    assert layer.gate_proj.grad.item() == 3
    assert layer.up_proj.grad is None
    assert layer.down_proj.grad.item() == -12
    assert layer.gate.grad.item() == 4


def test_full_clip_defers_the_scale_of_the_swept_norm(cpu_fusion):
    trainer = _Trainer()
    layer = trainer.model
    scales = []
    trainer.optimizer = SimpleNamespace(
        param_groups=[{"params": list(layer.parameters())}], defer_grad_scale=scales.append
    )
    norm = trainer.accelerator.clip_grad_norm_(layer.parameters(), 1.0)
    assert cpu_fusion == [[id(layer.gate_proj.grad), id(layer.down_proj.grad)]]
    assert norm.item() == pytest.approx(13)
    (scale,) = scales
    assert scale.item() == pytest.approx(1 / (13 + 1e-6))
    assert layer.gate_proj.grad.item() == 3
    assert layer.up_proj.grad is None
    assert layer.down_proj.grad.item() == -12
    assert layer.gate.grad.item() == 4


def test_partial_clip_excludes_an_expert_from_the_norm_but_still_divides_it(cpu_fusion):
    trainer = _Trainer()
    layer = trainer.model
    norm = trainer.accelerator.clip_grad_norm_([layer.gate_proj, layer.gate], 2.5)
    assert not cpu_fusion
    assert norm.item() == pytest.approx(5)
    assert layer.gate_proj.grad.item() == 1.5
    assert layer.down_proj.grad.item() == -12
    assert layer.gate.grad.item() == 2


def test_reordered_experts_use_the_clip_order_for_the_norm(cpu_fusion):
    trainer = _Trainer()
    layer = trainer.model
    params = list(reversed(list(layer.parameters())))
    norm = trainer.accelerator.clip_grad_norm_(params, 6.5)
    assert not cpu_fusion
    assert norm.item() == pytest.approx(13)
    assert layer.gate_proj.grad.item() == 1.5
    assert layer.down_proj.grad.item() == -6
    assert layer.gate.grad.item() == 2


def test_frozen_expert_with_a_stale_grad_is_neither_divided_nor_clipped(cpu_fusion):
    trainer = _Trainer()
    layer = trainer.model
    layer.down_proj.requires_grad_(False)
    norm = trainer.accelerator.clip_grad_norm_(layer.parameters(), 2.5)
    assert cpu_fusion == [[id(layer.gate_proj.grad)]]
    assert norm.item() == pytest.approx(5)
    assert layer.gate_proj.grad.item() == 1.5
    assert layer.down_proj.grad.item() == -24
    assert layer.gate.grad.item() == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
