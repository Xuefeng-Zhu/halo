"""Private loss-only calls must preserve the public Gemma forward and the SFT metric weights."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers import sft
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.world_metrics import fake_world


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(3, 11, bias=False)
        self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(final_logit_softcapping=30))

    def forward(self, **kwargs):
        return kwargs


def _trainer(monkeypatch):
    monkeypatch.setattr(sft, "Gemma4ForConditionalGeneration", _Model)
    model = _Model()
    setattr(model.config, sft.LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})
    return SimpleNamespace(
        model=model,
        args=SimpleNamespace(use_liger_kernel=False, loss_type="nll", gradient_checkpointing=False),
        aux_loss_enabled=False,
        label_smoother=None,
        compute_loss_func=None,
        parallelism_config=SimpleNamespace(
            stage_world_size=2,
            ep_size=2,
            num_ep_groups=1,
            is_pp_mode=False,
            is_cp_mode=False,
            is_tp_mode=False,
            is_expert_tp_mode=False,
        ),
    )


@pytest.mark.parametrize("flag", ["is_tp_mode", "is_cp_mode", "is_pp_mode", "is_expert_tp_mode", "num_ep_groups"])
def test_parallel_fallback(monkeypatch, flag):
    trainer = _trainer(monkeypatch)
    setattr(trainer.parallelism_config, flag, 2 if flag == "num_ep_groups" else True)
    assert not sft._install_gemma_sft_head(trainer)
    assert "forward" not in vars(trainer.model)


@pytest.mark.parametrize("settings", [{}, {"cross_entropy": True, "fused_linear_cross_entropy": True}])
def test_unpatched_or_already_fused_liger_fallback(monkeypatch, settings):
    trainer = _trainer(monkeypatch)
    setattr(trainer.model.config, sft.LIGER_APPLIED_CONFIG_ATTR, settings)
    assert not sft._install_gemma_sft_head(trainer)


def test_gemma_loss_only_retains_original_forward_on_cpu(monkeypatch):
    trainer = _trainer(monkeypatch)
    assert sft._install_gemma_sft_head(trainer)
    batch = {"input_ids": torch.ones(3, 2, dtype=torch.long), "labels": torch.zeros(3, 2, dtype=torch.long)}
    assert trainer.model(**batch) == batch
    for options in ({"skip_logits": False}, {"pixel_values": torch.zeros(1)}, {"skip_logits": True}):
        call = {**batch, **options}
        assert trainer.model(**call, _gemma_loss_only=True) == call
    assert not sft._install_gemma_sft_head(trainer)


def test_gemma_sums_weighted_by_active_tokens_across_ranks():
    ranks = [WorldMetrics(), WorldMetrics()]
    for metrics, totals in zip(ranks, [(1, 3.0, 1), (2, 4.5, 5)], strict=True):
        ids = torch.ones(2, 4, dtype=torch.long)
        outputs = {"gemma_token_sums": tuple(map(torch.tensor, totals))}
        sft._record_loss_metrics(metrics, outputs, {"input_ids": ids}, ids, None, training=True)
    with fake_world(*ranks):
        got = ranks[0].flush()
    assert got["mean_token_accuracy"] == 0.5
    assert got["entropy"] == 1.25
    assert got["attended_tokens"] == 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
