"""Gemma SFT loss, diagnostics and tied head gradients match the causal full-logits path."""

import pytest
import torch
from torch.nn import functional as F
from trl.trainer.utils import entropy_from_logits

from halo.kernels.gemma_sft import gemma_sft_loss


def _reference(hidden, weight, labels, softcap, denominator):
    logits = F.linear(hidden, weight)
    capped = torch.tanh(logits / softcap) * softcap
    scores, targets = capped[:, :-1], labels[:, 1:]
    mask = targets != -100
    loss = F.cross_entropy(scores.float().flatten(0, 1), targets.flatten(), reduction="sum")
    with torch.no_grad():
        hits = ((scores.argmax(-1) == targets) & mask).sum()
        entropy = (entropy_from_logits(scores) * mask).sum()
    return loss / denominator, hits, entropy, mask.sum()


@pytest.mark.parametrize("dtype,scale", [(torch.bfloat16, 2.0), (torch.bfloat16, 0.5), (torch.float32, 0.37)])
def test_gemma_sft_tied_head_accumulates_across_unequal_microbatches(dtype, scale):
    rng = torch.Generator().manual_seed(139)
    source = torch.randn(3, 14, 16, generator=rng).to(dtype).requires_grad_()
    weight = torch.randn(37, 16, generator=rng).to(dtype).requires_grad_()
    ids = torch.randint(37, (3, 14), generator=rng)
    labels = torch.tensor(
        [
            [35, 6, -100, -100, 1, 9, 13],
            [14, -100, -100, -100, -100, -100, -100],
            [24, -100, 5, 7, 10, -100, 11],
        ]
    )
    denominator = torch.tensor(31)
    with torch.no_grad():
        first = source[0, 0] + weight[ids[0, 0]]
        labels[0, 1] = (torch.tanh(F.linear(first, weight) / 30.0) * 30.0).argmax()

    second = labels.clone()
    second[2, 4] = -100

    def run(score):
        source.grad = weight.grad = None
        metrics = []
        for targets in (labels, second):
            h = (source + F.embedding(ids, weight))[:, ::2]
            loss, correct, entropy, tokens = score(h, weight, targets, 30.0, denominator)
            metrics.append((loss.detach(), correct, entropy, tokens))
            (loss * scale).backward()
        return metrics, source.grad, weight.grad

    ref = run(_reference)
    actual = run(lambda *args: gemma_sft_loss(*args, chunk_size=3))
    assert ref[0][0][1] > 0 and ref[0][0][3] == 8 and ref[0][1][3] == 7
    for got, expected in zip(actual[0], ref[0], strict=True):
        torch.testing.assert_close(got[0], expected[0], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(got[1:], expected[1:])
    torch.testing.assert_close(actual[1], ref[1])
    torch.testing.assert_close(actual[2], ref[2])


@pytest.mark.parametrize("length", [1, 7])
def test_gemma_sft_no_local_targets_contributes_zero_to_world_sum(length):
    hidden = torch.ones(2, length, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.ones(17, 8, dtype=hidden.dtype, requires_grad=True)
    labels = torch.full((2, length), -100)
    if length == 1:
        labels[:, 0] = 1
    loss, hits, entropy, count = gemma_sft_loss(hidden, weight, labels, 30.0, torch.tensor(23), chunk_size=2)
    assert loss == hits == entropy == count == 0
    loss.backward()
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
