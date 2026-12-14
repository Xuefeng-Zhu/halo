"""Gemma's softcapped projection and label loss in token tiles, including SFT metric sums."""

from importlib.util import find_spec

import torch
import torch.nn.functional as F
from transformers.loss import loss_utils
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

if find_spec("triton") is not None:
    from halo.kernels import gemma_softcap
else:
    gemma_softcap = None


def _cross_entropy(scores: torch.Tensor, targets: torch.Tensor, reduction: str) -> torch.Tensor:
    # Share the selected Transformers CE, including Halo's scoped Liger implementation.
    return loss_utils.nn.functional.cross_entropy(
        scores, targets, reduction=reduction, ignore_index=LABEL_IGNORE_INDEX
    )


class _SoftcapProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, cap, chunk_size):
        blocks, losses, hits, entropies = [], [], [], []
        ctx.fused = (
            gemma_softcap is not None
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(hidden.device) == (9, 0)
            and chunk_size <= 65535
            and weight.shape[0] * chunk_size < 2**31
        )
        for x, y in zip(hidden.split(chunk_size), targets.split(chunk_size), strict=True):
            # Gemma rounds each of these three operations in the model dtype.
            if ctx.fused:
                bounded, logits = gemma_softcap.softcap_forward(F.linear(x, weight), cap)
            else:
                bounded = torch.tanh(F.linear(x, weight) / cap)
                logits = bounded * cap
            hits.append((logits.argmax(-1) == y).sum())
            entropies.append(entropy_from_logits(logits))
            if ctx.fused:
                peak, mass, loss = gemma_softcap.loss_rows(logits, y)
            else:
                z = logits.float()
                peak = z.amax(dim=-1)
                mass = torch.exp(z - peak[:, None]).sum(dim=-1)
                loss = peak - z.gather(1, y[:, None]).flatten() + mass.log()
            # Save the two BF16 planes and two FP32 numbers per row. No FP32
            # vocabulary plane or computed gradient lives across tile boundaries.
            blocks.extend((bounded, logits, peak, mass))
            losses.append(loss.sum())
        ctx.cap = cap
        ctx.save_for_backward(hidden, weight, targets, *blocks)
        correct, entropy = torch.stack(hits).sum(), torch.cat(entropies).sum()
        ctx.mark_non_differentiable(correct, entropy)
        return torch.stack(losses).sum(), correct, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output, _hits, _entropy):
        hidden, weight, targets, *blocks = ctx.saved_tensors
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            # Only one weight-gradient GEMM. Repeated BF16 additions of partial
            # weight gradients would round at every tile boundary.
            dz = hidden.new_empty(hidden.size(0), weight.size(0))
            start = 0
            for i in range(0, len(blocks), 4):
                bounded, logits, peak, mass = blocks[i : i + 4]
                end = start + len(logits)
                y = targets[start:end]
                if ctx.fused:
                    gemma_softcap.loss_backward(
                        logits, bounded, y, peak, mass, grad_output, ctx.cap, dz[start:end]
                    )
                else:
                    g = torch.exp(logits.float() - peak[:, None]) / mass[:, None]
                    g[torch.arange(len(y), device=g.device), y] -= 1.0
                    dy = (g * grad_output).to(hidden.dtype) * ctx.cap
                    dz[start:end].copy_(torch.ops.aten.tanh_backward.default(dy, bounded) / ctx.cap)
                start = end
            dh = dz @ weight if ctx.needs_input_grad[0] else None
            dw = dz.T @ hidden if ctx.needs_input_grad[1] else None
        return dh, dw, None, None, None


def supervised_rows(labels):
    """Apply the causal shift per row and select once for both loss and metrics."""
    targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:].reshape(-1)
    mask = targets != LABEL_IGNORE_INDEX
    return targets, mask.nonzero().flatten(), mask.sum()


def gemma_sft_loss(hidden, weight, labels, softcap, num_items_in_batch, *, chunk_size=1024, selection=None):
    """Return first-order causal loss, correct predictions, entropy sum and active count.

    Shift within each sample. An explicit item count is the caller's distributed denominator.
    """
    if hidden.ndim != 3 or labels.shape != hidden.shape[:2] or labels.dtype != torch.long:
        raise ValueError("Gemma SFT needs one integer label for each batch and sequence position.")
    if weight.ndim != 2 or hidden.size(-1) != weight.size(1) or hidden.dtype != weight.dtype:
        raise ValueError("Expected a projection weight matching the hidden width and dtype.")
    if not softcap or chunk_size < 1:
        raise ValueError("Use the original head without a softcap or provide a positive tile size.")
    targets, rows, count = supervised_rows(labels.to(hidden.device)) if selection is None else selection
    if isinstance(num_items_in_batch, torch.Tensor):
        num_items_in_batch = num_items_in_batch.to(hidden.device)
    if not rows.numel():
        # Preserve mean-of-empty and explicit-zero semantics of the installed loss.
        scores = hidden.new_zeros(1, weight.size(0), dtype=torch.float32)
        loss = _cross_entropy(
            scores, targets.new_full((1,), LABEL_IGNORE_INDEX), "mean" if num_items_in_batch is None else "sum"
        )
        if num_items_in_batch is not None:
            loss = loss / num_items_in_batch
        loss = loss + hidden[:, :0].float().sum() + weight[:0].float().sum()
        return loss, hidden.new_zeros((), dtype=torch.long), hidden.new_zeros(()), count
    x = hidden.flatten(0, 1).index_select(0, rows)
    total, correct, entropy = _SoftcapProjection.apply(x, weight, targets.index_select(0, rows), softcap, chunk_size)
    return total / (rows.numel() if num_items_in_batch is None else num_items_in_batch), correct, entropy, count
