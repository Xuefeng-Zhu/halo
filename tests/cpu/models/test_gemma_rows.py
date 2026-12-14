#!/usr/bin/env python
"""Check joined sliding masks, autograd and backend selection with CPU attention stand-ins."""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from halo.models.attention import sdpa_flex_sliding as sliding
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike, fake_gpu

_LENGTH = 256


def _allowed(window):
    pos = torch.arange(_LENGTH)
    distance = pos[:, None] - pos[None, :]
    mask = ((distance >= 0) & (distance < window))[None, None].repeat(3, 1, 1, 1)
    mask[0, 0, 137:, :137] = False  # document boundary within a tile
    mask[1, 0, :, -23:] = False  # right-padded keys
    mask[1, 0, :19] = False  # empty queries inside a partial tile
    mask[2] = False  # all queries empty on one row
    return mask


def _materialize(block, length):
    """Apply full, partial and skipped tiles as the sparse kernel would."""
    pos = torch.arange(length)
    size_q, size_k = block.BLOCK_SIZE
    active = block.to_dense()[0, 0].bool()
    full = torch.zeros_like(active)
    for row, count in enumerate(block.full_kv_num_blocks[0, 0].tolist()):
        full[row, block.full_kv_indices[0, 0, row, :count].long()] = True
    tiles = (pos[:, None] // size_q, pos[None, :] // size_k)
    predicate = block.mask_mod(0, 0, pos[:, None], pos[None, :])
    return full[tiles] | (active[tiles] & predicate)


def test_joined_mask_preserves_documents_padding_and_empty_rows():
    mask = _allowed(131)
    block = sliding._joined_mask(mask, 3, _LENGTH)
    assert sliding._joined_mask(mask, 3, _LENGTH) is block
    expected = torch.block_diag(*mask[:, 0].unbind())
    torch.testing.assert_close(_materialize(block, 3 * _LENGTH), expected)
    hole = mask.clone()
    hole[0, 0, 122, 83:87] = False
    assert sliding._joined_mask(hole, 3, _LENGTH) is None


def _dense(q, k, v, allowed, scaling):
    return F.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=allowed, scale=scaling
    )


@pytest.mark.parametrize("kind", ["explicit", "short", "implicit"])
def test_joined_gradients_match_independent_rows(kind):
    """Use a small CPU projection width and the actual packing, block mask and layout changes."""
    implicit = kind == "implicit"
    window = 131 if kind == "explicit" else _LENGTH
    model = causal_attention(4, 2, 16, 0.25, window)
    rng = torch.Generator().manual_seed(71)
    inputs = tuple(
        torch.randn(3, _LENGTH, h, 16, dtype=torch.float64, generator=rng).transpose(1, 2).requires_grad_()
        for h in (4, 2, 2)
    )
    mask = None if implicit else _allowed(window)
    reference_mask = torch.ones(_LENGTH, _LENGTH, dtype=torch.bool).tril() if implicit else mask
    expected = _dense(*inputs, reference_mask, 0.25).transpose(1, 2)
    upstream = torch.randn(expected.shape, generator=rng, dtype=torch.float64)
    expected_grad = torch.autograd.grad(expected, inputs, upstream)
    seen = []

    def compiled(q, k, v, *, block_mask, scale, enable_gqa, kernel_options):
        assert enable_gqa
        seen.append(tuple(q.shape))
        plain = [t.as_subclass(torch.Tensor) for t in (q, k, v)]
        return _dense(*plain, _materialize(block_mask, q.shape[-2]), scale)

    def fallback(module, q, k, v, attention_mask, **kwargs):
        assert implicit and attention_mask is None
        plain = [t.as_subclass(torch.Tensor) for t in (q, k, v)]
        return _dense(*plain, reference_mask, kwargs["scaling"]).transpose(1, 2), None

    with (
        patch.object(sliding, "_hopper_shape", return_value=True),
        patch.object(sliding, "_compiled_flex", compiled),
        patch.dict(sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": fallback}),
    ):
        got, _ = sliding.flex_sliding_attention(
            model, *(x.as_subclass(CudaLike) for x in inputs), mask, scaling=0.25, sliding_window=window
        )
    assert seen == ([] if implicit else [(1, 4, 3 * _LENGTH, 16)])
    torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-11)
    grads = torch.autograd.grad(got, inputs, upstream)
    for actual, reference in zip(grads, expected_grad, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-11)
        if not implicit:
            assert torch.count_nonzero(actual[2]) == 0


@pytest.mark.parametrize(
    ("capability", "batch", "length", "window", "kind", "expected"),
    [
        ((9, 0), 2, 256, 256, "mask", [512]),
        ((9, 0), 2, 256, 128, "mask", [512]),
        ((9, 0), 2, 256, 256, "implicit", []),
        ((9, 0), 2, 256, 256, "noncausal", []),
        ((9, 0), 2, 256, 128, "implicit", []),
        ((9, 0), 1, 256, 256, "mask", []),
        ((9, 0), 2, 255, 256, "mask", []),
        ((9, 0), 2, 256, 256, "hole", []),
        ((9, 0), 2, 256, 256, "short_kv", []),
        ((9, 0), 2, 256, 256, "float_mask", []),
        ((9, 0), 2, 256, 256, "fp16", []),
        ((8, 0), 2, 256, 256, "mask", []),
        ((10, 0), 2, 256, 128, "mask", [256, 256]),
    ],
)
def test_joined_dispatch_boundaries(capability, batch, length, window, kind, expected):
    """An empty list means SDPA, two entries are the original per-row Flex path."""
    model = causal_attention(16, 8, 256, 1.0, window)
    dtype = torch.float16 if kind == "fp16" else torch.bfloat16
    kv_length = length - int(kind == "short_kv")
    q = torch.empty(batch, 16, length, 256, dtype=dtype).as_subclass(CudaLike)
    kv = torch.empty(batch, 8, kv_length, 256, dtype=dtype).as_subclass(CudaLike)
    pos = torch.arange(length)[:, None] - torch.arange(kv_length)[None, :]
    mask = ((pos >= 0) & (pos < window))[None, None].repeat(batch, 1, 1, 1)
    if kind == "hole":
        mask[0, 0, -1, -5] = False
    elif kind == "float_mask":
        mask = mask.float()
    elif kind in ("implicit", "noncausal"):
        mask = None
    lengths = []

    def compiled(query, *args, **kwargs):
        lengths.append(query.shape[-2])
        return query

    def fallback(module, query, *args, **kwargs):
        return query.transpose(1, 2), None

    with (
        fake_gpu(capability, 232_448),
        patch.object(sliding, "_compiled_flex", compiled),
        patch.dict(sliding.ALL_ATTENTION_FUNCTIONS._global_mapping, {"sdpa": fallback}),
    ):
        out, _ = sliding.flex_sliding_attention(
            model,
            q,
            kv,
            kv,
            mask,
            scaling=1.0,
            sliding_window=window,
            is_causal=False if kind == "noncausal" else None,
        )
    assert lengths == expected
    assert out.shape == (batch, length, 16, 256)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
