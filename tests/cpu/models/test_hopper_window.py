#!/usr/bin/env python
"""Check the backward tiles for Hopper BF16 sliding attention and the fallback choices."""

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding as sliding
from tests.common.fake_cuda import CudaLike, fake_gpu


def test_only_hopper_bf16_at_the_measured_geometry_takes_the_backward_tiles():
    q, k = (torch.empty(1, h, 3, 256, dtype=torch.bfloat16).as_subclass(CudaLike) for h in (16, 8))
    options = sliding._resolve_sliding_kernel_options
    with fake_gpu((9, 0), 232_448):
        assert options(q, k, k) == {
            "BLOCK_M1": 64,
            "BLOCK_N1": 64,
            "BLOCK_M2": 64,
            "BLOCK_N2": 64,
            "bwd_num_warps": 8,
            "bwd_num_stages": 2,
        }
        assert options(q[:, :8], k, k) is None
        assert options(q, k, k.half()) is None
        assert options(q[..., :128], k[..., :128], k[..., :128]) is None
        assert options(q.half(), k.half(), k.half()) is None
        assert options(q, k[:, :4], k[:, :4]) is None
        assert options(q, k, k[..., :128]) is None
    with fake_gpu((10, 0), 232_448):
        assert options(q, k, k) is sliding._SM100_SLIDING_KERNEL_OPTIONS
    with fake_gpu((8, 0), 166_912):
        assert options(q, k, k) is None
    with fake_gpu((8, 9), 101_376):
        assert options(q, k, k) is sliding._COMPACT_SLIDING_KERNEL_OPTIONS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
