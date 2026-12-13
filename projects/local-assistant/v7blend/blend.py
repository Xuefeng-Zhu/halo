#!/usr/bin/env python3
"""Linearly interpolate two merged HF checkpoints tensor by tensor.

W = (1 - alpha) * W_base + alpha * W_target, computed in float32 and cast back
to the source dtype (bf16). Tensors are streamed one at a time, so peak memory
is a few copies of the largest tensor.

Both inputs here are already merged full weights: v4-merged is the merged v4
model, and v6-merged is that same v4 checkpoint with the v6 LoRA adapter merged
in. Interpolating them is therefore the same as scaling the v6 LoRA delta by
alpha.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

AUX_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "vocab.json", "merges.txt", "chat_template.jinja")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("alpha must be in [0, 1]")
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists")

    base_index = json.loads((args.base / "model.safetensors.index.json").read_text())
    target_index = json.loads((args.target / "model.safetensors.index.json").read_text())
    if base_index["weight_map"] != target_index["weight_map"]:
        raise SystemExit("weight maps differ between base and target")
    for name in AUX_FILES:
        if (args.base / name).read_bytes() != (args.target / name).read_bytes():
            raise SystemExit(f"auxiliary file differs: {name}")

    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.mkdir(parents=True)
    shards: dict[str, list[str]] = {}
    for key, shard in base_index["weight_map"].items():
        shards.setdefault(shard, []).append(key)

    handles: dict[tuple[str, str], object] = {}

    def handle(root: Path, shard: str):
        if (str(root), shard) not in handles:
            handles[(str(root), shard)] = safe_open(root / shard, "pt")
        return handles[(str(root), shard)]

    changed = 0
    total = 0
    delta_sq = 0.0
    base_sq = 0.0
    started = time.time()
    for shard, keys in sorted(shards.items()):
        out_tensors = {}
        for key in sorted(keys):
            x = handle(args.base, shard).get_tensor(key)
            y = handle(args.target, target_index["weight_map"][key]).get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise SystemExit(f"shape/dtype mismatch for {key}")
            xf, yf = x.float(), y.float()
            blended = torch.lerp(xf, yf, args.alpha).to(x.dtype)
            delta_sq += (yf - xf).pow(2).sum().item()
            base_sq += xf.pow(2).sum().item()
            total += 1
            if not torch.equal(x, y):
                changed += 1
            out_tensors[key] = blended
        save_file(out_tensors, tmp / shard, metadata={"format": "pt"})
        del out_tensors
        print(f"wrote {shard} ({len(keys)} tensors, {time.time() - started:.0f}s)", flush=True)

    for name in (*AUX_FILES, "model.safetensors.index.json"):
        if (args.base / name).is_file():
            shutil.copy2(args.base / name, tmp / name)
    manifest = {
        "method": "W = (1 - alpha) * W_base + alpha * W_target (float32 math, cast to source dtype)",
        "alpha": args.alpha,
        "base": str(args.base),
        "target": str(args.target),
        "tensors": total,
        "tensors_differing_base_vs_target": changed,
        "relative_delta_base_to_target": (delta_sq / base_sq) ** 0.5,
        "shards": {shard: sha256(tmp / shard) for shard in sorted(shards)},
    }
    (tmp / "blend_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(args.out)
    print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}, indent=2))


if __name__ == "__main__":
    main()
