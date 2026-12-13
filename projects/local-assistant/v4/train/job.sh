#!/usr/bin/env bash
set -euo pipefail
stage=setup
code=10
trap 'printf "FAILED stage=%s line=%s rc=%s\n" "$stage" "$LINENO" "$?" >&2; exit "$code"' ERR

input=/opt/ml/input/data
out=/opt/ml/model
checkpoints=/opt/ml/checkpoints
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PIP_NO_INDEX=0 PIP_INDEX_URL=https://pypi.org/simple PIP_EXTRA_INDEX_URL= PIP_CONFIG_FILE=/dev/null
export HF_HOME=/opt/ml/cache/hf TRITON_CACHE_DIR=/opt/ml/cache/triton TMPDIR=/opt/ml/tmp
mkdir -p "$out" "$checkpoints" "$HF_HOME" "$TRITON_CACHE_DIR" "$TMPDIR" /opt/ml/halo-src
cd /opt/ml/halo-src
tar xzf "$input/code/halo.tar.gz"
export PYTHONPATH="$PWD"
nvidia-smi
df -h /opt/ml
free -m

stage=dependencies
code=20
# Isolated venv: the DLC's torch 2.9 stack (torchaudio, flash-attn, ...) must not leak into torch 2.11.
python -m venv /opt/ml/halo-venv
source /opt/ml/halo-venv/bin/activate
python -m pip install -q --index-url https://download.pytorch.org/whl/cu130 \
    'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' 'triton==3.6.0'
export MAX_JOBS=2
# The CUDA extension must build against the already installed torch ABI.
python -m pip install -q --upgrade pip
python -m pip install -q packaging setuptools wheel ninja numpy boto3
python -m pip install -q --no-build-isolation --no-deps 'causal-conv1d==1.6.2.post1'
python -m pip install -q . \
    'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' 'triton==3.6.0' \
    'transformers==5.24.1' 'trl==1.14.2' 'peft==0.22.0' 'liger-kernel==0.8.4' \
    'accelerate==1.11.0' 'datasets==5.0.1' 'flash-linear-attention==0.6.0' 'fla-core==0.6.0' \
    'gram-newton-schulz @ git+https://github.com/Dao-AILab/gram-newton-schulz.git@244a451d684a39d68f593aef03b6fe7cfa6a31d1'
python - <<'PY'
from importlib.metadata import version

import torch
from causal_conv1d import causal_conv1d_fn
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

assert torch.cuda.get_device_capability() in {(8, 6), (8, 9)}
assert torch.cuda.is_bf16_supported()
for package in (
    "halo", "torch", "triton", "transformers", "trl", "peft", "liger-kernel",
    "flash-linear-attention", "fla-core", "causal-conv1d",
):
    print(f"{package}=={version(package)}")
PY

stage=sft
code=30
max_steps=${MAX_STEPS:-${SM_HP_MAX_STEPS:-0}}
[[ "$max_steps" =~ ^(0|[1-9][0-9]*)$ ]]
overrides=()
if compgen -G "$checkpoints/checkpoint-*" >/dev/null; then
    overrides+=(--resume_from_checkpoint=true)
fi
if (( max_steps > 0 )); then
    overrides+=(--max_steps="$max_steps" --eval_strategy=no --save_steps="$max_steps")
fi
python scripts/training/sft.py \
    projects/local-assistant/v4/train/configs/sft-qwen35-4b-tools-lora-v4.yaml "${overrides[@]}"
adapter=$(python - "$checkpoints" "$max_steps" <<'PY'
import json
import sys
from pathlib import Path

root, max_steps = Path(sys.argv[1]), int(sys.argv[2])
checkpoints = [
    path for path in root.glob("checkpoint-[0-9]*")
    if path.name.removeprefix("checkpoint-").isdigit()
    and (path / "trainer_state.json").is_file()
    and (path / "adapter_model.safetensors").is_file()
    and (path / "adapter_config.json").is_file()
]
if not checkpoints:
    raise SystemExit("No complete adapter checkpoint")
latest = max(checkpoints, key=lambda path: int(path.name.split("-")[1]))
state = json.loads((latest / "trainer_state.json").read_text())
if state["global_step"] != (max_steps or state["max_steps"]):
    raise SystemExit("Final adapter checkpoint is missing")
print(latest)
PY
)
echo TRAIN_DONE

stage=export
code=40
mkdir -p "$out/adapter"
find "$adapter" -maxdepth 1 -type f \( -name 'adapter_*' -o -name '*.json' -o -name '*.jinja' -o -name 'merges.txt' \) \
    ! -name trainer_state.json -exec cp -t "$out/adapter" {} +
if (( max_steps > 0 )); then
    exit 0
fi
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$out/adapter" \
    --output_dir "$out/merged" --device_map cuda:0
echo MERGE_DONE

stage=upload
code=50
python - <<'PY'
import os
from pathlib import Path

import boto3

s3 = boto3.client("s3", region_name="us-west-2")
bucket = os.environ["V4_BUCKET"]
prefix = "local-assistant/v4/train/" + os.environ["V4_JOB"]
root = Path("/opt/ml/model")
for directory in ("adapter", "merged"):
    for path in sorted((root / directory).rglob("*")):
        if path.is_file():
            s3.upload_file(str(path), bucket, f"{prefix}/{path.relative_to(root)}")
PY
echo UPLOAD_DONE
