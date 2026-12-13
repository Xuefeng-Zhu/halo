#!/usr/bin/env bash
set -euo pipefail

dry_run=false
case "${1:-}" in
    --dry-run) dry_run=true; shift ;;
esac
if (( $# )); then
    echo "Usage: bash train_portable.sh [--dry-run]" >&2
    exit 2
fi

absolute_path() {
    python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

scratch=${TMPDIR:-/tmp}/local-assistant-v4
data_dir=$(absolute_path "${DATA_DIR:-$scratch/data}")
init_dir=$(absolute_path "${INIT_DIR:-$scratch/init}")
out_dir=$(absolute_path "${OUT_DIR:-$scratch/run}")
cd "$(dirname "$0")/../../../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {
    if "$dry_run"; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

recipe=projects/local-assistant/v4/train/configs/sft-qwen35-4b-tools-lora-v4.yaml
dataset=sft_mix_v4.jsonl
config=$out_dir/sft.yaml
checkpoints=$out_dir/checkpoints
# A fresh run directory keeps a previous run's adapter out of the merge.
run mkdir -p -- "$(dirname "$out_dir")"
run mkdir -- "$out_dir"
# Both default downloads are public, including v2-merged. No HF token is required.
run hf download "${DATASET_REPO:-frankzhu1994/local-assistant-sft-v4}" "$dataset" --repo-type dataset --local-dir "$data_dir"
run hf download "${INIT_REPO:-frankzhu1994/qwen35-4b-local-assistant-v2-merged}" --local-dir "$init_dir"

# Halo accepts dataset as a YAML scalar but rejects CLI overrides for its str | list[str] field.
run python -c '
import sys
from pathlib import Path
import yaml

recipe, dataset, config = sys.argv[1:]
values = yaml.safe_load(Path(recipe).read_text())
values["dataset"] = dataset
Path(config).write_text(yaml.safe_dump(values, sort_keys=False))
' "$recipe" "$data_dir/$dataset" "$config"
run python scripts/training/sft.py "$config" "--model_name_or_path=$init_dir" "--output_dir=$checkpoints" --report_to=none

if "$dry_run"; then
    adapter="$checkpoints/checkpoint-<final-step>"
else
    adapter=$(python - "$checkpoints" <<'PY'
import json
import sys
from pathlib import Path
from transformers.trainer_utils import get_last_checkpoint

latest = get_last_checkpoint(sys.argv[1])
if latest is None:
    raise SystemExit("Training finished without an adapter checkpoint")
adapter = Path(latest)
state = json.loads((adapter / "trainer_state.json").read_text())
if state["global_step"] != state["max_steps"] or not (adapter / "adapter_model.safetensors").is_file():
    raise SystemExit("Training finished without a complete final adapter")
print(adapter)
PY
)
fi
run python scripts/after_training/merge_peft_adapters.py --adapter_dir "$adapter" --output_dir "$out_dir/merged" --device_map cuda:0
