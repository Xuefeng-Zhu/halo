#!/usr/bin/env bash
# Run from a clean checkout in the Halo 1.3.1 image. Supply a new scratch directory outside the checkout.
set -euo pipefail
scratch=${1:?Usage: bash competition/opt_gemma/reference.sh /scratch/new-run [row]}
row=${2:-gemma4-26b-a4b-tokenization-cpu16}
kit=scripts/benchmarks/reference/compare.py
base=$(python -c 'import yaml; print(yaml.safe_load(open("competition/submission.yaml"))["base_commit"])')
git merge-base --is-ancestor "$base" HEAD
git cat-file -e "$base:$kit"
git diff --exit-code "$base" -- scripts/benchmarks/reference competition/relaxed_repeats.py
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Use a clean checkout to keep the recorded commit reproducible." >&2
    exit 1
fi
scratch=$(python -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$scratch")
if [[ "$scratch" == "$PWD" || "$scratch" == "$PWD/"* || -e "$scratch" ]]; then
    echo "Choose a new scratch directory outside this checkout." >&2
    exit 1
fi
python "$kit" show "$row"
mkdir -p "$scratch"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
{
    git rev-parse HEAD
    python -V
    df -h "$scratch"
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
        nvidia-smi topo -m
    fi
} | tee "$scratch/host.txt"
out="$scratch/results/$row"
status=0
python "$kit" run "$row" --base "$base" --repeats 3 --root "$scratch" 2>&1 | tee "$scratch/run.txt" || status=$?
if [[ -f "$out/result.json" ]]; then
    python "$kit" report "$out" | tee "$scratch/report.txt"
fi
exit "$status"
