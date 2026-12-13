#!/usr/bin/env bash
# When2Call official MCQ log-prob eval on this box's CPU (Q4_K_M GGUF).
# Default: 600-item stratified sample (seed 0, 200 per gold class).
# Order: sft-v3, then base-4b, then sft-v2. --resume is always on.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LA="$(cd "$HERE/.." && pwd)"
RES="${LA}/results/when2call"
LL=/workspace/local-assistant-work/llamacpp
GGUF=/workspace/local-assistant-work/gguf
export LD_LIBRARY_PATH="${LL}/llama-b12907${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_BACKEND_DIR="${LL}/llama-b12907"
export PYTHONUNBUFFERED=1
PY=/workspace/local-assistant-work/.venv/bin/python

THREADS="${THREADS:-8}"
CTX="${CTX:-8192}"
BATCH="${BATCH:-512}"
INPUT_BIN="${INPUT_BIN:-${RES}/sample600.bin}"

mkdir -p "${RES}/raw"

if [[ ! -x "${HERE}/w2c_mcq_score" ]]; then
  echo "compiling w2c_mcq_score" >&2
  gcc -O3 -std=c11 -Wall -Wextra \
    -I"${LL}/llama.cpp-b12907/include" \
    -I"${LL}/llama.cpp-b12907/ggml/include" \
    -o "${HERE}/w2c_mcq_score" \
    "${HERE}/w2c_mcq_score.c" \
    -L"${LL}/llama-b12907" -lllama -lggml -lggml-base \
    /lib/x86_64-linux-gnu/libstdc++.so.6 -lm -lpthread \
    -Wl,-rpath,"${LL}/llama-b12907"
fi

if [[ ! -f "${INPUT_BIN}" ]]; then
  echo "missing ${INPUT_BIN}; build prompts and sample first" >&2
  exit 1
fi

run_one() {
  local tag="$1" gguf="$2"
  local out="${RES}/raw/${tag}.jsonl"
  echo "===== ${tag}  $(date -R)  -> ${out} =====" >&2
  "${HERE}/w2c_mcq_score" \
    -m "${gguf}" \
    -i "${INPUT_BIN}" \
    -o "${out}" \
    --threads "${THREADS}" --ctx "${CTX}" --batch "${BATCH}" --resume
  "${PY}" "${HERE}/report.py" \
    --scores $(for t in sft-v3 base-4b sft-v2; do
         f="${RES}/raw/${t}.jsonl"
         [[ -s "$f" ]] && echo "${t}=${f}"
       done) \
    --out-json "${RES}/metrics.json" \
    --out-md "${RES}/table.md" || true
}

run_one sft-v3  "${GGUF}/qwen35-4b-v3-Q4_K_M.gguf"
run_one base-4b "${GGUF}/qwen35-4b-base-Q4_K_M.gguf"
run_one sft-v2  "${GGUF}/qwen35-4b-v2-Q4_K_M.gguf"
echo "all models finished $(date -R)" >&2
