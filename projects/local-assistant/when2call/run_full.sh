#!/usr/bin/env bash
# Full official When2Call MCQ test (3652 items) on this box's CPU, Q4_K_M GGUF.
# Reuses already-scored UUIDs (--resume). Order: sft-v3, base-4b, sft-v2.
# After each model: official metrics, README tables, git commit and push.
#
# A single item cannot hang the chain: if the output file does not grow for
# ITEM_TIMEOUT_S seconds of *monotonic uptime* (/proc/uptime, so a machine
# pause does not count), the scorer is killed, the in-progress UUID is written
# as a timeout skip, and the scorer is restarted with --resume.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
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
INPUT_BIN="${INPUT_BIN:-${RES}/prompts.bin}"
# Max test item is ~5770 tokens, ~36s at 158 tok/s. 600s is ~15x margin.
ITEM_TIMEOUT_S="${ITEM_TIMEOUT_S:-600}"

mkdir -p "${RES}/raw"

mono_s() { awk '{printf "%d", $1}' /proc/uptime; }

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
  echo "missing ${INPUT_BIN}" >&2
  exit 1
fi

commit_results() {
  local tag="$1"
  "${PY}" "${HERE}/finalize.py"
  cd "${REPO}"
  git add \
    projects/local-assistant/when2call/prepare_mcq.py \
    projects/local-assistant/when2call/sample_mcq.py \
    projects/local-assistant/when2call/report.py \
    projects/local-assistant/when2call/finalize.py \
    projects/local-assistant/when2call/timeout_skip.py \
    projects/local-assistant/when2call/w2c_mcq_score.c \
    projects/local-assistant/when2call/run_cpu.sh \
    projects/local-assistant/when2call/run_full.sh \
    projects/local-assistant/when2call/watch_and_continue.sh \
    projects/local-assistant/results/when2call/README.md \
    projects/local-assistant/results/when2call/metrics.json \
    projects/local-assistant/results/when2call/sample_metrics.json \
    projects/local-assistant/results/when2call/table.md \
    projects/local-assistant/results/when2call/sample_table.md \
    projects/local-assistant/results/when2call/prompt_stats.json \
    projects/local-assistant/results/when2call/sample_meta.json \
    projects/local-assistant/results/when2call/raw/ \
    projects/local-assistant/results/when2call/sample600/ || true
  # never commit the compiled binary, heartbeats, or the large prompt dumps
  git reset -q -- \
    projects/local-assistant/when2call/w2c_mcq_score \
    projects/local-assistant/results/when2call/prompts.bin \
    projects/local-assistant/results/when2call/prompts.jsonl \
    projects/local-assistant/results/when2call/sample600.bin \
    projects/local-assistant/results/when2call/sample600.jsonl \
    projects/local-assistant/results/when2call/raw/*.in_progress 2>/dev/null || true
  if git diff --cached --quiet; then
    echo "nothing to commit after ${tag}" >&2
    return 0
  fi
  git commit -m "local-assistant: When2Call official MCQ full-test CPU scores (${tag})"
  git -c credential.helper='!gh auth git-credential' push origin work
  echo "COMMITTED_AND_PUSHED ${tag} $(git rev-parse --short HEAD)" >&2
}

# Run the scorer, restarting past any single item that produces no output
# growth for ITEM_TIMEOUT_S seconds of monotonic uptime.
run_scorer_resilient() {
  local tag="$1" gguf="$2" out="$3"
  local hb="${out}.in_progress"
  local load_fail=0
  local crash_uuid="" crash_count=0
  rm -f "$hb"

  while true; do
    echo "SCORER_START ${tag} $(date -R) timeout=${ITEM_TIMEOUT_S}s (monotonic)" >&2
    "${HERE}/w2c_mcq_score" \
      -m "${gguf}" \
      -i "${INPUT_BIN}" \
      -o "${out}" \
      --threads "${THREADS}" --ctx "${CTX}" --batch "${BATCH}" --resume \
      --heartbeat "${hb}" &
    local pid=$!
    local last_sz last_change now sz timed_out=0
    last_sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    last_change=$(mono_s)

    while kill -0 "$pid" 2>/dev/null; do
      sleep 15
      sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
      now=$(mono_s)
      if [[ "$sz" -gt "$last_sz" ]]; then
        last_sz=$sz
        last_change=$now
      elif (( now - last_change >= ITEM_TIMEOUT_S )); then
        echo "ITEM_TIMEOUT ${tag} no output growth for $((now - last_change))s monotonic; killing pid=$pid" >&2
        kill -TERM "$pid" 2>/dev/null || true
        sleep 3
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        "${PY}" "${HERE}/timeout_skip.py" "$out" "$hb" timeout
        timed_out=1
        load_fail=0
        crash_uuid=""
        crash_count=0
        break
      fi
    done

    if [[ "$timed_out" -eq 1 ]]; then
      continue
    fi

    local rc=0
    wait "$pid" 2>/dev/null || rc=$?
    if [[ "$rc" -eq 0 ]]; then
      rm -f "$hb"
      echo "SCORER_DONE ${tag} $(date -R)" >&2
      return 0
    fi

    echo "SCORER_EXIT ${tag} rc=$rc $(date -R)" >&2
    if [[ -f "$hb" ]]; then
      local uuid
      uuid=$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("uuid",""))' "$hb" 2>/dev/null || true)
      if [[ -n "$uuid" && "$uuid" == "$crash_uuid" ]]; then
        crash_count=$((crash_count + 1))
      else
        crash_uuid="$uuid"
        crash_count=1
      fi
      if (( crash_count >= 2 )); then
        echo "SCORER_CRASH_SKIP ${tag} uuid=$uuid after ${crash_count} exits" >&2
        "${PY}" "${HERE}/timeout_skip.py" "$out" "$hb" crash
        crash_uuid=""
        crash_count=0
      fi
      load_fail=0
      sleep 2
      continue
    fi

    load_fail=$((load_fail + 1))
    if (( load_fail >= 2 )); then
      echo "scorer failed twice before writing a heartbeat; giving up rc=$rc" >&2
      return "$rc"
    fi
    echo "retrying scorer after startup/exit failure rc=$rc" >&2
    sleep 5
  done
}

run_one() {
  local tag="$1" gguf="$2"
  local out="${RES}/raw/${tag}.jsonl"
  echo "===== FULL ${tag}  $(date -R)  -> ${out} =====" >&2
  run_scorer_resilient "$tag" "$gguf" "$out"
  echo "MODEL_DONE ${tag} $(date -R)" >&2
  commit_results "${tag}"
}

run_one sft-v3  "${GGUF}/qwen35-4b-v3-Q4_K_M.gguf"
run_one base-4b "${GGUF}/qwen35-4b-base-Q4_K_M.gguf"
run_one sft-v2  "${GGUF}/qwen35-4b-v2-Q4_K_M.gguf"
echo "all models finished $(date -R)" >&2
