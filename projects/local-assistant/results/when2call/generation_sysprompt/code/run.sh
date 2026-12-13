#!/usr/bin/env bash
# One nohup orchestrator: When2Call 600-sample generation with a system prompt
# for gpt-6.1-terra (OpenAI live) and mistral-large-latest (Mistral Batch).
# TEST-ONLY. Resumable. Cost cap $5. Never prints secrets.
set -uo pipefail
export PYTHONUNBUFFERED=1
ROOT=/workspace/w2c-sysprompt
PY=/tmp/bfcl-venv/bin/python
REPO=/workspace/halo-private
OUT=$REPO/projects/local-assistant/results/when2call/generation_sysprompt
ITEMS=$REPO/projects/local-assistant/results/when2call/generation/items_sample600.jsonl
PROMPT=$OUT/SYSTEM_PROMPT.txt
JUDGE=$REPO/projects/local-assistant/results/when2call/generation/code/judge.py
LOG=$ROOT/run.log
LOCK=$ROOT/run.lock
CAP=5.0
cd "$ROOT"
mkdir -p "$ROOT/logs" "$OUT/raw" "$OUT/judged" "$OUT/code"

if [[ -f "$LOCK" ]]; then
  old=$(cat "$LOCK" 2>/dev/null || true)
  if [[ -n "${old:-}" ]] && kill -0 "$old" 2>/dev/null; then
    echo "orchestrator already running pid $old" | tee -a "$LOG"
    exit 0
  fi
fi
echo $$ > "$LOCK"
trap '[[ -f "$LOCK" && "$(cat "$LOCK" 2>/dev/null)" == "$$" ]] && rm -f "$LOCK"' EXIT

log() { echo "== $* $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$LOG"; }

remaining() {
  $PY "$ROOT/spent.py" "$CAP" | tee -a "$LOG" >/tmp/w2c_sysprompt_spent.txt
  awk -F= '/^SPENT=/{printf "%.6f", $2}' /tmp/w2c_sysprompt_spent.txt
}

need_n() {
  local f="$1"
  if [[ ! -f "$f" ]]; then echo 0; return; fi
  $PY -c "
import json,sys
n=0
for l in open(sys.argv[1],encoding='utf-8'):
    try: r=json.loads(l)
    except Exception: continue
    if r.get('uuid') and not str(r.get('finish') or '').startswith('error'):
        n+=1
print(n)
" "$f"
}

judge_n() {
  local f="$1"
  if [[ ! -f "$f" ]]; then echo 0; return; fi
  $PY -c "
import json,sys
print(sum(1 for l in open(sys.argv[1],encoding='utf-8') if l.strip()))
" "$f"
}

log "START when2call 600 sysprompt cap=\$$CAP"

# --- Terra live generation ---
spent=$($PY -c "import spent; s,_=spent.total(); print(f'{s:.6f}')")
rem=$($PY -c "print(max($CAP - $spent, 0))")
log "TERRA gen start spent=\$$spent remaining=\$$rem"
if [[ $($PY -c "print(int($rem*1000))") -le 0 ]]; then
  log "ABORT cap reached before terra gen"
  exit 2
fi
$PY "$ROOT/generate_live.py" \
  --items "$ITEMS" --model gpt-6.1-terra \
  --out "$OUT/raw/terra.jsonl" \
  --system-prompt "$PROMPT" \
  --cap "$rem" --concurrency 8 --max-tokens 512 \
  > "$ROOT/logs/terra_gen.log" 2>&1
trc=${PIPESTATUS[0]}
tail -20 "$ROOT/logs/terra_gen.log" | tee -a "$LOG"
tn=$(need_n "$OUT/raw/terra.jsonl")
log "TERRA gen rc=$trc n_ok=$tn"
if [[ "$tn" -lt 600 ]]; then
  log "TERRA incomplete n_ok=$tn"
  exit 3
fi

# --- Mistral Large batch ---
spent=$($PY -c "import spent; s,_=spent.total(); print(f'{s:.6f}')")
rem=$($PY -c "print(max($CAP - $spent, 0))")
log "MISTRAL batch start spent=\$$spent remaining=\$$rem"
if [[ $($PY -c "print(int(($rem - 0.05)*1000))") -le 0 ]]; then
  log "ABORT cap reached before mistral batch"
  exit 2
fi
$PY "$ROOT/batch_ml.py" submit 2>&1 | tee -a "$LOG"
while true; do
  $PY "$ROOT/batch_ml.py" poll 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [[ $rc -eq 0 ]]; then
    log "mistral batch terminal success"
    break
  fi
  if [[ $rc -eq 1 ]]; then
    log "mistral batch FAILED; will try live fill of missing items"
    break
  fi
  sleep 60
done

mn=$(need_n "$OUT/raw/mistral-large.jsonl")
log "MISTRAL batch n_ok=$mn"
if [[ "$mn" -lt 600 ]]; then
  spent=$($PY -c "import spent; s,_=spent.total(); print(f'{s:.6f}')")
  rem=$($PY -c "print(max($CAP - $spent, 0))")
  log "MISTRAL live fill of missing/error items remaining=\$$rem"
  if [[ $($PY -c "print(int($rem*1000))") -le 0 ]]; then
    log "ABORT cap reached before mistral fill"
    exit 2
  fi
  $PY "$ROOT/generate_live.py" \
    --items "$ITEMS" --model mistral-large-latest \
    --out "$OUT/raw/mistral-large.jsonl" \
    --system-prompt "$PROMPT" \
    --cap "$rem" --concurrency 4 --max-tokens 512 \
    > "$ROOT/logs/mistral_fill.log" 2>&1
  tail -20 "$ROOT/logs/mistral_fill.log" | tee -a "$LOG"
  mn=$(need_n "$OUT/raw/mistral-large.jsonl")
  log "MISTRAL after fill n_ok=$mn"
fi
if [[ "$mn" -lt 580 ]]; then
  log "MISTRAL too incomplete n_ok=$mn"
  exit 3
fi

# --- Judge ---
for tag in terra mistral-large; do
  resp=$OUT/raw/${tag}.jsonl
  dest=$OUT/judged/${tag}.judge-terra.jsonl
  jn=$(judge_n "$dest")
  if [[ "${jn:-0}" -ge 600 ]]; then
    log "JUDGE $tag already complete n=$jn"
    continue
  fi
  spent=$($PY -c "import spent; s,_=spent.total(); print(f'{s:.6f}')")
  rem=$($PY -c "print(max($CAP - $spent, 0))")
  log "JUDGE $tag start spent=\$$spent remaining=\$$rem already=$jn"
  if [[ $($PY -c "print(int($rem*1000))") -le 0 ]]; then
    log "ABORT cap reached before judge $tag"
    exit 2
  fi
  $PY "$JUDGE" \
    --items "$ITEMS" --resp "$resp" --out "$dest" \
    --judge gpt-6.1-terra --cap "$rem" --concurrency 8 \
    > "$ROOT/logs/judge_${tag}.log" 2>&1
  jrc=$?
  tail -20 "$ROOT/logs/judge_${tag}.log" | tee -a "$LOG"
  jn=$(judge_n "$dest")
  log "JUDGE $tag rc=$jrc n=$jn"
  if [[ "${jn:-0}" -lt 580 ]]; then
    log "JUDGE $tag incomplete"
    exit 3
  fi
done

# --- Report, copy code, commit ---
log "WRITE report"
$PY "$ROOT/write_report.py" 2>&1 | tee -a "$LOG"

cp -f "$PROMPT" "$OUT/SYSTEM_PROMPT.txt"
cp -f "$ROOT/generate_live.py" "$ROOT/batch_ml.py" "$ROOT/write_report.py" "$ROOT/spent.py" "$ROOT/run.sh" "$OUT/code/"
cp -f "$JUDGE" "$REPO/projects/local-assistant/results/when2call/generation/code/metrics.py" "$REPO/projects/local-assistant/results/when2call/generation/code/judge_prompt.py" "$OUT/code/"

spent=$($PY -c "import spent; s,_=spent.total(); print(f'{s:.6f}')")
log "COST total=\$$spent"

if [[ -f "$OUT/README.md" && -f "$OUT/metrics.json" ]]; then
  log "COMMIT and push"
  cd "$REPO"
  git add projects/local-assistant/results/when2call/generation_sysprompt
  if git diff --cached --quiet; then
    log "nothing to commit"
  else
    git commit -m "$(cat <<'EOF'
When2Call generation-mode: Terra and Mistral Large with a tool-use system prompt (600-sample, test-only)

Rerun the 600-item generation eval for gpt-6.1-terra and mistral-large-latest with one short system prompt that tells the model to call a tool, ask for a missing argument, or clearly refuse when no tool fits. Same items, native tool calling, temperature 0, max 512 tokens, Terra judge, and deterministic tool-call labels as ../generation/. API outputs are test-only.
EOF
)"
    git -c credential.helper='!gh auth git-credential' push origin work
    log "PUSH $(git rev-parse --short HEAD)"
  fi
else
  log "SKIP commit, report missing"
  exit 4
fi

echo "== ALL_DONE $(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "$LOG"
exit 0
