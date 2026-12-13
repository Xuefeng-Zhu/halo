#!/usr/bin/env bash
# One nohup orchestrator: extend the When2Call 600 sysprompt rerun to
# zai-glm-5-3, zai-glm-5-3-flash, deepseek-v4-1-flash-1017, mistral-small-latest
# via Mistral Batch. TEST-ONLY. Resumable. Cost cap $5 on this wave. Never prints secrets.
set -uo pipefail
export PYTHONUNBUFFERED=1
ROOT=/workspace/w2c-sysprompt
PY=/tmp/bfcl-venv/bin/python
REPO=/workspace/halo-private
OUT=$REPO/projects/local-assistant/results/when2call/generation_sysprompt
ITEMS=$REPO/projects/local-assistant/results/when2call/generation/items_sample600.jsonl
PROMPT=$OUT/SYSTEM_PROMPT.txt
JUDGE=$REPO/projects/local-assistant/results/when2call/generation/code/judge.py
LOG=$ROOT/run_more.log
LOCK=$ROOT/run_more.lock
CAP=5.0
TAGS=(glm-5-3 glm-5-3-flash deepseek-flash mistral-small)
declare -A MAXTOK=([glm-5-3]=4096 [glm-5-3-flash]=4096 [deepseek-flash]=512 [mistral-small]=512)
declare -A MODEL=([glm-5-3]=zai-glm-5-3 [glm-5-3-flash]=zai-glm-5-3-flash [deepseek-flash]=deepseek-v4-1-flash-1017 [mistral-small]=mistral-small-latest)

cd "$ROOT"
mkdir -p "$ROOT/logs" "$ROOT/batch4/inputs" "$ROOT/batch4/outputs" "$OUT/raw" "$OUT/judged" "$OUT/code"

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

spent_now() {
  $PY "$ROOT/spent_more.py" "$CAP" | tee -a "$LOG" >/tmp/w2c_sysprompt_spent_more.txt
  awk -F= '/^SPENT=/{printf "%.6f", $2}' /tmp/w2c_sysprompt_spent_more.txt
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

log "START when2call 600 sysprompt wave2 cap=\$$CAP tags=${TAGS[*]}"

# Confirm the prompt matches the committed file (identical SYSTEM_PROMPT.txt).
if ! cmp -s "$PROMPT" "$ROOT/SYSTEM_PROMPT.txt"; then
  log "ABORT SYSTEM_PROMPT.txt mismatch"
  exit 5
fi

spent=$(spent_now)
rem=$($PY -c "print(max($CAP - $spent, 0))")
log "BATCH submit start spent=\$$spent remaining=\$$rem"
if [[ $($PY -c "print(int(($rem - 0.05)*1000))") -le 0 ]]; then
  log "ABORT cap reached before batch submit"
  exit 2
fi

$PY "$ROOT/batch_more.py" submit 2>&1 | tee -a "$LOG"
while true; do
  $PY "$ROOT/batch_more.py" poll 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  if [[ $rc -eq 0 ]]; then
    log "all batch jobs terminal success"
    break
  fi
  if [[ $rc -eq 1 ]]; then
    log "one or more batch jobs FAILED; will live-fill missing items"
    break
  fi
  sleep 60
done

# Live-fill any missing / error items (respect remaining cap).
for tag in "${TAGS[@]}"; do
  mn=$(need_n "$OUT/raw/${tag}.jsonl")
  log "RAW $tag n_ok=$mn"
  if [[ "$mn" -lt 600 ]]; then
    spent=$(spent_now)
    rem=$($PY -c "print(max($CAP - $spent, 0))")
    log "LIVE fill $tag missing/error remaining=\$$rem max_tokens=${MAXTOK[$tag]}"
    if [[ $($PY -c "print(int($rem*1000))") -le 0 ]]; then
      log "ABORT cap reached before live fill $tag"
      exit 2
    fi
    $PY "$ROOT/generate_live.py" \
      --items "$ITEMS" --model "${MODEL[$tag]}" \
      --out "$OUT/raw/${tag}.jsonl" \
      --system-prompt "$PROMPT" \
      --cap "$rem" --concurrency 4 --max-tokens "${MAXTOK[$tag]}" \
      > "$ROOT/logs/fill_${tag}.log" 2>&1
    tail -20 "$ROOT/logs/fill_${tag}.log" | tee -a "$LOG"
    mn=$(need_n "$OUT/raw/${tag}.jsonl")
    log "RAW $tag after fill n_ok=$mn"
  fi
  if [[ "$mn" -lt 580 ]]; then
    log "RAW $tag too incomplete n_ok=$mn"
    exit 3
  fi
done

# Judge the four new models only (terra and mistral-large already judged).
for tag in "${TAGS[@]}"; do
  resp=$OUT/raw/${tag}.jsonl
  dest=$OUT/judged/${tag}.judge-terra.jsonl
  jn=$(judge_n "$dest")
  if [[ "${jn:-0}" -ge 600 ]]; then
    log "JUDGE $tag already complete n=$jn"
    continue
  fi
  spent=$(spent_now)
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

log "WRITE report + FINDINGS"
$PY "$ROOT/write_report.py" 2>&1 | tee -a "$LOG"

cp -f "$ROOT/batch_more.py" "$ROOT/spent_more.py" "$ROOT/write_report.py" "$ROOT/run_more.sh" "$ROOT/prices_extra.py" "$ROOT/generate_live.py" "$OUT/code/"

spent=$(spent_now)
log "COST this_wave=\$$spent"

if [[ -f "$OUT/README.md" && -f "$OUT/metrics.json" ]]; then
  log "COMMIT and push"
  cd "$REPO"
  git add \
    projects/local-assistant/results/when2call/generation_sysprompt \
    projects/local-assistant/results/FINDINGS.md
  if git diff --cached --quiet; then
    log "nothing to commit"
  else
    git commit -m "$(cat <<'EOF'
When2Call sysprompt 600: add GLM-5.3, GLM-5.3 Flash, DeepSeek Flash, Mistral Small (test-only)

Same system prompt and protocol as the Terra / Mistral Large rerun. The two GLM models are thinking models (max 4096 tokens; only text parts are judged). Generation ran on the Mistral Batch API. No-prompt numbers come from generation/metrics.json.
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
