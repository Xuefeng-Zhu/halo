#!/usr/bin/env bash
# Survivable supervisor for the full When2Call CPU run.
# Does NOT start a second scorer while one is already running.
# If the existing run_full.sh chain (v3 -> commit -> base -> commit -> v2 -> commit)
# dies, this resumes it with --resume after the current scorer (if any) exits.
#
# Stall detection: if raw/*.jsonl does not grow for STALL_S seconds of
# *monotonic uptime* (/proc/uptime, so a machine pause does not count) while a
# scorer is running, skip the in-progress item (heartbeat) and kill the scorer
# so this script can restart the chain with --resume.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RES="$(cd "$HERE/../results/when2call" && pwd)"
LOG="${RES}/watch_and_continue.log"
FULL_LOG="${RES}/run_full.log"
SCORER="${HERE}/w2c_mcq_score"
RUN_FULL="${HERE}/run_full.sh"
PY="${PY:-/workspace/local-assistant-work/.venv/bin/python}"
STALL_S="${STALL_S:-1200}"

log() { echo "$(date -R) $*" >> "$LOG"; }

mono_s() { awk '{printf "%d", $1}' /proc/uptime; }

raw_jsonl_bytes() {
  python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/halo-private/projects/local-assistant/results/when2call/raw")
print(sum(f.stat().st_size for f in p.glob("*.jsonl") if f.is_file()))
PY
}

scorer_pids() {
  pgrep -f "$SCORER" 2>/dev/null | grep -v pgrep || true
}

any_scorer() {
  pgrep -f "$SCORER" -a 2>/dev/null | grep -v pgrep || true
}

skip_heartbeats() {
  local reason="$1"
  local hb out
  shopt -s nullglob
  for hb in "${RES}/raw/"*.in_progress; do
    out="${hb%.in_progress}"
    log "skip heartbeat $hb reason=$reason"
    "${PY}" "${HERE}/timeout_skip.py" "$out" "$hb" "$reason" >> "$LOG" 2>&1 || true
  done
  shopt -u nullglob
}

wait_for_scorer() {
  # Wait until no w2c_mcq_score process is running. If output stalls for
  # STALL_S monotonic seconds, skip the hung item and kill the scorer.
  local last_sz last_change now sz
  last_sz=$(raw_jsonl_bytes)
  last_change=$(mono_s)
  while pgrep -f "$SCORER" >/dev/null 2>&1; do
    sleep 30
    sz=$(raw_jsonl_bytes)
    now=$(mono_s)
    if [[ "$sz" -gt "$last_sz" ]]; then
      last_sz=$sz
      last_change=$now
    elif (( now - last_change >= STALL_S )); then
      log "STALL: raw jsonl unchanged for $((now - last_change))s monotonic (threshold ${STALL_S}s); skipping in-progress item and killing scorer"
      skip_heartbeats stall
      # Do not pkill the supervisor; only the scorer binary.
      pkill -TERM -f "$SCORER" 2>/dev/null || true
      sleep 3
      pkill -KILL -f "$SCORER" 2>/dev/null || true
      return 0
    fi
  done
}

wait_for_run_full() {
  while pgrep -f "$RUN_FULL" >/dev/null 2>&1; do
    sleep 30
  done
}

all_done() {
  grep -q "all models finished" "$FULL_LOG" 2>/dev/null
}

need_more() {
  # True if any of the three score files has fewer than 3652 valid lines.
  python3 - <<'PY'
import json
from pathlib import Path
res = Path("/workspace/halo-private/projects/local-assistant/results/when2call/raw")
need = False
for tag in ("sft-v3", "base-4b", "sft-v2"):
    p = res / f"{tag}.jsonl"
    n = 0
    if p.exists():
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                json.loads(line)
                n += 1
            except Exception:
                pass
    print(f"{tag} {n}", flush=True)
    if n < 3652:
        need = True
if need:
    raise SystemExit(0)
raise SystemExit(1)
PY
}

log "watchdog start; stall=${STALL_S}s monotonic; existing scorers: $(any_scorer | tr '\n' ' | ')"

# Phase 1: if a scorer is running, wait for it (do not start another).
# Stall-kill is allowed here so a hung scorer cannot pin the watchdog forever.
if pgrep -f "$SCORER" >/dev/null 2>&1; then
  log "waiting for current scorer(s) to exit"
  wait_for_scorer
  log "scorer exited"
fi

# Phase 2: if run_full.sh is still going (commit / next model), let it finish.
if pgrep -f "$RUN_FULL" >/dev/null 2>&1; then
  log "run_full.sh still alive; waiting for it"
  wait_for_run_full
  log "run_full.sh exited"
fi

# Phase 3: if the chain did not complete all three models, resume it.
if all_done && ! need_more; then
  log "all models already finished; watchdog exiting"
  exit 0
fi

if need_more; then
  log "chain incomplete; starting run_full.sh with resume"
  # run_full.sh itself resume-scores v3 then base then v2 and commits after each
  bash "$RUN_FULL" >> "$FULL_LOG" 2>&1
  log "run_full.sh completed rc=$?"
else
  log "all score files complete"
fi

if all_done || ! need_more; then
  echo "all models finished (watchdog) $(date -R)" >> "$FULL_LOG"
  log "done"
fi
