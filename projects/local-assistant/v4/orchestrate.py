#!/usr/bin/env python3
"""v4 SFT data orchestrator. Resumable, nohup-friendly, long poll sleeps, $25 cap.

Open models on Mistral Batch only (zai-glm-5-3-flash, deepseek-v4-1-flash-1017).
Never prints secrets. Large outputs stay under /workspace/local-assistant-work/v4/.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from costs import add_cost, estimate_messages_cost, load_state, reconcile_from_log, remaining, save_state, spent
from extract import extract_json
from paths import (
    DEFAULT_DS, DEFAULT_GLM, POLL_SEC, RAW_SLOTS, SPEND_CAP_USD, TARGET, WORK, work,
)
import decon
import filter_v3
import merge_mt
import mistral_batch as MB
import programmatic as P
import render as R
import s3util
import slots as S
import tools_lib


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
    work("orchestrate.log").open("a").write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


def phase_done(st: dict, name: str) -> bool:
    return bool((st.get("phases") or {}).get(name))


def mark(st: dict, name: str, extra=None) -> None:
    st.setdefault("phases", {})[name] = {"done": True, "t": time.time(), **(extra or {})}
    save_state(st)


def jl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open() if l.strip()]


def dump(rows: list, path: Path) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def phase_init():
    st = load_state()
    if phase_done(st, "init"):
        return
    WORK.mkdir(parents=True, exist_ok=True)
    tools = tools_lib.build_tools()
    log(f"init tools={len(tools)} consequential={sum(1 for t in tools if t['consequential'])}")
    mark(load_state(), "init", {"n_tools": len(tools)})


def phase_filter_v3():
    st = load_state()
    if phase_done(st, "filter_v3"):
        return
    rows = filter_v3.select()
    log(f"filter_v3 rows={len(rows)}")
    mark(load_state(), "filter_v3", {"rows": len(rows)})


def phase_programmatic():
    st = load_state()
    if phase_done(st, "programmatic"):
        return
    P.main()
    err, par = jl(work("prog_error_param.jsonl")), jl(work("prog_parallel.jsonl"))
    log(f"programmatic error_param={len(err)} parallel={len(par)}")
    mark(load_state(), "programmatic", {"error_param": len(err), "parallel": len(par)})


def phase_slots():
    st = load_state()
    if phase_done(st, "slots"):
        return
    _, counts = S.write_slots()
    log(f"slots {counts}")
    mark(load_state(), "slots", counts)


def _estimate(slots: list[dict]) -> float:
    total = 0.0
    by = Counter(s["model"] for s in slots)
    # one representative prompt per model
    for model, n in by.items():
        sample = next(s for s in slots if s["model"] == model)
        total += estimate_messages_cost(model, [{"role": "user", "content": sample["prompt"]}],
                                        __import__("paths").MAX_TOKENS[model], n, batch=True)
    return total


def phase_submit_gen():
    st = load_state()
    if phase_done(st, "submit_gen"):
        return
    if st.get("cap_hit") or remaining(st) <= 0.5:
        log("submit_gen skipped: spend cap")
        mark(st, "submit_gen", {"skipped": "cap"})
        return
    slots = jl(work("slots.jsonl"))
    est = _estimate(slots)
    log(f"submit_gen estimate ${est:.2f} remaining ${remaining():.2f}")
    if est > remaining() * 0.95:
        # shrink proportionally
        frac = max(0.2, (remaining() - 1.0) / max(est, 1e-6))
        keep = int(len(slots) * frac)
        slots = slots[:keep]
        dump(slots, work("slots.jsonl"))
        est = _estimate(slots)
        log(f"submit_gen shrunk to {keep} slots estimate ${est:.2f}")
        if est > remaining():
            log("submit_gen abort: still over cap")
            mark(load_state(), "submit_gen", {"skipped": "cap_after_shrink"})
            return
    by = S.batch_rows(slots)
    names = []
    for model, rows in by.items():
        if not rows:
            continue
        tag = "glm" if "glm" in model else "ds"
        name = f"v4_mt_{tag}"
        MB.submit_job(name, model, rows)
        names.append(name)
    mark(load_state(), "submit_gen", {"jobs": names, "estimate_usd": round(est, 4), "n": len(slots)})


def phase_wait_gen():
    st = load_state()
    if phase_done(st, "wait_gen"):
        return
    jobs = ((st.get("phases") or {}).get("submit_gen") or {}).get("jobs") or []
    if not jobs:
        log("wait_gen: no jobs")
        mark(st, "wait_gen", {"jobs": {}})
        return
    final = MB.wait_jobs(jobs, POLL_SEC)
    log(f"wait_gen done {final} spent=${spent():.4f}")
    mark(load_state(), "wait_gen", {"jobs": final})


def phase_lint_mt():
    st = load_state()
    if phase_done(st, "lint_mt"):
        return
    slots = jl(work("slots.jsonl"))
    parsed = {}
    for name in ("v4_mt_glm", "v4_mt_ds"):
        p = work("batch_out", f"{name}.jsonl")
        if not p.exists():
            continue
        for row in jl(p):
            parsed[row.get("custom_id") or row.get("raw_custom_id")] = row
    kept, stt = merge_mt.parse_and_lint(slots, parsed)
    dump(kept, work("mt_linted.jsonl"))
    log(f"lint_mt kept={stt['kept']} / {stt['in']} reasons={stt['reasons']}")
    mark(load_state(), "lint_mt", stt)


def phase_decon():
    st = load_state()
    if phase_done(st, "decon"):
        return
    items = jl(work("mt_linted.jsonl")) + jl(work("prog_error_param.jsonl")) + jl(work("prog_parallel.jsonl"))
    # also decon rendered v3 rows against the expanded test sets
    v3 = jl(work("v3_filtered.jsonl"))
    items.extend(v3)
    log(f"decon in={len(items)}")
    kept, stt = decon.run(items, tag="decon")
    dump(kept, work("decon.jsonl"))
    log(f"decon kept={stt['kept']} dropped={stt['dropped']} spent=${spent():.4f}")
    mark(load_state(), "decon", stt)


def _split_decon(items: list[dict]):
    v3, prog, mt = [], [], []
    for it in items:
        src = it.get("source") or ""
        cat = it.get("category") or ""
        if src == "v3gen" or cat.startswith("v3_"):
            v3.append(it)
        elif cat in ("error_param", "parallel_clean") or src == "v4prog":
            prog.append(it)
        else:
            mt.append(it)
    return v3, prog, mt


def phase_render():
    st = load_state()
    if phase_done(st, "render"):
        return
    items = jl(work("decon.jsonl"))
    v3, prog, mt = _split_decon(items)
    mt = merge_mt.cap_targets(mt, {"user_adjust": TARGET["user_adjust"], "user_switch": TARGET["user_switch"]}, seed=11)
    # cap programmatic
    import random
    rng = random.Random(13)
    by = {}
    for it in prog:
        by.setdefault(it["category"], []).append(it)
    prog_c = []
    for cat, pool in by.items():
        rng.shuffle(pool)
        prog_c.extend(pool[: TARGET.get(cat, len(pool))])
    if len(v3) > TARGET["v3_filtered"]:
        rng.shuffle(v3)
        v3 = v3[: TARGET["v3_filtered"]]
    mix, stt = R.build_mix(v3, prog_c, mt)
    log(f"render total={stt['total']} new={stt['new_rows']} by_cat={stt['new_by_category']}")
    mark(load_state(), "render", stt)


def phase_upload():
    st = load_state()
    if phase_done(st, "upload"):
        return
    paths = [
        work("sft_mix_v4.jsonl"), work("data_stats_v4.json"),
        work("filter_v3_stats.json"), work("mt_lint_stats.json"),
        work("decon_stats.json"), work("STATE.json"), work("cost_log.jsonl"),
        work("tools_v4.json"), work("slots_stats.json"),
    ]
    uris = s3util.upload_outputs(paths)
    log(f"upload {uris}")
    mark(load_state(), "upload", {"uris": uris})


def phase_done_all():
    st = load_state()
    st["status"] = "done"
    st["finished_unix"] = time.time()
    save_state(st)
    log(f"DONE spent=${spent(st):.4f} cap=${SPEND_CAP_USD}")


PHASES = [
    ("init", phase_init),
    ("filter_v3", phase_filter_v3),
    ("programmatic", phase_programmatic),
    ("slots", phase_slots),
    ("submit_gen", phase_submit_gen),
    ("wait_gen", phase_wait_gen),
    ("lint_mt", phase_lint_mt),
    ("decon", phase_decon),
    ("render", phase_render),
    ("upload", phase_upload),
    ("done", phase_done_all),
]


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    st = load_state()
    st["status"] = "running"
    st["started_unix"] = st.get("started_unix") or time.time()
    save_state(st)
    reconcile_from_log()
    log(f"orchestrator start spent=${spent():.4f} remaining=${remaining():.2f}")
    for name, fn in PHASES:
        try:
            log(f"phase {name}")
            fn()
        except Exception:
            log(f"phase {name} FAILED\n{traceback.format_exc()}")
            st = load_state()
            st["status"] = "error"
            st["error_phase"] = name
            st["error"] = traceback.format_exc()[-2000:]
            save_state(st)
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
