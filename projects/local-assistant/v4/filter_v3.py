"""Select a format-clean v3 confirm/ask/escalate slice (Nebius rows only)."""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

from lint_format import format_gate
from paths import LA, SEED, TARGET, V3_WORK, work

sys.path.insert(0, str(LA))
sys.path.insert(0, str(LA / "v3"))
import build_v3 as V3  # noqa: E402


PREF = {"confirm": 0.50, "ask": 0.28, "escalate": 0.12, "no_tool": 0.05, "local_easy": 0.05}


def _call_of(it):
    o, cat = it.get("out") or {}, it["category"]
    if cat in ("confirm", "ask", "direct") and isinstance(o.get("call"), dict):
        return [o["call"]]
    if cat == "escalate":
        return [{"name": "escalate_to_cloud", "arguments": {"reason": o.get("reason") or it.get("reason")}}]
    return []


def ok_item(it) -> str:
    e = V3.lint(it)
    if e:
        return e
    calls = _call_of(it)
    if calls:
        users = V3.user_turns(it["out"])
        e = format_gate(calls, it["tools"], users)
        if e:
            return e
    return ""


def select(n_rows: int = TARGET["v3_filtered"]) -> list[dict]:
    decon_p = V3_WORK / "decon.jsonl"
    ver_p = V3_WORK / "verified.jsonl"
    items = [json.loads(l) for l in decon_p.open()]
    verified = set()
    if ver_p.exists():
        verified = {json.loads(l)["slot"] for l in ver_p.open()}
    for it in items:
        it["verified"] = it.get("slot") in verified
    rng = random.Random(SEED)
    kept, why = [], collections.Counter()
    by_cat = collections.defaultdict(list)
    for it in items:
        if it["category"] not in PREF:
            continue
        e = ok_item(it)
        why[e or "ok"] += 1
        if not e:
            by_cat[it["category"]].append(it)
    # prefer verified, then fill
    chosen = []
    # oversample scenarios then render and cap rows
    for cat, frac in PREF.items():
        pool = by_cat.get(cat) or []
        pool.sort(key=lambda x: (not x["verified"], x.get("slot", 0)))
        # take a generous pool; render will cap
        want = max(20, int(n_rows * frac * 1.3))
        chosen.extend(pool[:want])
    rng.shuffle(chosen)
    rows = []
    for it in chosen:
        for r in V3.render(it, rng):
            r["source"] = "v3gen"
            r["category"] = "v3_" + it["category"]
            rows.append(r)
            if len(rows) >= n_rows:
                break
        if len(rows) >= n_rows:
            break
    stats = {
        "v3_scenarios_considered": len(items),
        "lint_reasons": dict(why.most_common()),
        "pass_by_cat": {k: len(v) for k, v in by_cat.items()},
        "verified_in_pass": {k: sum(1 for x in v if x["verified"]) for k, v in by_cat.items()},
        "scenarios_used": len(chosen),
        "rows": len(rows),
        "rows_by_cat": dict(collections.Counter(r["category"] for r in rows)),
        "rows_by_lang": dict(collections.Counter(r.get("lang") for r in rows)),
        "rows_verified": sum(1 for r in rows if r.get("verified")),
    }
    work("filter_v3_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    with work("v3_filtered.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=1, ensure_ascii=False), flush=True)
    return rows


if __name__ == "__main__":
    select()
