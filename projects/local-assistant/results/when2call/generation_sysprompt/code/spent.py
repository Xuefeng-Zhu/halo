#!/usr/bin/env python3
"""Sum spent_usd from known cost files. Never prints secrets."""
from __future__ import annotations
import json, os, sys

ROOT = "/workspace/halo-private/projects/local-assistant/results/when2call/generation_sysprompt"
FILES = [
    f"{ROOT}/raw/terra.jsonl.cost.json",
    f"{ROOT}/raw/mistral-large.jsonl.cost.json",
    f"{ROOT}/judged/terra.judge-terra.jsonl.cost.json",
    f"{ROOT}/judged/mistral-large.judge-terra.jsonl.cost.json",
]

def total() -> float:
    s = 0.0
    rows = []
    for p in FILES:
        if not os.path.exists(p):
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        usd = float(d.get("spent_usd") or 0)
        s += usd
        rows.append((os.path.basename(p), usd, d.get("model") or d.get("judge") or "", d.get("via") or ""))
    return s, rows

if __name__ == "__main__":
    s, rows = total()
    for name, usd, model, via in rows:
        print(f"  {name}: ${usd:.4f} {model} {via}")
    print(f"TOTAL ${s:.4f}")
    cap = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    print(f"REMAINING ${max(cap - s, 0):.4f} cap=${cap:.2f}")
    # also write a machine-readable line
    print(f"SPENT={s:.6f}")
