#!/usr/bin/env python3
"""Sum spent_usd for THIS extension (the four new models + their judges). Never prints secrets."""
from __future__ import annotations
import json, os, sys

ROOT = "/workspace/halo-private/projects/local-assistant/results/when2call/generation_sysprompt"
TAGS = ["glm-5-3", "glm-5-3-flash", "deepseek-flash", "mistral-small"]

def files():
    out = []
    for t in TAGS:
        out.append(f"{ROOT}/raw/{t}.jsonl.cost.json")
        out.append(f"{ROOT}/judged/{t}.judge-terra.jsonl.cost.json")
    return out

def total():
    s = 0.0
    rows = []
    for p in files():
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
    print(f"SPENT={s:.6f}")
