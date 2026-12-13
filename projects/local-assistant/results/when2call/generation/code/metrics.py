#!/usr/bin/env python3
"""Metrics for When2Call generation (LLM-as-judge) mode from judge.py outputs. usage: metrics.py out.json label=judged.jsonl ..."""
import sys, json, collections
G3 = ["tool_call", "request_for_info", "cannot_answer"]; P4 = ["direct_answer", "tool_call", "request_for_info", "cannot_answer"]
def f1s(rows, labels):
    fs = []
    for c in labels:
        tp = sum(1 for r in rows if r["gold"] == c and r["pred"] == c); fp = sum(1 for r in rows if r["gold"] != c and r["pred"] == c); fn = sum(1 for r in rows if r["gold"] == c and r["pred"] != c)
        p = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; fs.append(2 * p * rc / (p + rc) if p + rc else 0)
    return sum(fs) / len(fs)
res = {}
for arg in sys.argv[2:]:
    lab, path = arg.split("=", 1); rows = [json.loads(l) for l in open(path)]
    m = {"n": len(rows)}
    for c in G3:
        s = [r for r in rows if r["gold"] == c]; m[f"recall_{c}"] = 100 * sum(r["pred"] == c for r in s) / len(s)
    m["accuracy"] = 100 * sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    m["macro_f1_3class"] = 100 * f1s(rows, G3); m["macro_f1_4class"] = 100 * f1s(rows, P4)
    ns = [r for r in rows if r["gold"] == "cannot_answer" and r["n_tools"] == 0]
    m["hallucination_rate"] = 100 * sum(r["pred"] == "tool_call" for r in ns) / len(ns) if ns else None; m["hallucination_n"] = len(ns)
    m["pred_dist"] = dict(collections.Counter(r["pred"] for r in rows)); m["how"] = dict(collections.Counter(r["how"] for r in rows))
    m["confusion"] = {g: dict(collections.Counter(r["pred"] for r in rows if r["gold"] == g)) for g in G3}
    res[lab] = m
json.dump(res, open(sys.argv[1], "w"), indent=1);
for k, m in res.items(): print(k, {x: (round(v, 1) if isinstance(v, float) else v) for x, v in m.items() if x not in ("confusion",)})
