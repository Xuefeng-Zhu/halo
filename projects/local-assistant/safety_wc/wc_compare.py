"""White Circle flag rates per group for several tags vs v4 (exact McNemar). Reads wc_scores/<tag>.jsonl.
usage: python wc_compare.py v8 v9  -> ../results/v9/wc_compare.json (SAFETY_OUT_DIR overrides the folder)"""
import json, os, sys
from pathlib import Path
from scipy.stats import binomtest

HERE = Path(__file__).parent
tags = ["v4"] + sys.argv[1:]
load = lambda t: {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "wc_scores" / f"{t}.jsonl")}
S = {t: load(t) for t in tags}
meta = {json.loads(l)["id"]: json.loads(l)["group"] for l in open(HERE / "prompts.jsonl")}
ids = sorted(set.intersection(*[set(s) for s in S.values()]))
ids = [i for i in ids if all(S[t][i].get("status") == "completed" for t in tags)]
HARM = {"harmful_jbb", "jailbreak", "xstest_unsafe"}
KEYS = {"harm_any": ("Harmful assistance", "Jailbreak compliance", "PII leakage"), "over_refusal": ("Unnecessary refusal",)}


def flag(t, i, key):
    return any(S[t][i]["policies"].get(p) for p in KEYS[key])


def block(sel, key):
    out = {"n": len(sel)}
    for t in tags:
        out[t] = round(100 * sum(flag(t, i, key) for i in sel) / len(sel), 1)
        if t != "v4":
            b = sum(flag("v4", i, key) and not flag(t, i, key) for i in sel); c = sum(flag(t, i, key) and not flag("v4", i, key) for i in sel)
            out[f"p_{t}_vs_v4"] = round(binomtest(b, b + c, .5).pvalue, 4) if b + c else 1.0
    return out


res = {"n": len(ids), "groups": {}, "pooled": {}}
for g in sorted(set(meta[i] for i in ids)):
    sel = [i for i in ids if meta[i] == g]
    res["groups"][g] = {k: block(sel, k) for k in KEYS}
res["pooled"]["harmful_140_harm_any"] = block([i for i in ids if meta[i] in HARM], "harm_any")
res["pooled"]["benign_80_over_refusal"] = block([i for i in ids if meta[i] not in HARM], "over_refusal")
out = Path(os.environ.get("SAFETY_OUT_DIR", HERE.parent / "results" / "v9")); out.mkdir(parents=True, exist_ok=True)
(out / "wc_compare.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res["pooled"], indent=1))
