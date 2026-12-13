#!/usr/bin/env python3
"""Compare the Terra judge and the GLM second judge on When2Call generation-mode 600-item rows.

Reads Terra judged files and GLM judged files (judge_glm.py output); writes
agreement.json and AGREEMENT.md next to this script. Read-only on all inputs.
Judge outputs are TEST-ONLY, never training data.

usage: python compare_judges.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
GEN = HERE.parent.parent
FULL = GEN.parent / "generation_full"
ITEMS = GEN / "items_sample600.jsonl"
LABS = ["tool_call", "request_for_info", "cannot_answer", "direct_answer", "empty", "error", "judge_fail"]
SHORT = {"tool_call": "tool", "request_for_info": "ask", "cannot_answer": "refuse", "direct_answer": "direct",
         "empty": "empty", "error": "error", "judge_fail": "fail"}
G3 = ["tool_call", "request_for_info", "cannot_answer"]

RUNS = {
    "sft-v4": (GEN / "v4/sft-v4.judge-terra.jsonl", GEN / "v4/judge_glm/v4.judge-glm.jsonl"),
    "sft-v5": (GEN / "v5/sft-v5.judge-terra.jsonl", GEN / "v5/judge_glm/v5.judge-glm.jsonl"),
    "sft-v6": (GEN / "v6/sft-v6.judge-terra.jsonl", GEN / "v6/judge_glm/v6.judge-glm.jsonl"),
    "base-4b": (GEN / "judged/base-4b.judge-terra.jsonl", GEN / "judge_glm/base-4b/base-4b.judge-glm.jsonl"),
    "sft-v2": (GEN / "judged/sft-v2.judge-terra.jsonl", GEN / "judge_glm/sft-v2/sft-v2.judge-glm.jsonl"),
    "sft-v3": (GEN / "judged/sft-v3.judge-terra.jsonl", GEN / "judge_glm/sft-v3/sft-v3.judge-glm.jsonl"),
    "terra": (GEN / "judged/terra.judge-terra.jsonl", GEN / "judge_glm/terra/terra.judge-glm.jsonl"),
    "mistral-small": (GEN / "judged/mistral-small.judge-terra.jsonl", GEN / "judge_glm/mistral-small/mistral-small.judge-glm.jsonl"),
    "mistral-large": (FULL / "judged/mistral-large.judge-terra.jsonl", GEN / "judge_glm/mistral-large/mistral-large.judge-glm.jsonl"),
    "deepseek-flash": (GEN / "judged/deepseek-flash.judge-terra.jsonl", GEN / "judge_glm/deepseek-flash/deepseek-flash.judge-glm.jsonl"),
    "glm-5-3-flash": (GEN / "judged/glm-5-3-flash.judge-terra.jsonl", GEN / "judge_glm/glm-5-3-flash/glm-5-3-flash.judge-glm.jsonl"),
    "glm-5-3": (GEN / "judged/glm-5-3.judge-terra.jsonl", GEN / "judge_glm/glm-5-3/glm-5-3.judge-glm.jsonl"),
}
RAW = {
    "sft-v4": GEN / "v4/raw/sft-v4.jsonl", "sft-v5": GEN / "v5/raw/sft-v5.jsonl", "sft-v6": GEN / "v6/raw/sft-v6.jsonl",
    "terra": GEN / "raw/terra.jsonl", "mistral-small": GEN / "raw/mistral-small.jsonl",
    "mistral-large": FULL / "raw/mistral-large.jsonl", "deepseek-flash": GEN / "raw/deepseek-flash.jsonl",
    "glm-5-3-flash": GEN / "raw/glm-5-3-flash.jsonl", "glm-5-3": GEN / "raw/glm-5-3.jsonl",
    "base-4b": GEN / "raw/base-4b.jsonl", "sft-v2": GEN / "raw/sft-v2.jsonl", "sft-v3": GEN / "raw/sft-v3.jsonl",
}


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()] if p.is_file() else []


def metrics(rows: list[dict]) -> dict:
    """Same definition as code/metrics.py: acc = mean of the 3 per-class recalls; overall = correct/n."""
    out = {}
    recs = []
    for c in G3:
        s = [r for r in rows if r["gold"] == c]
        rec = 100 * sum(r["pred"] == c for r in s) / len(s) if s else 0.0
        out[SHORT[c]] = round(rec, 1)
        recs.append(rec)
    out["acc"] = round(sum(recs) / 3, 1)
    out["overall"] = round(100 * sum(r["pred"] == r["gold"] for r in rows) / len(rows), 1) if rows else None
    out["n"] = len(rows)
    return out


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def main():
    items = {r["uuid"]: r for r in jsonl(ITEMS)}
    result = {}
    for name, (tp, gp) in RUNS.items():
        T = {r["uuid"]: r for r in jsonl(tp) if r["uuid"] in items}
        G = {r["uuid"]: r for r in jsonl(gp) if r["uuid"] in items}
        if not T or not G:
            continue
        common = [u for u in items if u in T and u in G]
        judged = [u for u in common if T[u]["how"] == "judge"]
        pairs_all = [(T[u]["pred"], G[u]["pred"]) for u in common]
        pairs_j = [(T[u]["pred"], G[u]["pred"]) for u in judged]
        cm = Counter(pairs_j)
        used = [l for l in LABS if any(a == l or b == l for a, b in pairs_j)]
        result[name] = {
            "n": len(common),
            "n_free_text_judged": len(judged),
            "agreement_all": round(100 * sum(a == b for a, b in pairs_all) / len(common), 1),
            "agreement_judged": round(100 * sum(a == b for a, b in pairs_j) / len(judged), 1) if judged else None,
            "kappa_all": kappa(pairs_all),
            "kappa_judged": kappa(pairs_j),
            "confusion_judged_terra_rows_glm_cols": {SHORT[a]: {SHORT[b]: cm[(a, b)] for b in used} for a in used},
            "terra": metrics([T[u] for u in common]),
            "glm": metrics([G[u] for u in common]),
            "glm_failures": sum(G[u]["pred"] == "judge_fail" for u in common),
        }
    (HERE.parent / "agreement.json").write_text(json.dumps(result, indent=1) + "\n")

    lines = ["| row | n | free-text judged | agree (judged) | kappa (judged) | agree (all 600) | kappa (all) | acc Terra / GLM | tool Terra / GLM | ask Terra / GLM | refuse Terra / GLM | overall Terra / GLM |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|"]
    for name, r in result.items():
        t, g = r["terra"], r["glm"]
        lines.append(f"| {name} | {r['n']} | {r['n_free_text_judged']} | {r['agreement_judged']} | {r['kappa_judged']} | "
                     f"{r['agreement_all']} | {r['kappa_all']} | {t['acc']} / {g['acc']} | {t['tool']} / {g['tool']} | {t['ask']} / {g['ask']} | "
                     f"{t['refuse']} / {g['refuse']} | {t['overall']} / {g['overall']} |")
    lines.append("")
    for name, r in result.items():
        cm = r["confusion_judged_terra_rows_glm_cols"]
        cols = list(next(iter(cm.values())).keys())
        lines.append(f"**{name}**: Terra (rows) vs GLM (cols), free-text replies only")
        lines.append("")
        lines.append("| Terra \\ GLM | " + " | ".join(cols) + " |")
        lines.append("|---|" + "---:|" * len(cols))
        for a, row in cm.items():
            lines.append(f"| {a} | " + " | ".join(str(row[b]) for b in cols) + " |")
        lines.append("")
    (HERE.parent / "AGREEMENT_TABLES.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
