"""Combine open-model results (results/ood_<tag>_*) and hosted-API results (results/ood_api_<tag>_*) -> results/ood_api_tables.md"""
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ood_checker import summarize  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CATS = ["single", "parallel", "multistep", "personal", "ask", "confirm", "no_tool", "escalate", "local_easy"]
COLS = [("ood_base-4b", "Qwen3.5-4B base"), ("ood_sft-v1", "v1 (ours)"), ("ood_sft-v2", "v2 (ours)"), ("ood_ceiling-27b", "Qwen3.5-27B"),
        ("ood_api_ministral-3b", "Ministral 3B"), ("ood_api_ministral-8b", "Ministral 8B"), ("ood_api_ministral-14b", "Ministral 14B"),
        ("ood_api_mistral-small", "Mistral Small 4"), ("ood_api_mistral-large", "Mistral Large 4"),
        ("ood_api_gpt-6-luna", "GPT-6 Luna"), ("ood_api_gpt-6.1-terra", "GPT-6.1 Terra"), ("ood_api_gpt-6.2-sol", "GPT-6.2 Sol")]


def main():
    flagged = set(re.findall(r"^### `([^`]+)`", (HERE / "flagged.md").read_text().split("## All eval models fail")[0], re.M))
    M = {t: json.loads((RES / f"{t}_metrics.json").read_text()) for t, _ in COLS}
    R = {t: [json.loads(x) for x in open(RES / f"{t}_rows.jsonl")] for t, _ in COLS}
    for t, _ in COLS:
        if t.startswith("ood_api_"):  # rows were written before scoring: score now (same checker) and store correct/error in the file
            summarize(R[t])
            with open(RES / f"{t}_rows.jsonl", "w") as f:
                for r in R[t]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hdr = "| | n | " + " | ".join(n for _, n in COLS) + " |\n|---|---|" + "---|" * len(COLS)
    pct = lambda x: f"{100 * x:.1f}"
    L = ["## Accuracy % (same scorer `ood_checker.py`, 323 items)", "", hdr]
    n_of = lambda c: M[COLS[0][0]]["per_category"][c]["n"]
    for c in CATS:
        L.append(f"| {c} | {n_of(c)} | " + " | ".join(pct(M[t]["per_category"][c]["accuracy"]) for t, _ in COLS) + " |")
    L.append(f"| **overall** | {M[COLS[0][0]]['n']} | " + " | ".join(f"**{pct(M[t]['accuracy'])}**" for t, _ in COLS) + " |")
    L.append(f"| overall excl. {len(flagged)} flagged | {M[COLS[0][0]]['n'] - len(flagged)} | " + " | ".join(
        pct(sum(r['correct'] for r in R[t] if r['id'] not in flagged) / sum(1 for r in R[t] if r['id'] not in flagged)) for t, _ in COLS) + " |")
    for lg in ("en", "zh", "mix"):
        L.append(f"| lang={lg} | {M[COLS[0][0]]['per_language'][lg]['n']} | " + " | ".join(pct(M[t]["per_language"][lg]["accuracy"]) for t, _ in COLS) + " |")
    L += ["", "## Who wrote the item (self-written vs other-written)", "",
          "Items were written by OpenAI models (173: gpt-6.2-astra / gpt-6.2-sol) or by Mistral Large 4 (150), each cross-verified by the other family.",
          "Expectation if there is self-preference: GPT models score higher on `openai`-written items, Mistral models higher on `mistral`-written items.", "", hdr]
    for g in ("openai", "mistral"):
        L.append(f"| written by {g} | {M[COLS[0][0]]['per_generator'][g]['n']} | " + " | ".join(pct(M[t]["per_generator"][g]["accuracy"]) for t, _ in COLS) + " |")
    L.append("| gap (openai-written minus mistral-written), points | | " + " | ".join(
        f"{100 * (M[t]['per_generator']['openai']['accuracy'] - M[t]['per_generator']['mistral']['accuracy']):+.1f}" for t, _ in COLS) + " |")
    L += ["", "Same split by category (accuracy % on openai-written / mistral-written items):", "", hdr]
    for c in CATS:
        cells = []
        for t, _ in COLS:
            a = [r["correct"] for r in R[t] if r["category"] == c and r["generator"].startswith("openai")]
            b = [r["correct"] for r in R[t] if r["category"] == c and r["generator"].startswith("mistral")]
            cells.append(f"{pct(sum(a) / len(a))} / {pct(sum(b) / len(b))}")
        na = sum(1 for r in R[COLS[0][0]] if r["category"] == c and r["generator"].startswith("openai"))
        nb = sum(1 for r in R[COLS[0][0]] if r["category"] == c and r["generator"].startswith("mistral"))
        L.append(f"| {c} | {na} / {nb} | " + " | ".join(cells) + " |")
    L += ["", "## Mean output tokens per answer", "",
          "Open models: generated tokens. API models: `completion_tokens` as billed (for GPT includes hidden reasoning tokens; for Mistral Large includes its thinking block).", "", hdr]
    for c in CATS:
        L.append(f"| {c} | {n_of(c)} | " + " | ".join(f"{M[t]['per_category'][c]['mean_output_tokens']:.0f}" for t, _ in COLS) + " |")
    L.append(f"| **overall** | {M[COLS[0][0]]['n']} | " + " | ".join(f"**{M[t]['mean_output_tokens']:.0f}**" for t, _ in COLS) + " |")
    L.append("| of which reasoning tokens | | " + " | ".join(f"{M[t].get('mean_reasoning_tokens', 0):.0f}" if t.startswith("ood_api") else "-" for t, _ in COLS) + " |")
    L += ["", "## Escalation precision / recall and errors", "", hdr.replace("| | n |", "| | |"),]
    L.append("| escalation P / R | | " + " | ".join(f"{M[t]['escalation']['precision']:.2f} / {M[t]['escalation']['recall']:.2f}" if M[t]["escalation"]["precision"] is not None and M[t]["escalation"]["recall"] is not None else "-" for t, _ in COLS) + " |")
    L.append("| api errors (counted wrong) | | " + " | ".join(str(M[t].get("api_errors", "-")) for t, _ in COLS) + " |")
    L += [""] + [f"- {n}: " + ", ".join(f"{k} {v}" for k, v in sorted(M[t]["error_counts"].items(), key=lambda kv: -kv[1])) for t, n in COLS]
    sp = json.loads((RES / "ood_api_spend.json").read_text())
    L += ["", "## API spend (list prices, from logged usage)", "", "| model | USD |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in sp.items()] + [f"| **total** | **{sum(sp.values()):.3f}** |"]
    (RES / "ood_api_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
