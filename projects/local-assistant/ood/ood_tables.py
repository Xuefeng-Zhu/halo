"""results/ood_<tag>_rows.jsonl -> results/ood_tables.md (per-category accuracy / mean output tokens, per language, per generator,
overall with and without the post-hoc flagged items)."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAGS = [("base-4b", "Qwen3.5-4B base"), ("sft-v1", "**v1 (ours)**"), ("sft-v2", "**v2 (ours)**"), ("ref-9b", "Qwen3.5-9B"),
        ("competitor-gemma4-e4b", "Gemma-4-E4B-it"), ("ceiling-27b", "Qwen3.5-27B")]
CATS = ["single", "parallel", "multistep", "personal", "ask", "confirm", "no_tool", "escalate", "local_easy"]


def main():
    flagged = set(re.findall(r"^### `([^`]+)`", (HERE / "flagged.md").read_text().split("## All eval models fail")[0], re.M))
    R = {t: [json.loads(x) for x in open(HERE / "results" / f"ood_{t}_rows.jsonl")] for t, _ in TAGS}
    M = {t: json.loads((HERE / "results" / f"ood_{t}_metrics.json").read_text()) for t, _ in TAGS}

    def acc(rows):
        return f"{100 * sum(r['correct'] for r in rows) / len(rows):.1f}" if rows else "-"

    hdr = "| | n | " + " | ".join(n for _, n in TAGS) + " |\n|---|---|" + "---|" * len(TAGS)
    L = ["Cell = accuracy % / mean output tokens (greedy, thinking off, vLLM on H100).", "", hdr]
    for c in CATS:
        n = M["base-4b"]["per_category"][c]["n"]
        L.append(f"| {c} | {n} | " + " | ".join(f"{100 * M[t]['per_category'][c]['accuracy']:.1f} / {M[t]['per_category'][c]['mean_output_tokens']:.0f}" for t, _ in TAGS) + " |")
    L.append(f"| **overall** | {M['base-4b']['n']} | " + " | ".join(f"**{100 * M[t]['accuracy']:.1f}** / {M[t]['mean_output_tokens']:.0f}" for t, _ in TAGS) + " |")
    L.append(f"| overall excl. {len(flagged)} flagged | {M['base-4b']['n'] - len(flagged)} | " + " | ".join(acc([r for r in R[t] if r['id'] not in flagged]) for t, _ in TAGS) + " |")
    for lg in ("en", "zh", "mix"):
        L.append(f"| lang={lg} | {M['base-4b']['per_language'][lg]['n']} | " + " | ".join(f"{100 * M[t]['per_language'][lg]['accuracy']:.1f}" for t, _ in TAGS) + " |")
    for g in ("openai", "mistral"):
        L.append(f"| generator={g} | {M['base-4b']['per_generator'][g]['n']} | " + " | ".join(f"{100 * M[t]['per_generator'][g]['accuracy']:.1f}" for t, _ in TAGS) + " |")
    L.append("| escalation P / R | 25 pos / 68 offered | " + " | ".join(f"{M[t]['escalation']['precision']:.2f} / {M[t]['escalation']['recall']:.2f}" for t, _ in TAGS) + " |")
    L.append("| gen seconds (323 prompts) | | " + " | ".join(f"{M[t]['gen_seconds']:.1f}" for t, _ in TAGS) + " |")
    L += ["", "Error counts:", ""] + [f"- {n}: " + ", ".join(f"{k} {v}" for k, v in sorted(M[t]["error_counts"].items(), key=lambda kv: -kv[1])) for t, n in TAGS]
    (HERE / "results" / "ood_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
