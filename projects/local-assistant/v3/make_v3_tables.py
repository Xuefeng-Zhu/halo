"""results/v3_tables.md: base / v1 / v2 / v3 / 27B on OOD (per category), BFCL and the local 210 set."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent
J = lambda p: json.loads((R / p).read_text())
M = [("Qwen3.5-4B base", "base-4b", "tools_base_qwen35_4b", "la_base-4b"), ("v1", "sft-v1", "tools_sft_v1", "la_sft-v1"),
     ("v2", "sft-v2", "tools_sft_v2", "la_sft-v2"), ("**v3**", "sft-v3", "tools_sft_v3", "la_sft-v3"),
     ("Qwen3.5-27B (ceiling)", "ceiling-27b", "tools_ceiling_qwen35_27b", "la_ceiling-27b")]
C = ["single", "parallel", "multistep", "personal", "ask", "confirm", "no_tool", "escalate", "local_easy"]
L = ["### OOD test (323 items, 42 unseen tools; accuracy %)", "",
     "| model | overall | " + " | ".join(C) + " | en | zh | mix | esc P/R | mean tok |", "|---" * (len(C) + 7) + "|"]
for n, o, _, _ in M:
    m = J(f"ood/results/ood_{o}_metrics.json")
    e = m.get("escalation", {})
    L.append(f"| {n} | {100 * m['accuracy']:.1f} | " + " | ".join(f"{100 * m['per_category'][c]['accuracy']:.1f}" for c in C)
             + " | " + " | ".join(f"{100 * m['per_language'][x]['accuracy']:.1f}" for x in ("en", "zh", "mix"))
             + f" | {e.get('precision', 0):.2f}/{e.get('recall', 0):.2f} | {m['mean_output_tokens']:.0f} |")
L += ["", "### BFCL v4 AST and local 210-item set", "",
      "| model | BFCL overall | parallel | parallel_multiple | irrelevance | multiple | simple_python | BFCL mean tok | local 210 | local mean tok |", "|---" * 10 + "|"]
for n, _, b, la in M:
    m = J(f"results/{b}_metrics.json"); c = m["categories"]
    s = J(f"results/{la}_metrics.json"); s = s.get("summary", s)
    L.append(f"| {n} | {100 * m['overall_accuracy']:.2f} | " + " | ".join(f"{100 * c[k]['accuracy']:.1f}" for k in ("parallel", "parallel_multiple", "irrelevance", "multiple", "simple_python"))
             + f" | {m['mean_tokens']:.1f} | {100 * s['accuracy']:.1f} | {s['mean_output_tokens']:.1f} |")
(R / "results" / "v3_tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
