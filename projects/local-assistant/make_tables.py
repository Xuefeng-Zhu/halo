"""Render the README result tables from results/*.json (python make_tables.py > results/tables.md)."""
import json
from pathlib import Path

R = Path(__file__).parent / "results"
J = lambda f: json.loads((R / f).read_text())
BF = [("Qwen3.5-4B base", "tools_base_qwen35_4b"), ("Qwen3.5-4B SFT v1", "tools_sft_v1"), ("Qwen3.5-4B SFT v2", "tools_sft_v2"), ("**Qwen3.5-4B SFT v3**", "tools_sft_v3"), ("Qwen3.5-9B", "tools_ref_qwen35_9b"),
      ("Qwen3.5-27B (ceiling)", "tools_ceiling_qwen35_27b"), ("Gemma-4-E4B-it", "tools_competitor_gemma4_e4b")]
CATS = ["simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple", "irrelevance"]
LA = [("Qwen3.5-4B base", "la_base-4b"), ("Qwen3.5-4B SFT v1", "la_sft-v1"), ("Qwen3.5-4B SFT v2", "la_sft-v2"), ("**Qwen3.5-4B SFT v3**", "la_sft-v3"), ("Qwen3.5-9B", "la_ref-9b"),
      ("Qwen3.5-27B (ceiling)", "la_ceiling-27b"), ("Gemma-4-E4B-it", "la_competitor-gemma4-e4b")]
LCATS = ["single", "home", "personal", "parallel", "confirm", "confirmed", "multistep_first", "multistep_next", "ask", "no_tool",
         "escalate", "local_easy"]

print("### BFCL v4 AST (non-live, thinking off, greedy) — accuracy % (mean output tokens)\n")
print("| model | overall | " + " | ".join(CATS) + " | mean tok |")
print("|---" * (len(CATS) + 3) + "|")
for name, f in BF:
    m = J(f + "_metrics.json")
    c = m["categories"]
    print(f"| {name} | {100 * m['overall_accuracy']:.2f} | " + " | ".join(
        f"{100 * c[k]['accuracy']:.1f} ({c[k]['mean_tokens']:.0f})" for k in CATS) + f" | {m['mean_tokens']:.1f} |")

print("\n### Local-assistant test (210 items: en 141 / zh 41 / zh-en mix 28) — accuracy\n")
print("| model | overall | " + " | ".join(LCATS) + " | en | zh | mix | esc P | esc R | mean tok |")
print("|---" * (len(LCATS) + 8) + "|")
for name, f in LA:
    s = J(f + "_metrics.json")
    s = s.get("summary", s)
    pc, pl, e = s["per_category"], s["per_language"], s["escalation"]
    print(f"| {name} | {100 * s['accuracy']:.1f} | " + " | ".join(f"{100 * pc[k]['accuracy']:.0f}" for k in LCATS)
          + " | " + " | ".join(f"{100 * pl[k]['accuracy']:.0f}" for k in ("en", "zh", "mix"))
          + f" | {e['precision']:.2f} | {e['recall']:.2f} | {s['mean_output_tokens']:.1f} |")

print("\n### CPU (llama.cpp b12907, Q4_K_M, 8 vCPU Xeon, 1 request at a time)\n")
print("| model | local acc (40-item subset) | BFCL acc (35-item subset) | prompt tok/s | gen tok/s | mean latency local (s) | mean gen tok local |")
print("|---|---|---|---|---|---|---|")
for name, tag in [("Qwen3.5-4B base Q4_K_M", "base-q4"), ("Qwen3.5-4B SFT v1 Q4_K_M", "sft-v1-q4"), ("Qwen3.5-4B SFT v2 Q4_K_M", "sft-v2-q4"), ("Qwen3.5-4B SFT v3 Q4_K_M", "sft-v3-q4")]:
    p = R / f"cpu_{tag}_metrics.json"
    if not p.exists():
        continue
    m = J(p.name)
    b = R / f"cpu_bfcl_{tag}_metrics.json"
    bacc = f"{100 * J(b.name)['overall_accuracy']:.1f}" if b.exists() else "n/a"
    sp = m["local"]["speed"]
    print(f"| {name} | {100 * m['local']['accuracy']:.1f} | {bacc} | {sp['prompt_tps']:.0f} | {sp['gen_tps']:.1f} | "
          f"{sp['mean_wall_s']:.1f} | {sp['mean_gen_tokens']:.0f} |")
