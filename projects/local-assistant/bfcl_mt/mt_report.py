"""Build results/bfcl_multiturn/{summary.json,tables.md} from scored raw runs.

  /tmp/bfcl-venv/bin/python mt_report.py   (scores any raw/<tag>.json without a _scores.json first)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import mt_core as C  # noqa: E402
from mt_score import score_file  # noqa: E402

OUT = HERE.parent / "results" / "bfcl_multiturn"
RUNS = [("base-4b", "Qwen3.5-4B base (bf16)"), ("sft-v2", "SFT v2 (bf16)"), ("sft-v3", "SFT v3 (bf16)"),
        ("qwen35-27b", "Qwen3.5-27B (bf16)"), ("mistral-small", "mistral-small-latest (API)"),
        ("gpt-terra", "gpt-6.1-terra (API, effort none)")]
CATS = ["base", "miss_param", "miss_func", "long_context", "overall"]


def main():
    sub = {e["id"] for e in C.load_entries(None, 50)}
    res = []
    for tag, label in RUNS:
        raw = OUT / "raw" / f"{tag}.json"
        if not raw.exists():
            continue
        sp = raw.with_name(f"{tag}_scores.json")
        r = json.loads(sp.read_text()) if sp.exists() else score_file(str(raw))
        sp.write_text(json.dumps(r, indent=1, ensure_ascii=False))
        p = json.loads(raw.read_text())
        valid = {s["id"]: s["valid"] for s in r["scores"]}
        sv = [valid[i] for i in sub if i in valid]
        spend = p.get("est_gpu_usd", (p.get("cost") or {}).get("spent_usd"))
        res.append({"tag": tag, "label": label, "summary": r["summary"], "wall_s": p.get("wall_s"),
                    "load_s": p.get("load_s"), "spend_usd": spend, "cost": p.get("cost"),
                    "sub200": {"n": len(sv), "accuracy": sum(sv) / max(len(sv), 1)}})
    L = ["## Accuracy (%), BFCL v4 multi-turn, official checker, 200 items per category", "",
         "| model | " + " | ".join(CATS) + " | ctx overflow | 200-item subset |",
         "|---|" + "---|" * (len(CATS) + 2)]
    for x in res:
        s = x["summary"]
        ov = s.get("overall", {}).get("overflow", 0)
        L.append(f"| {x['label']} | " + " | ".join(f"{s[c]['accuracy'] * 100:.1f}" if c in s else "-" for c in CATS)
                 + f" | {ov} | {x['sub200']['accuracy'] * 100:.1f} (n={x['sub200']['n']}) |")
    L += ["", "## Behaviour (all 800)", "",
          "| model | out tok/step | out tok/entry | steps/entry | steps/turn | force-quit | ctx overflow | truncated steps | wall (min) | spend ($) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in res:
        o = x["summary"]["overall"]
        L.append(f"| {x['label']} | {o['mean_out_tokens_per_step']:.1f} | {o['mean_out_tokens_per_entry']:.0f} | "
                 f"{o['mean_steps_per_entry']:.2f} | {o['mean_steps_per_turn']:.2f} | {o['force_quit']} | "
                 f"{o['overflow']} | {o['truncated_steps']} | {(x['wall_s'] or 0) / 60:.1f} | {x['spend_usd'] or 0:.2f} |")
    L += ["", "## Failure types (count of failed entries)", ""]
    for x in res:
        errs = {}
        for c, v in x["summary"].items():
            for k, n in (v.get("errors") or {}).items():
                errs[k.replace("multi_turn:", "")] = errs.get(k.replace("multi_turn:", ""), 0) + n
        L.append(f"- **{x['label']}**: " + ", ".join(f"{k} {n}" for k, n in sorted(errs.items(), key=lambda t: -t[1])))
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
