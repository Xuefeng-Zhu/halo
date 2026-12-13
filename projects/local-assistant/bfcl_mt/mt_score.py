"""Score raw multi-turn runs with the official bfcl-eval checker and print per-category metrics.

  /tmp/bfcl-venv/bin/python mt_score.py ../results/bfcl_multiturn/raw/sft-v3_pilot.json [...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import mt_core as C  # noqa: E402


def score_file(path: str) -> dict:
    p = json.loads(Path(path).read_text())
    rows = p["rows"]
    scores = C.score_rows(rows, f"score_{p['tag']}")
    summ = C.summarize(rows, scores)
    return {"tag": p["tag"], "model": p["model"], "summary": summ, "scores": scores}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        r = score_file(f)
        out = Path(f).with_name(Path(f).stem + "_scores.json")
        out.write_text(json.dumps(r, indent=1, ensure_ascii=False))
        s = r["summary"]
        print(r["tag"], " | ".join(f"{k}: {v['accuracy']*100:.1f} ({v['correct']}/{v['n']})" for k, v in s.items()))
        o = s["overall"]
        print(f"   tok/step {o['mean_out_tokens_per_step']:.1f} steps/entry {o['mean_steps_per_entry']:.2f} "
              f"steps/turn {o['mean_steps_per_turn']:.2f} trunc {o['truncated_steps']} overflow {o['overflow']} "
              f"force_quit {o['force_quit']}")
        for k, v in s.items():
            if k != "overall":
                print("  ", k, v["errors"])
