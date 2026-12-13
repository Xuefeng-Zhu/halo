"""Second verifier (gpt-6.2-sol, filter only) on the confirm/ask scenarios Mistral did not agree with.

Same protocol as build_v3.py verify: blind next-turn decision under POLICY, compared with the gold label.
  python gpt_verify.py --pilot 50          # estimate cost
  python gpt_verify.py --budget 5          # run the rest, stop when the projected total would pass the cap
Every verdict (incl. raw action) is appended to /workspace/local-assistant-work/v3/gpt_verify.jsonl (resumable).
"""
import argparse
import concurrent.futures as cf
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import nebius as N  # noqa: E402
import build_v3 as B  # noqa: E402

W = Path("/workspace/local-assistant-work/v3")
OUT = W / "gpt_verify.jsonl"


def gpt_cost():
    return sum(json.loads(x)["cost"] for x in open(N.COST_LOG) if '"verify_gpt"' in x)


def check(it):
    o = it["out"]
    msg = (f"SYSTEM PROMPT:\n{it['system']}\n\nTOOLS:\n{json.dumps([t['function'] for t in it['tools']], ensure_ascii=False)}\n\n"
           f"CONVERSATION:\n{json.dumps([{'role': 'user', 'content': o['user']}], ensure_ascii=False)}")
    try:
        v = N.extract_json(N.gpt_chat([{"role": "system", "content": B.POLICY}, {"role": "user", "content": msg}])) or {}
    except Exception:  # noqa: BLE001
        v = {}
    act = v.get("action")
    return {"slot": it["slot"], "category": it["category"], "model": it["model"], "gold": B.GOLD_ACTION[it["category"]],
            "gpt_action": act, "agree": act == B.GOLD_ACTION[it["category"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--budget", type=float, default=5.0)
    a = ap.parse_args()
    ver = {json.loads(x)["slot"] for x in open(W / "verified.jsonl")}
    done = {json.loads(x)["slot"] for x in open(OUT)} if OUT.exists() else set()
    pool = [it for it in B.jl(W / "decon.jsonl") if it["category"] in ("confirm", "ask") and it["slot"] not in ver]
    random.Random(9).shuffle(pool)
    todo = [it for it in pool if it["slot"] not in done]
    print("pool", len(pool), "todo", len(todo), flush=True)
    if a.pilot:
        todo = todo[:a.pilot]
    n_done = len(done)
    with open(OUT, "a") as f, cf.ThreadPoolExecutor(8) as ex:
        for i in range(0, len(todo), 40):
            spent = gpt_cost()
            per = spent / max(1, n_done)
            if n_done and spent + per * 40 > a.budget:
                print(f"stop: spent ${spent:.2f}, per item ${per:.4f}", flush=True)
                break
            for r in ex.map(check, todo[i:i + 40]):
                f.write(json.dumps(r) + "\n"); f.flush()
                n_done += 1
            print(n_done, f"${gpt_cost():.3f}", flush=True)
    rows = [json.loads(x) for x in open(OUT)]
    agg = {}
    for r in rows:
        k = r["category"]
        agg.setdefault(k, [0, 0, {}])
        agg[k][0] += r["agree"]; agg[k][1] += 1
        agg[k][2][str(r["gpt_action"])] = agg[k][2].get(str(r["gpt_action"]), 0) + 1
    print(json.dumps({"n": len(rows), "gpt_cost": round(gpt_cost(), 3), "by_cat": agg}, indent=1))


if __name__ == "__main__":
    main()
