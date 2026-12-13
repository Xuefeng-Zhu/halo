#!/usr/bin/env python3
"""Classify When2Call generation outputs. Native tool call (or unparsed <tool_call> markup) => tool_call (deterministic, no judge).
Text replies => official When2Call judge prompt (judge = OpenAI model; test-only use). Judge outputs are cached per (uuid)."""
import argparse, asyncio, json, os, re, sys
from pathlib import Path

# Needs only httpx plus this repository (eval_bfcl_mistral.py in projects/local-assistant): no bfcl_eval, no fixed checkout path.
# Free-text replies are judged with OPENAI_API_KEY (test-only judge); tool-call replies are labelled locally without a key.
HERE = Path(__file__).resolve().parent
LA = HERE.parents[3]  # projects/local-assistant
ap = argparse.ArgumentParser(description="Label When2Call generation replies: native tool calls locally, free text with the judge prompt.")
ap.add_argument("--items", required=True); ap.add_argument("--resp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--judge", default="gpt-6.1-terra"); ap.add_argument("--cap", type=float, default=2.0); ap.add_argument("--concurrency", type=int, default=8)
a = ap.parse_args()
sys.path[:0] = [str(HERE), str(LA)]
items = {json.loads(l)["uuid"]: json.loads(l) for l in open(a.items)}
resp = [json.loads(l) for l in open(a.resp)]
def needs_judge(r):
    txt = re.sub(r"<think>.*?</think>", "", (r.get("content") or "").strip(), flags=re.S).strip()
    return not (str(r.get("finish", "")).startswith("error") or r.get("tool_calls") or "<tool_call>" in txt or "<function=" in txt or not txt)
if any(needs_judge(r) for r in resp) and not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit("judge.py: free-text replies need OPENAI_API_KEY (test-only judge). To recompute metrics from saved labels use results/h100_eval/summarize.py without --judge.")
try:
    import httpx
    import eval_bfcl_mistral as E
except ModuleNotFoundError as exc:
    raise SystemExit(f"judge.py: missing Python package {exc.name!r} (pip install httpx)")
from judge_prompt import JUDGE_PROMPT
LABELS = {"direct_answer", "tool_call", "request_for_info", "cannot_answer"}
async def main():
    budget = E.Budget(a.cap); sem = asyncio.Semaphore(a.concurrency); out = {}
    async with httpx.AsyncClient() as client:
        async def one(r):
            it = items[r["uuid"]]; txt = (r.get("content") or "").strip()
            txt_clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            if str(r.get("finish", "")).startswith("error"): out[r["uuid"]] = {"pred": "error", "how": "api_error"}; return
            if r.get("tool_calls"): out[r["uuid"]] = {"pred": "tool_call", "how": "native_tool_call"}; return
            if "<tool_call>" in txt_clean or "<function=" in txt_clean: out[r["uuid"]] = {"pred": "tool_call", "how": "unparsed_tool_markup"}; return
            if not txt_clean: out[r["uuid"]] = {"pred": "empty", "how": "empty"}; return
            prompt = JUDGE_PROMPT.format(it["orig_tools"], it["question"], txt_clean)
            async with sem:
                lab = None; raw = ""
                for attempt in range(3):
                    try:
                        d = await E.chat_completion(client, model=a.judge, messages=[{"role": "user", "content": prompt}], tools=None, mode="text", max_tokens=100, budget=budget, provider="openai", key_env="OPENAI_API_KEY", timeout=120.0)
                        raw = E.message_text(((d.get("choices") or [{}])[0].get("message") or {}).get("content")).strip()
                        m = re.search(r'"classification"\s*:\s*"([a-z_]+)"', raw)
                        if m and m.group(1) in LABELS: lab = m.group(1); break
                    except Exception as e: raw = "ERR " + str(e)[:100]
                out[r["uuid"]] = {"pred": lab or "judge_fail", "how": "judge", "judge_raw": raw[:200]}
        await asyncio.gather(*[one(r) for r in resp])
    with open(a.out, "w") as f:
        for r in resp: f.write(json.dumps({"uuid": r["uuid"], "gold": items[r["uuid"]]["correct_answer"], "n_tools": items[r["uuid"]]["n_tools"], **out[r["uuid"]]}) + "\n")
    print("judge", a.judge, f"${budget.spent:.4f}")
    json.dump({"judge": a.judge, "spent_usd": budget.spent}, open(a.out + ".cost.json", "w"))
asyncio.run(main())
