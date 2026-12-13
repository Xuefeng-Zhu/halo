"""BFCL v4 multi-turn for API models with native function calling (test-only outputs).

Mistral: chat completions + tools, temperature 0 (reasoning_effort none for Small 4, as in our single-turn run).
OpenAI GPT-6.1 Terra: Responses API + function tools, temperature 0, reasoning_effort none.
Request building, retries, usage/cost accounting and key handling come from ../eval_bfcl_mistral.py
(keys are read from the environment and never printed).

  /tmp/bfcl-venv/bin/python mt_api.py --model mistral-small-latest --tag mistral-small --per-cat 3 --cap 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import mt_core as C  # noqa: E402

C.bootstrap()
import eval_bfcl_mistral as E  # noqa: E402
import httpx  # noqa: E402


async def run_conv(client, conv: C.Conv, args, budget, sem):
    provider = "openai" if args.model.startswith("gpt") else "mistral"
    key_env = "OPENAI_API_KEY" if provider == "openai" else "MISTRAL_API_KEY"
    async with sem:
        while not conv.done:
            tools = E.sanitize_tools_schema(conv.tools)
            msgs = conv.responses_input() if provider == "openai" else conv.mistral_messages()
            try:
                data = await E.chat_completion(client, model=args.model, messages=msgs, tools=tools, mode="native",
                                               max_tokens=args.max_tokens, budget=budget, provider=provider,
                                               key_env=key_env, timeout=180.0)
            except E.BudgetExceeded:
                conv.abort("budget")
                return
            except Exception as exc:  # noqa: BLE001
                conv.abort(f"api_error: {str(exc)[:200]}")
                return
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            raw_calls = msg.get("tool_calls") or []
            calls = E.parse_native_tool_calls(raw_calls)
            ids = [(tc.get("id") if isinstance(tc, dict) else None) or f"c{conv.turn}x{conv.step}x{i}"
                   for i, tc in enumerate(raw_calls)][: len(calls)]
            text = E.message_text(msg.get("content"))
            u = data.get("usage") or {}
            conv.feed(calls, text, int(u.get("completion_tokens") or 0), int(u.get("prompt_tokens") or 0),
                      ch.get("finish_reason") == "length", call_ids=ids,
                      raw=json.dumps({"content": text, "tool_calls": calls}, ensure_ascii=False))


async def main_async(args):
    entries = C.load_entries(args.categories.split(",") if args.categories else None, args.per_cat)
    if args.ids:  # rerun specific ids (e.g. after an exhausted-retry 429), merged later with --merge-into
        entries = [e for e in entries if e["id"] in set(args.ids.split(","))]
    convs = [C.Conv(e, f"gen_{args.tag}") for e in entries]
    budget = E.Budget(args.cap)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    async with httpx.AsyncClient() as client:
        tasks = [asyncio.create_task(run_conv(client, c, args, budget, sem)) for c in convs]
        done = 0
        for t in asyncio.as_completed(tasks):
            await t
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"[{args.tag}] {done}/{len(tasks)} spent ${budget.spent:.3f} {time.time() - t0:.0f}s", flush=True)
    snap = budget.snapshot()
    payload = {"model": args.model, "tag": args.tag, "n": len(convs), "wall_s": time.time() - t0,
               "settings": {"max_tokens": args.max_tokens, "temperature": 0, "mode": "native",
                            "reasoning_effort": E.REASONING_EFFORT.get(args.model), "per_cat": args.per_cat},
               "cost": {k: snap[k] for k in ("spent_usd", "prompt_tokens", "completion_tokens", "cached_tokens",
                                             "reasoning_tokens")},
               "rows": [c.row() for c in convs]}
    out = HERE.parent / "results" / "bfcl_multiturn" / "raw" / f"{args.tag}{'_pilot' if args.per_cat else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge_into:
        base = json.loads(out.read_text())
        new = {r["id"]: r for r in payload["rows"] if not r["error"]}
        base["rows"] = [new.get(r["id"], r) for r in base["rows"]]
        for k in ("spent_usd", "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens"):
            base["cost"][k] = (base["cost"].get(k) or 0) + (payload["cost"].get(k) or 0)
        base.setdefault("reruns", []).append({"ids": sorted(new), "cost": payload["cost"]})
        payload = base
    out.write_text(json.dumps(payload, ensure_ascii=False))
    print(json.dumps(payload["cost"]), "->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--per-cat", type=int, default=0)
    ap.add_argument("--categories", default="")
    ap.add_argument("--cap", type=float, required=True, help="hard USD cap for this run")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--ids", default="", help="comma list of ids to (re)run")
    ap.add_argument("--merge-into", action="store_true", help="replace these ids' rows in the existing raw/<tag>.json")
    asyncio.run(main_async(ap.parse_args()))
