#!/usr/bin/env python3
"""When2Call generation mode for API models (TEST-ONLY outputs): native tool calling, temperature 0."""
import argparse, asyncio, json, os, sys, time
sys.path.insert(0, "/workspace/halo-private/projects/local-assistant"); sys.path.insert(0, "/workspace/halo-private/projects/local-assistant/bfcl_mt")
import mt_core as C; C.bootstrap()
import eval_bfcl_mistral as E, httpx
ap = argparse.ArgumentParser(); ap.add_argument("--items", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cap", type=float, default=3.0); ap.add_argument("--concurrency", type=int, default=8); ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
provider = "openai" if a.model.startswith("gpt") else "mistral"; key_env = "OPENAI_API_KEY" if provider == "openai" else "MISTRAL_API_KEY"
items = [json.loads(l) for l in open(a.items)]
if a.limit: items = items[:a.limit]
async def main():
    budget = E.Budget(a.cap); sem = asyncio.Semaphore(a.concurrency); res = {}
    async with httpx.AsyncClient() as client:
        async def one(it):
            async with sem:
                try:
                    tools = E.sanitize_tools_schema(it["tools"]) if it["tools"] else None
                    d = await E.chat_completion(client, model=a.model, messages=[{"role": "user", "content": it["question"]}], tools=tools,
                                                mode="native" if tools else "text", max_tokens=a.max_tokens, budget=budget, provider=provider, key_env=key_env, timeout=180.0)
                    ch = (d.get("choices") or [{}])[0]; m = ch.get("message") or {}
                    res[it["uuid"]] = {"uuid": it["uuid"], "content": E.message_text(m.get("content")), "tool_calls": m.get("tool_calls") or [], "finish": ch.get("finish_reason")}
                except Exception as e:
                    res[it["uuid"]] = {"uuid": it["uuid"], "content": "", "tool_calls": [], "finish": "error:" + str(e)[:150]}
        await asyncio.gather(*[one(i) for i in items])
    with open(a.out, "w") as f:
        for it in items: f.write(json.dumps(res[it["uuid"]], ensure_ascii=False) + "\n")
    snap = budget.snapshot(); print("TOTAL", a.model, f"${budget.spent:.4f}", {k: snap[k] for k in ("prompt_tokens","completion_tokens")})
    json.dump({"model": a.model, "spent_usd": budget.spent, **{k: snap[k] for k in ("prompt_tokens","completion_tokens","cached_tokens")}}, open(a.out + ".cost.json", "w"))
asyncio.run(main())
