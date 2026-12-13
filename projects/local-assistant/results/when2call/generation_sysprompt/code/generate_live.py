#!/usr/bin/env python3
"""When2Call generation with a fixed system prompt. TEST-ONLY outputs. Never prints secrets.

Resumable: skips uuids already present with a non-error finish in --out.
Native tool calling, temperature 0, max 512 tokens (defaults).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, "/workspace/halo-private/projects/local-assistant")
sys.path.insert(0, "/workspace/halo-private/projects/local-assistant/bfcl_mt")
import mt_core as C

C.bootstrap()
import eval_bfcl_mistral as E
import httpx
import prices_extra
prices_extra.patch(E)


def load_done(path: str) -> dict:
    done = {}
    if not os.path.exists(path):
        return done
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        uid = row.get("uuid")
        if uid and not str(row.get("finish") or "").startswith("error"):
            done[uid] = row
    return done


def write_all(path: str, items: list, res: dict) -> None:
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            row = res.get(it["uuid"]) or {
                "uuid": it["uuid"],
                "content": "",
                "tool_calls": [],
                "finish": "error:missing",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system-prompt", required=True)
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    prompt = open(args.system_prompt, encoding="utf-8").read().strip()
    if not prompt:
        raise SystemExit("empty system prompt")

    provider = "openai" if args.model.startswith("gpt") else "mistral"
    key_env = "OPENAI_API_KEY" if provider == "openai" else "MISTRAL_API_KEY"
    items = [json.loads(l) for l in open(args.items, encoding="utf-8")]
    res = load_done(args.out)
    todo = [it for it in items if it["uuid"] not in res]
    print(
        f"generate {args.model} already={len(res)} todo={len(todo)} cap=${args.cap:.2f}",
        flush=True,
    )
    if not todo:
        snap_path = args.out + ".cost.json"
        if os.path.exists(snap_path):
            print("already complete", open(snap_path).read().strip(), flush=True)
        return

    async def run() -> None:
        budget = E.Budget(args.cap)
        sem = asyncio.Semaphore(args.concurrency)
        lock = asyncio.Lock()
        done_since_flush = 0

        async with httpx.AsyncClient() as client:

            async def one(it: dict) -> None:
                nonlocal done_since_flush
                async with sem:
                    if budget.stopped:
                        res[it["uuid"]] = {
                            "uuid": it["uuid"],
                            "content": "",
                            "tool_calls": [],
                            "finish": "error:budget",
                        }
                        return
                    tools = E.sanitize_tools_schema(it["tools"]) if it.get("tools") else None
                    messages = [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": it["question"]},
                    ]
                    try:
                        data = await E.chat_completion(
                            client,
                            model=args.model,
                            messages=messages,
                            tools=tools,
                            mode="native" if tools else "text",
                            max_tokens=args.max_tokens,
                            budget=budget,
                            provider=provider,
                            key_env=key_env,
                            timeout=180.0,
                        )
                        ch = (data.get("choices") or [{}])[0]
                        m = ch.get("message") or {}
                        rec = {
                            "uuid": it["uuid"],
                            "content": E.message_text(m.get("content")),
                            "tool_calls": m.get("tool_calls") or [],
                            "finish": ch.get("finish_reason"),
                        }
                    except Exception as e:
                        # Never include secrets; chat_completion already strips headers.
                        rec = {
                            "uuid": it["uuid"],
                            "content": "",
                            "tool_calls": [],
                            "finish": "error:" + str(e)[:150],
                        }
                    res[it["uuid"]] = rec
                    async with lock:
                        done_since_flush += 1
                        if done_since_flush >= 25:
                            write_all(args.out, items, res)
                            done_since_flush = 0

            await asyncio.gather(*[one(it) for it in todo])

        write_all(args.out, items, res)
        snap = budget.snapshot()
        prior = {}
        cfp = args.out + ".cost.json"
        if os.path.exists(cfp):
            try:
                prior = json.load(open(cfp))
            except Exception:
                prior = {}
        payload = {
            "model": args.model,
            "spent_usd": (prior.get("spent_usd") or 0) + budget.spent,
            "prompt_tokens": (prior.get("prompt_tokens") or 0) + snap["prompt_tokens"],
            "completion_tokens": (prior.get("completion_tokens") or 0) + snap["completion_tokens"],
            "cached_tokens": (prior.get("cached_tokens") or 0) + snap.get("cached_tokens", 0),
            "via": f"{provider}-live",
            "system_prompt": True,
            "test_only": True,
            "updated_unix": int(time.time()),
        }
        json.dump(payload, open(cfp, "w"), indent=1)
        n_ok = sum(1 for it in items if it["uuid"] in res and not str(res[it["uuid"]].get("finish") or "").startswith("error"))
        n_err = sum(1 for it in items if it["uuid"] not in res or str(res[it["uuid"]].get("finish") or "").startswith("error"))
        print(
            f"TOTAL {args.model} ${payload['spent_usd']:.4f} ok={n_ok} err={n_err} "
            f"tokens={payload['prompt_tokens']}+{payload['completion_tokens']}",
            flush=True,
        )
        if budget.stopped:
            raise SystemExit(f"budget cap ${args.cap:.2f} reached")

    asyncio.run(run())


if __name__ == "__main__":
    main()
