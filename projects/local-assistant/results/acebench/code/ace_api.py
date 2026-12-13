#!/usr/bin/env python3
"""ACEBench inference for API models (TEST-ONLY outputs). Same official ACEBench prompts, items and result format as ace_gen.py
(plain-text [Api(k=v)] format, system+user chat messages, no native tool schema -- that is how ACEBench itself calls API models).
Request building/retries/cost accounting reuse eval_bfcl_mistral.py; keys come from the environment and are never printed."""
import argparse, asyncio, importlib.util, json, os, re, sys, time
sys.path.insert(0, "/workspace/halo-private/projects/local-assistant")
sys.path.insert(0, "/workspace/halo-private/projects/local-assistant/bfcl_mt")
import mt_core as C
C.bootstrap()
import eval_bfcl_mistral as E
import httpx
spec = importlib.util.spec_from_file_location("ace_gen_lib", "/workspace/ace-sm/code/ace_gen.py")
src = open("/workspace/ace-sm/code/ace_gen.py").read().replace("\nmain()\n", "\n")
G = {}; exec(compile(src, "ace_gen", "exec"), G)
CATS = G["CATS"]; load_prompts = G["load_prompts"]; build_messages = G["build_messages"]

async def main_async(a):
    root = "/workspace/benchmark-research/ACEBench"
    provider = "openai" if a.model.startswith("gpt") else "mistral"
    key_env = "OPENAI_API_KEY" if provider == "openai" else "MISTRAL_API_KEY"
    budget = E.Budget(a.cap); sem = asyncio.Semaphore(a.concurrency)
    async with httpx.AsyncClient() as client:
        async def one(m, lang, cat, c, res):
            msgs = build_messages(m, lang, c, cat)
            async with sem:
                try:
                    d = await E.chat_completion(client, model=a.model, messages=msgs, tools=None, mode="text", max_tokens=a.max_tokens,
                                                budget=budget, provider=provider, key_env=key_env, timeout=180.0)
                    ch = (d.get("choices") or [{}])[0]; msg = ch.get("message") or {}
                    txt = E.message_text(msg.get("content")); fin = ch.get("finish_reason")
                except Exception as e:  # noqa
                    txt, fin = "", "error:" + str(e)[:150]
            res[c["id"]] = (re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip(), fin)
        for lang in a.langs.split(","):
            m = load_prompts(root, lang)
            for cat in a.cats.split(","):
                cases = [json.loads(l) for l in open(f"{root}/data_all/data_{lang}/data_{cat}.json", encoding="utf-8")]
                if a.limit: cases = cases[:a.limit]
                d = f"{a.out}/result_{lang}/{a.tag}"; os.makedirs(d, exist_ok=True)
                fp = f"{d}/data_{cat}_result.json"
                if os.path.exists(fp) and sum(1 for _ in open(fp)) == len(cases): continue
                res = {}; t0 = time.time()
                await asyncio.gather(*[one(m, lang, cat, c, res) for c in cases])
                with open(fp, "w", encoding="utf-8") as f, open(f"{d}/data_{cat}_meta.jsonl", "w", encoding="utf-8") as g:
                    for c in cases:
                        f.write(json.dumps({"id": c["id"], "result": res[c["id"]][0]}, ensure_ascii=False) + "\n")
                        g.write(json.dumps({"id": c["id"], "finish": res[c["id"]][1]}) + "\n")
                print(f"[{a.tag}] {lang} {cat} n={len(cases)} {time.time()-t0:.0f}s spent ${budget.spent:.3f}", flush=True)
    snap = budget.snapshot()
    json.dump({"model": a.model, "tag": a.tag, "cost": {k: snap[k] for k in ("spent_usd","prompt_tokens","completion_tokens","cached_tokens","reasoning_tokens")}},
              open(f"{a.out}/cost_{a.tag}{'_pilot' if a.limit else ''}.json", "w"), indent=1)
    print("TOTAL", a.tag, f"${budget.spent:.4f}")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--langs", default="zh,en"); ap.add_argument("--cats", default=",".join(CATS))
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--cap", type=float, default=3.0)
ap.add_argument("--concurrency", type=int, default=8); ap.add_argument("--max-tokens", type=int, default=1024)
asyncio.run(main_async(ap.parse_args()))
