"""DRAFT, not run. Build the "shortest correct answer" dataset.

Pipeline: math prompts (GSM8K train) -> sample N answers from an OpenAI-compatible API
-> check the final answer by rule -> keep the shortest correct answer (SFT row) and
(shortest correct, longer correct / wrong) pairs (preference rows).

Keys come from the environment (not set yet):
  OPENROUTER_API_KEY   https://openrouter.ai/api/v1
  NEBIUS_API_KEY       https://api.tokenfactory.nebius.com/v1/
Usage:
  python gen_data.py --provider nebius --model <MODEL_ID> --n 8 --limit 2000 --out data
Model IDs: pick from the provider's console / model list (not decided).
"""
import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from openai import AsyncOpenAI  # pip install openai datasets

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1/", "NEBIUS_API_KEY"),
}
SYSTEM = "Solve the problem step by step, concisely, and put the final numeric answer in \\boxed{}."


def last_boxed(text: str):
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    return m[-1].strip().replace(",", "").replace("$", "") if m else None


def gold(answer: str) -> str:  # GSM8K: "... #### 42"
    return answer.split("####")[-1].strip().replace(",", "")


def same(a, b) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


async def sample(client, model, question, n, sem):
    async with sem:
        try:
            r = await client.chat.completions.create(
                model=model, n=n, temperature=1.0, max_tokens=1024,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": question}],
            )
            return [(c.message.content or "", r.usage.completion_tokens // n) for c in r.choices]
        except Exception as e:  # rate limits etc. Baseten/Nebius limits differ; tune --concurrency
            print("error:", repr(e)[:200])
            return []


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=PROVIDERS, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    base, key_env = PROVIDERS[a.provider]
    client = AsyncOpenAI(base_url=base, api_key=os.environ[key_env])
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train").select(range(a.limit))

    sem = asyncio.Semaphore(a.concurrency)
    results = await asyncio.gather(*[sample(client, a.model, r["question"], a.n, sem) for r in ds])

    out = Path(a.out); out.mkdir(exist_ok=True)
    sft, pref = [], []
    for row, outs in zip(ds, results):
        g = gold(row["answer"])
        scored = [(t, len(t), same(last_boxed(t), g)) for t, _ in outs]   # length in chars as a proxy
        good = sorted([s for s in scored if s[2]], key=lambda s: s[1])
        if not good:
            continue
        best = good[0]
        prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
        sft.append({"messages": prompt + [{"role": "assistant", "content": best[0]}]})
        worse = [s for s in scored if s[0] != best[0] and (not s[2] or s[1] > 1.3 * best[1])]
        if worse:  # pair: shortest-correct vs a longer-correct or wrong answer
            pref.append({"prompt": prompt, "chosen": [{"role": "assistant", "content": best[0]}],
                         "rejected": [{"role": "assistant", "content": worse[0][0]}]})
    (out / "sft_short_correct.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft))
    (out / "pref_pairs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pref))
    print(f"prompts={len(ds)} sft_rows={len(sft)} pref_rows={len(pref)}")
    # TODO: dedupe vs eval set; keep generator model + prompt in a README for the writeup;
    # TODO(verify): preference-row field format against docs/data.md (dataset-formats).


if __name__ == "__main__":
    asyncio.run(main())
