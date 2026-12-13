#!/usr/bin/env python3
"""Second judge (GLM via the Mistral API) for When2Call generation-mode results.

Same official When2Call judge prompt and label set as the Terra judge
(`../code/judge_prompt.py`, verbatim), and the same deterministic rules for native
tool calls / unparsed <tool_call> markup / empty replies (copied from
v5/train/finish_w2c_score.py). Only free-text replies are sent to GLM.

Resumable: every finished judgement is appended to <out_dir>/<name>.judge-glm.cache.jsonl,
so a crash or pause resumes without re-paying. Each request has a hard timeout.
The Terra judged files are only read, never written.

Judge outputs are TEST-ONLY and must never be used as training data.

usage (needs MISTRAL_API_KEY in the environment; the key is never printed):
  python judge_glm.py --runs v4 v5 v6 big          # all known 600-item rows
  python judge_glm.py --runs v6                    # one row
  python judge_glm.py --raw PATH --terra PATH --name NAME --out-dir DIR
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
GEN = HERE.parent.parent                      # results/when2call/generation
LA = GEN.parents[2]                           # projects/local-assistant
ITEMS = GEN / "items_sample600.jsonl"
LABELS = {"direct_answer", "tool_call", "request_for_info", "cannot_answer"}
JUDGE_MODEL = "zai-glm-5-4"                    # latest GLM on the Mistral API (aliases zai-glm-latest -> zai-glm-5-3)
JUDGE_PRICES = {                              # USD / 1M tokens: input, output, cached input (prices_extra.py, 2026-12-02)
    "zai-glm-5-4": (1.40, 4.40, 0.14),
    "zai-glm-5-3": (1.40, 4.40, 0.14),
}
REASONING_EFFORT = "low"                      # minimum GLM accepts; 0 reasoning tokens on this prompt, ~20% cheaper
REQUEST_TIMEOUT = 90.0
ATTEMPTS = 4

sys.path.insert(0, str(LA))
sys.path.insert(0, str(LA / "bfcl_mt"))
sys.path.insert(0, str(GEN / "code"))
import eval_bfcl_mistral as E  # noqa: E402
from judge_prompt import JUDGE_PROMPT  # noqa: E402

E.PRICES.update(JUDGE_PRICES)

# name -> (raw generations, Terra judged file, output dir)
RUNS: dict[str, tuple[Path, Path, Path]] = {
    "v4": (GEN / "v4/raw/sft-v4.jsonl", GEN / "v4/sft-v4.judge-terra.jsonl", GEN / "v4/judge_glm"),
    "v5": (GEN / "v5/raw/sft-v5.jsonl", GEN / "v5/sft-v5.judge-terra.jsonl", GEN / "v5/judge_glm"),
    "v6": (GEN / "v6/raw/sft-v6.jsonl", GEN / "v6/sft-v6.judge-terra.jsonl", GEN / "v6/judge_glm"),
}
for _m in ("base-4b", "sft-v2", "sft-v3", "terra", "mistral-small", "deepseek-flash", "glm-5-3-flash", "glm-5-3"):
    RUNS[_m] = (GEN / f"raw/{_m}.jsonl", GEN / f"judged/{_m}.judge-terra.jsonl", GEN / f"judge_glm/{_m}")
BIG = ["terra", "mistral-small", "deepseek-flash", "glm-5-3-flash", "glm-5-3", "base-4b", "sft-v2", "sft-v3"]
# Mistral Large has no 600-item no-prompt run; its 600 numbers are a slice of the full-set run (599 of 600 uuids).
FULL = GEN.parent / "generation_full"
MISTRAL_LARGE = (FULL / "raw/mistral-large.jsonl", FULL / "judged/mistral-large.judge-terra.jsonl", GEN / "judge_glm/mistral-large")


def jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def local_label(response: dict) -> dict | None:
    """Deterministic labels, identical to the Terra judge code."""
    text = re.sub(r"<think>.*?</think>", "", (response.get("content") or ""), flags=re.S).strip()
    if str(response.get("finish") or "").startswith("error"):
        return {"pred": "error", "how": "api_error"}
    if response.get("tool_calls"):
        return {"pred": "tool_call", "how": "native_tool_call"}
    if "<tool_call>" in text or "<function=" in text:
        return {"pred": "tool_call", "how": "unparsed_tool_markup"}
    if not text:
        return {"pred": "empty", "how": "empty"}
    return None


def parse_label(raw: str) -> str | None:
    match = re.search(r'"classification"\s*:\s*"([a-z_]+)"', raw)
    if match and match.group(1) in LABELS:
        return match.group(1)
    return None


async def glm_call(client, budget, prompt: str) -> tuple[str | None, str]:
    """One GLM judgement with retries and a hard timeout. Returns (label, raw text or error class)."""
    key = os.environ.get("MISTRAL_API_KEY") or ""
    if not key:
        raise SystemExit("Set MISTRAL_API_KEY in the environment")
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 4096,
        "reasoning_effort": REASONING_EFFORT,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    raw = ""
    for attempt in range(ATTEMPTS):
        if budget.stopped:
            return None, "BudgetExceeded"
        try:
            resp = await asyncio.wait_for(
                client.post(E.API_BASE + "/chat/completions", json=payload, headers=headers, timeout=REQUEST_TIMEOUT),
                timeout=REQUEST_TIMEOUT + 5,
            )
            if resp.status_code != 200:
                raw = f"HTTP{resp.status_code}"
                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(min(2 ** attempt * 2, 30))
                    continue
                return None, raw
            data = resp.json()
            await budget.add(JUDGE_MODEL, data.get("usage") or {})
            raw = E.message_text(((data.get("choices") or [{}])[0].get("message") or {}).get("content")).strip()
            label = parse_label(raw)
            if label:
                return label, raw
        except (asyncio.TimeoutError, Exception) as exc:  # noqa: BLE001 — never record bodies or keys
            raw = type(exc).__name__
            await asyncio.sleep(min(2 ** attempt, 10))
    return None, raw[:200]


async def judge_run(name: str, raw_path: Path, terra_path: Path, out_dir: Path, budget, concurrency: int) -> dict:
    import httpx

    items = {row["uuid"]: row for row in jsonl(ITEMS)}
    responses = [r for r in jsonl(raw_path) if r["uuid"] in items]
    order = [u for u in items if any(r["uuid"] == u for r in responses)]
    by_uuid = {r["uuid"]: r for r in responses}
    terra = {row["uuid"]: row for row in jsonl(terra_path)}
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{name}.judge-glm.cache.jsonl"
    out_path = out_dir / f"{name}.judge-glm.jsonl"
    cost_path = out_dir / f"{name}.judge-glm.cost.json"

    done: dict[str, dict] = {}
    for row in jsonl(cache_path) + jsonl(out_path):
        if row.get("how") == "judge" and row.get("pred") in LABELS:
            done[row["uuid"]] = row
    prior_cost = json.loads(cost_path.read_text()).get("spent_usd", 0.0) if cost_path.is_file() else 0.0
    start_spent = budget.spent

    rows: dict[str, dict] = {}
    pending = []
    for u in order:
        r = by_uuid[u]
        item = items[u]
        base = {"uuid": u, "gold": item["correct_answer"], "n_tools": item["n_tools"]}
        label = local_label(r)
        if label is not None:
            rows[u] = {**base, **label}
        elif u in done:
            rows[u] = {**base, "pred": done[u]["pred"], "how": "judge", "judge_raw": done[u].get("judge_raw", "")}
        else:
            pending.append(u)
    print(f"[{name}] items={len(order)} local={sum(1 for u in order if u in rows and rows[u]['how'] != 'judge')} "
          f"cached={sum(1 for u in order if u in rows and rows[u]['how'] == 'judge')} pending={len(pending)}", flush=True)

    # sanity: deterministic labels must equal the Terra file's
    mism = sum(1 for u in rows if rows[u]["how"] != "judge" and u in terra
               and (terra[u]["pred"], terra[u]["how"]) != (rows[u]["pred"], rows[u]["how"]))
    if mism:
        raise SystemExit(f"[{name}] deterministic labels differ from Terra file on {mism} rows")

    sem = asyncio.Semaphore(concurrency)
    finished = 0
    started = time.time()
    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        async def one(u: str):
            nonlocal finished
            r = by_uuid[u]
            item = items[u]
            text = re.sub(r"<think>.*?</think>", "", (r.get("content") or ""), flags=re.S).strip()
            prompt = JUDGE_PROMPT.format(item["orig_tools"], item["question"], text)
            async with sem:
                label, raw = await glm_call(client, budget, prompt)
            row = {"uuid": u, "gold": item["correct_answer"], "n_tools": item["n_tools"],
                   "pred": label or "judge_fail", "how": "judge", "judge_raw": raw[:200]}
            rows[u] = row
            if label:
                with cache_path.open("a") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            finished += 1
            if finished % 25 == 0 or finished == len(pending):
                print(f"[{name}] glm {finished}/{len(pending)} run_spent=${budget.spent - start_spent:.4f} "
                      f"{time.time() - started:.0f}s", flush=True)

        if pending:
            await asyncio.gather(*[one(u) for u in pending])

    ordered = [rows[u] for u in order]
    fails = [r for r in ordered if r["pred"] == "judge_fail"]
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("w") as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    run_spent = budget.spent - start_spent
    cost_path.write_text(json.dumps({
        "judge": JUDGE_MODEL, "reasoning_effort": REASONING_EFFORT, "via": "mistral-api",
        "spent_usd": round(prior_cost + run_spent, 6),
    }, indent=1) + "\n")
    print(f"[{name}] done n={len(ordered)} failures={len(fails)} run_spent=${run_spent:.4f}", flush=True)
    return {"name": name, "n": len(ordered), "failures": len(fails), "run_spent_usd": run_spent}


def resolve(runs: list[str]) -> list[tuple[str, Path, Path, Path]]:
    out = []
    for r in runs:
        if r == "big":
            for m in BIG:
                out.append((m, *RUNS[m]))
            out.append(("mistral-large", *MISTRAL_LARGE))
        elif r == "mistral-large":
            out.append(("mistral-large", *MISTRAL_LARGE))
        elif r in RUNS:
            out.append((r, *RUNS[r]))
        else:
            raise SystemExit(f"unknown run {r}; known: {sorted(RUNS) + ['mistral-large', 'big']}")
    return out


def main():
    global JUDGE_MODEL
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["v4", "v5", "v6"])
    parser.add_argument("--raw"); parser.add_argument("--terra"); parser.add_argument("--name"); parser.add_argument("--out-dir")
    parser.add_argument("--cap", type=float, default=10.0, help="USD cap for this invocation")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    args = parser.parse_args()
    JUDGE_MODEL = args.judge_model

    if args.raw:
        if not (args.name and args.out_dir):
            raise SystemExit("--raw needs --name and --out-dir")
        specs = [(args.name, Path(args.raw), Path(args.terra) if args.terra else Path("/nonexistent"), Path(args.out_dir))]
    else:
        specs = resolve(args.runs)

    budget = E.Budget(args.cap)

    async def go():
        summary = []
        for name, raw, terra, out_dir in specs:
            summary.append(await judge_run(name, raw, terra, out_dir, budget, args.concurrency))
        return summary

    summary = asyncio.run(go())
    print(json.dumps({"judge": JUDGE_MODEL, "invocation_spent_usd": round(budget.spent, 4), "runs": summary}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
