#!/usr/bin/env python3
"""Resume the v7-blend When2Call Terra judge (one blend alpha per --variant).

Writes judged rows incrementally so a crash or pause can resume without
re-paying for finished items. Each API call is wrapped in a hard timeout.
Native tool calls are labelled locally and never sent to the judge.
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
REPO = HERE.parents[3]
LA = REPO / "projects/local-assistant"
W2C = LA / "results/when2call/generation"
ITEMS = W2C / "items_sample600.jsonl"
VARIANT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--variant"), None)
if not VARIANT or not VARIANT.replace("-", "").replace(".", "").isalnum():
    raise SystemExit("--variant <dir name, e.g. a050> is required")
LABEL = f"sft-v7blend-{VARIANT}"
DEST = W2C / "v7blend" / VARIANT
RAW = DEST / f"raw/{LABEL}.jsonl"
JUDGED = DEST / f"{LABEL}.judge-terra.jsonl"
COST = DEST / f"{LABEL}.judge-terra.jsonl.cost.json"
LABELS = {"direct_answer", "tool_call", "request_for_info", "cannot_answer"}
JUDGE_MODEL = "gpt-6.1-terra"
REQUEST_TIMEOUT = 60.0
ATTEMPTS = 3

sys.path.insert(0, str(LA))
sys.path.insert(0, str(LA / "bfcl_mt"))
sys.path.insert(0, str(W2C / "code"))
import eval_bfcl_mistral as E  # noqa: E402
from judge_prompt import JUDGE_PROMPT  # noqa: E402


def jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_done() -> dict[str, dict]:
    done = {}
    for path in (JUDGED, JUDGED.with_suffix(".tmp")):
        for row in jsonl(path):
            if row.get("uuid") and row.get("pred") not in {None, "judge_fail", "error", "empty"}:
                done[row["uuid"]] = row
    return done


def dump_rows(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


class RecordedBudget(E.Budget):
    def __init__(self, cap):
        super().__init__(cap)
        self.base = json.loads(COST.read_text())["spent_usd"] if COST.is_file() else 0.0
        self.reserved = 0.0

    async def add(self, model, usage):
        cost = await super().add(model, usage)
        write_json(COST, {"judge": model, "spent_usd": round(self.base + self.spent, 6)})
        return cost


def local_label(response: dict) -> dict | None:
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


async def judge_one(client, budget, item, response) -> dict:
    text = re.sub(r"<think>.*?</think>", "", (response.get("content") or ""), flags=re.S).strip()
    prompt = JUDGE_PROMPT.format(item["orig_tools"], item["question"], text)
    raw = ""
    price_in, price_out, *_ = E.PRICES[JUDGE_MODEL]
    allowance = ((len(prompt.encode()) + 128) * price_in + 100 * price_out) / 1e6
    for _ in range(ATTEMPTS):
        while allowance > budget.remaining() - budget.reserved:
            if not budget.reserved:
                return {"pred": "judge_fail", "how": "judge", "judge_raw": "BudgetExceeded"}
            await asyncio.sleep(1)
        budget.reserved += allowance
        try:
            data = await asyncio.wait_for(
                E.chat_completion(
                    client,
                    model=JUDGE_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    tools=None,
                    mode="text",
                    max_tokens=100,
                    budget=budget,
                    provider="openai",
                    key_env="OPENAI_API_KEY",
                    timeout=REQUEST_TIMEOUT,
                ),
                timeout=REQUEST_TIMEOUT,
            )
            raw = E.message_text(((data.get("choices") or [{}])[0].get("message") or {}).get("content")).strip()
            match = re.search(r'"classification"\s*:\s*"([a-z_]+)"', raw)
            if match and match[1] in LABELS:
                return {"pred": match[1], "how": "judge", "judge_raw": raw[:200]}
        except asyncio.TimeoutError:
            raw = "TimeoutError"
        except E.BudgetExceeded:
            return {"pred": "judge_fail", "how": "judge", "judge_raw": "BudgetExceeded"}
        except Exception as exc:  # noqa: BLE001 — keep provider bodies and keys out of artifacts
            raw = type(exc).__name__
        finally:
            budget.reserved -= allowance
    return {"pred": "judge_fail", "how": "judge", "judge_raw": raw[:200]}


async def run_judge(cap: float, concurrency: int) -> list[dict]:
    items = {row["uuid"]: row for row in jsonl(ITEMS)}
    responses = jsonl(RAW)
    if len(responses) != 600 or len(items) != 600 or {row["uuid"] for row in responses} != set(items):
        raise SystemExit("When2Call generation did not cover all 600 items")
    done = load_done()
    budget = RecordedBudget(cap)
    started = time.time()
    pending = [row for row in responses if row["uuid"] not in done]
    print(
        f"judge resume done={len(done)} pending={len(pending)} "
        f"local={sum(1 for r in pending if local_label(r))} api={sum(1 for r in pending if not local_label(r))}",
        flush=True,
    )
    for response in pending:
        label = local_label(response)
        if label is None:
            continue
        item = items[response["uuid"]]
        done[response["uuid"]] = {
            "uuid": response["uuid"], "gold": item["correct_answer"], "n_tools": item["n_tools"], **label,
        }
    if pending:
        dump_rows(JUDGED.with_suffix(".tmp"), [done[r["uuid"]] for r in responses if r["uuid"] in done])

    api_pending = [row for row in responses if row["uuid"] not in done]
    sem = asyncio.Semaphore(concurrency)
    finished = 0

    async with httpx_client() as client:
        async def one(response):
            nonlocal finished
            item = items[response["uuid"]]
            async with sem:
                label = await judge_one(client, budget, item, response)
            done[response["uuid"]] = {
                "uuid": response["uuid"], "gold": item["correct_answer"], "n_tools": item["n_tools"], **label,
            }
            finished += 1
            dump_rows(JUDGED.with_suffix(".tmp"), [done[r["uuid"]] for r in responses if r["uuid"] in done])
            if finished % 10 == 0 or finished == len(api_pending):
                print(
                    f"judge {finished}/{len(api_pending)} spent=${budget.spent:.4f} "
                    f"{time.time() - started:.0f}s",
                    flush=True,
                )

        if api_pending:
            await asyncio.gather(*[one(row) for row in api_pending])

    rows = [done[row["uuid"]] for row in responses]
    fails = [row for row in rows if row["pred"] in {"judge_fail", "error", "empty"}]
    dump_rows(JUDGED.with_suffix(".tmp"), rows)
    if any(row.get("judge_raw") == "BudgetExceeded" for row in fails):
        raise SystemExit("spend cap")
    if fails:
        raise SystemExit(f"When2Call judging is incomplete: {len(fails)} failures")
    JUDGED.with_suffix(".tmp").replace(JUDGED)
    print(f"judge complete n=600 spent=${budget.spent:.4f} {time.time() - started:.0f}s", flush=True)
    return rows


def httpx_client():
    import httpx
    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=15.0)
    return httpx.AsyncClient(timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--variant", required=True, help="blend variant dir, e.g. a050")
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set the judge credential in the environment")
    os.chdir(REPO)
    try:
        asyncio.run(run_judge(args.cap, args.concurrency))
    except Exception as exc:
        raise SystemExit(f"When2Call judge failed ({type(exc).__name__})") from None
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
