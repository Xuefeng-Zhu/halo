#!/usr/bin/env python3
"""Resume the v5 When2Call Terra judge, then write metrics and quality gates.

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
REPO = HERE.parents[4]
LA = REPO / "projects/local-assistant"
W2C = LA / "results/when2call/generation"
ACE = LA / "results/acebench"
ITEMS = W2C / "items_sample600.jsonl"
RAW = W2C / "v5/raw/sft-v5.jsonl"
JUDGED = W2C / "v5/sft-v5.judge-terra.jsonl"
COST = W2C / "v5/sft-v5.judge-terra.jsonl.cost.json"
METRICS = W2C / "v5/metrics.json"
STATE = Path("/workspace/local-assistant-work/v5train/STATE.json")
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


COST_BASE = 0.0

def record_cost(run_spent: float) -> None:
    write_json(COST, {"judge": JUDGE_MODEL, "spent_usd": round(COST_BASE + run_spent, 6)})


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
    for _ in range(ATTEMPTS):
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
                timeout=REQUEST_TIMEOUT + 5,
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
    return {"pred": "judge_fail", "how": "judge", "judge_raw": raw[:200]}


async def run_judge(cap: float, concurrency: int) -> list[dict]:
    items = {row["uuid"]: row for row in jsonl(ITEMS)}
    responses = jsonl(RAW)
    if len(responses) != 600 or set(responses[i]["uuid"] for i in range(len(responses))) != set(items):
        raise SystemExit("When2Call generation did not cover all 600 items")
    done = load_done()
    global COST_BASE
    budget = E.Budget(cap)
    COST_BASE = json.loads(COST.read_text())["spent_usd"] if COST.is_file() else 0.0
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
            if finished % 10 == 0 or finished == len(api_pending):
                dump_rows(JUDGED.with_suffix(".tmp"), [done[r["uuid"]] for r in responses if r["uuid"] in done])
                record_cost(budget.spent)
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
    record_cost(budget.spent)
    if any(row.get("judge_raw") == "BudgetExceeded" for row in fails):
        raise SystemExit("spend cap")
    if fails:
        raise SystemExit(f"When2Call judging is incomplete: {len(fails)} failures")
    JUDGED.with_suffix(".tmp").replace(JUDGED)
    record_cost(budget.spent)
    print(f"judge complete n=600 spent=${budget.spent:.4f} {time.time() - started:.0f}s", flush=True)
    return rows


def httpx_client():
    import httpx
    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=15.0)
    return httpx.AsyncClient(timeout=timeout)


def write_comparison() -> dict:
    v5 = json.loads((ACE / "v5/scores.json").read_text())["sft-v5"]
    v4 = json.loads((ACE / "v4/scores.json").read_text())["sft-v4"]
    categories = {}
    drops = []
    for lang in ("zh", "en"):
        for name, entry in v5[lang].items():
            if name.startswith("_"):
                continue
            cur = entry["accuracy"] * 100
            prev = v4[lang][name]["accuracy"] * 100
            rec = {
                "v4": prev, "v5": cur, "delta": round(cur - prev, 1),
                "drop_gt_3": cur < prev - 3,
            }
            categories[f"{lang}/{name}"] = rec
            if rec["drop_gt_3"]:
                drops.append(f"{lang}/{name}")
    overall = (v5["zh"]["_overall_non_agent"] + v5["en"]["_overall_non_agent"]) * 50
    error_param = (v5["zh"]["special_error_param"]["accuracy"] + v5["en"]["special_error_param"]["accuracy"]) * 50
    v4_overall = (v4["zh"]["_overall_non_agent"] + v4["en"]["_overall_non_agent"]) * 50
    report = {
        "overall": {"v5": round(overall, 1), "v4": round(v4_overall, 1), "delta": round(overall - v4_overall, 1)},
        "error_param": {
            "v5_zh": v5["zh"]["special_error_param"]["accuracy"] * 100,
            "v5_en": v5["en"]["special_error_param"]["accuracy"] * 100,
            "v5_mean": round(error_param, 1),
            "v4_zh": v4["zh"]["special_error_param"]["accuracy"] * 100,
            "v4_en": v4["en"]["special_error_param"]["accuracy"] * 100,
        },
        "categories": categories,
        "drops_gt_3": drops,
    }
    write_json(ACE / "v5/comparison_vs_v4.json", report)
    return report


def update_state(phase: str, done_extra=(), status="running", error=None) -> dict:
    state = json.loads(STATE.read_text()) if STATE.is_file() else {}
    done = list(state.get("done") or [])
    for name in done_extra:
        if name not in done:
            done.append(name)
    state["done"] = done
    state["phase"] = phase
    state["status"] = status
    if error:
        state["error"] = error
    else:
        state.pop("error", None)
    billable = sum(max((job or {}).get("billable_seconds") or 0, (job or {}).get("elapsed_seconds") or 0)
                   for job in list(state.get("jobs", {}).values()) + list(state.get("previous_train_jobs") or []))
    api = float(state.get("data_api_usd") or 0.0)
    if COST.is_file():
        api += json.loads(COST.read_text())["spent_usd"]
    aws = billable * 1.41 / 3600
    state["spend"] = {"api_usd": api, "aws_usd": aws, "total_usd": api + aws, "cap_usd": 10}
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--judge-python", default=sys.executable)
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set the judge credential in the environment")
    os.chdir(REPO)
    write_comparison()
    update_state("w2c_score")
    asyncio.run(run_judge(args.cap, args.concurrency))
    import subprocess
    subprocess.run(
        [args.judge_python, str(W2C / "code/metrics.py"), str(METRICS), f"sft-v5={JUDGED}"],
        check=True,
    )
    sys.path.insert(0, str(HERE.parent))
    from gates import write_gate_report
    write_gate_report(ACE, W2C)
    update_state("done", done_extra=("w2c_score", "quality_gates"), status="done")
    print("STATE done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
