#!/usr/bin/env python3
"""Submit / poll / merge Mistral Batch jobs for When2Call 600 with the fixed system prompt.

Models: zai-glm-5-3, zai-glm-5-3-flash (thinking: text parts only, max_tokens 4096),
deepseek-v4-1-flash-1017, mistral-small-latest.

TEST-ONLY. Never prints secrets. Isolated state under /workspace/w2c-sysprompt/batch4.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import pathlib
from typing import Any

sys.path.insert(0, "/workspace/halo-private/projects/local-assistant")
sys.path.insert(0, "/workspace/halo-private/projects/local-assistant/bfcl_mt")
sys.path.insert(0, "/workspace/w2c-sysprompt")
import mt_core as C

C.bootstrap()
import eval_bfcl_mistral as E
import prices_extra
prices_extra.patch(E)
import httpx

ROOT = pathlib.Path("/workspace/w2c-sysprompt/batch4")
STATE_PATH = ROOT / "STATE.json"
ITEMS = "/workspace/halo-private/projects/local-assistant/results/when2call/generation/items_sample600.jsonl"
PROMPT_PATH = "/workspace/w2c-sysprompt/SYSTEM_PROMPT.txt"
OUT_DIR = pathlib.Path(
    "/workspace/halo-private/projects/local-assistant/results/when2call/generation_sysprompt/raw"
)
BASE = "https://api.mistral.ai"
DISCOUNT = 0.50

# tag -> (api model id, max_tokens)
MODELS = {
    "glm-5-3": ("zai-glm-5-3", 4096),
    "glm-5-3-flash": ("zai-glm-5-3-flash", 4096),
    "deepseek-flash": ("deepseek-v4-1-flash-1017", 512),
    "mistral-small": ("mistral-small-latest", 512),
}
THINKING = {"glm-5-3", "glm-5-3-flash"}


def key() -> str:
    k = os.environ.get("MISTRAL_API_KEY") or ""
    if not k:
        raise SystemExit("MISTRAL_API_KEY is not set")
    return k


def headers() -> dict:
    return {"Authorization": f"Bearer {key()}"}


def json_headers() -> dict:
    return {**headers(), "Content-Type": "application/json"}


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            return {}
    return {}


def save_state(st: dict) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATE_PATH)


def is_ok_finish(fin) -> bool:
    return not str(fin or "").startswith("error")


def prompt() -> str:
    return open(PROMPT_PATH, encoding="utf-8").read().strip()


def out_path(tag: str) -> pathlib.Path:
    return OUT_DIR / f"{tag}.jsonl"


def job_name(tag: str) -> str:
    return f"w2c600_sysprompt_{tag}"


def w2c_body(model: str, item: dict, max_tokens: int) -> dict:
    tools = E.sanitize_tools_schema(item["tools"]) if item.get("tools") else None
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt()},
            {"role": "user", "content": item["question"]},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    effort = E.REASONING_EFFORT.get(model)
    if effort is not None:
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
        body["parallel_tool_calls"] = True
    return body


def build_one(tag: str) -> pathlib.Path:
    model, max_tokens = MODELS[tag]
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]
    rows = []
    for it in items:
        rows.append({"custom_id": f"w2c|{tag}|{it['uuid']}", "body": w2c_body(model, it, max_tokens)})
    path = ROOT / "inputs" / f"{job_name(tag)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"build {tag} {path} n={len(rows)} max_tokens={max_tokens}", flush=True)
    return path


def upload_file(path: pathlib.Path) -> str:
    with path.open("rb") as f:
        r = httpx.post(
            f"{BASE}/v1/files",
            headers=headers(),
            files={"file": (path.name, f, "application/jsonl")},
            data={"purpose": "batch"},
            timeout=180.0,
        )
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": (r.text or "")[:400]}
    if r.status_code >= 300:
        raise RuntimeError(f"upload {path.name} HTTP {r.status_code}: {json.dumps(data)[:500]}")
    return data["id"]


def create_job(file_id: str, model: str, name: str) -> dict:
    r = httpx.post(
        f"{BASE}/v1/batch/jobs",
        headers=json_headers(),
        json={
            "input_files": [file_id],
            "model": model,
            "endpoint": "/v1/chat/completions",
            "metadata": {"name": name, "purpose": "w2c-sysprompt-600", "test_only": "1"},
        },
        timeout=60.0,
    )
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": (r.text or "")[:400]}
    if r.status_code >= 300:
        raise RuntimeError(f"create {name} HTTP {r.status_code}: {json.dumps(data)[:600]}")
    return data


def get_job(job_id: str) -> dict:
    r = httpx.get(f"{BASE}/v1/batch/jobs/{job_id}", headers=headers(), timeout=60.0)
    r.raise_for_status()
    return r.json()


def download_file(file_id: str) -> str:
    r = httpx.get(
        f"{BASE}/v1/files/{file_id}/content",
        headers=headers(),
        timeout=180.0,
        follow_redirects=True,
    )
    if r.status_code >= 300:
        raise RuntimeError(f"download {file_id} HTTP {r.status_code}: {(r.text or '')[:300]}")
    return r.text


def parse_message(row: dict) -> dict:
    """Keep text parts only; drop thinking/reasoning parts and <think> markup."""
    resp = row.get("response") or {}
    body = resp.get("body") or {}
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    txt = E.message_text(msg.get("content"))
    txt = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S).strip()
    http = resp.get("status_code")
    err = row.get("error")
    if http and http >= 300:
        fin = f"error:http{http}"
    elif err:
        fin = "error:" + str(err)[:150]
    else:
        fin = ch.get("finish_reason") or "stop"
    return {
        "content": txt,
        "tool_calls": msg.get("tool_calls") or [],
        "finish": fin,
        "usage": body.get("usage") or {},
        "model": body.get("model"),
    }


def usage_cost(model: str, usage: dict) -> float:
    if not usage:
        return 0.0
    prices = E.PRICES.get(model)
    if not prices:
        prices = E.price_of(model)
    inp, out, cached = prices[0], prices[1], prices[2] if len(prices) > 2 else prices[0]
    pt = usage.get("prompt_tokens") or 0
    ct = usage.get("completion_tokens") or 0
    cached_t = 0
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict):
        cached_t = details.get("cached_tokens") or 0
    bill_in = max(pt - cached_t, 0)
    usd = (bill_in * inp + cached_t * cached + ct * out) / 1e6
    return usd * DISCOUNT


def submit(tags: list[str] | None = None) -> dict:
    st = load_state()
    jobs = st.setdefault("jobs", {})
    want = tags or list(MODELS)
    for tag in want:
        rec = jobs.get(tag) or {}
        if rec.get("job_id") and rec.get("status") not in {"FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}:
            print(f"submit already {tag} job={rec.get('job_id')} status={rec.get('status')}", flush=True)
            continue
        model, _ = MODELS[tag]
        path = build_one(tag)
        print(f"upload {tag} {path.name}", flush=True)
        file_id = upload_file(path)
        print(f"create {tag} file={file_id}", flush=True)
        job = create_job(file_id, model, job_name(tag))
        rec = {
            "job_id": job["id"],
            "file_id": file_id,
            "status": job.get("status"),
            "submitted_unix": int(time.time()),
            "n": 600,
            "model": model,
            "max_tokens": MODELS[tag][1],
        }
        jobs[tag] = rec
        save_state(st)
        print(f"submit {job_name(tag)} job={job['id']} status={job.get('status')}", flush=True)
    return jobs


def merge_one(tag: str, job: dict, rec: dict) -> dict:
    model, _ = MODELS[tag]
    dest = out_path(tag)
    fid = job.get("output_file") or rec.get("output_file")
    if not fid:
        raise RuntimeError(f"no output file on {tag} status={job.get('status')}")
    text = download_file(fid)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{job_name(tag)}.jsonl").write_text(text)
    rows = []
    for line in text.splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]
    batch = {}
    cost = 0.0
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    for row in rows:
        cid = row.get("custom_id") or ""
        parts = cid.split("|")
        if len(parts) != 3 or parts[0] != "w2c":
            continue
        uid = parts[2]
        p = parse_message(row)
        batch[uid] = {
            "uuid": uid,
            "content": p["content"],
            "tool_calls": p["tool_calls"],
            "finish": p["finish"],
        }
        u = p.get("usage") or {}
        cost += usage_cost(p.get("model") or model, u)
        tokens["prompt_tokens"] += u.get("prompt_tokens") or 0
        tokens["completion_tokens"] += u.get("completion_tokens") or 0
        det = u.get("prompt_tokens_details") or {}
        if isinstance(det, dict):
            tokens["cached_tokens"] += det.get("cached_tokens") or 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".jsonl.tmp")
    n_ok = n_err = 0
    with tmp.open("w", encoding="utf-8") as f:
        for it in items:
            r = batch.get(it["uuid"]) or {
                "uuid": it["uuid"],
                "content": "",
                "tool_calls": [],
                "finish": "error:missing",
            }
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if is_ok_finish(r.get("finish")):
                n_ok += 1
            else:
                n_err += 1
    os.replace(tmp, dest)
    payload = {
        "model": model,
        "tag": tag,
        "spent_usd": cost,
        "prompt_tokens": tokens["prompt_tokens"],
        "completion_tokens": tokens["completion_tokens"],
        "cached_tokens": tokens["cached_tokens"],
        "batch_usd": cost,
        "batch_discount": DISCOUNT,
        "batch_included": True,
        "via": "mistral-batch-50pct",
        "system_prompt": True,
        "test_only": True,
        "max_tokens": MODELS[tag][1],
        "thinking_text_parts_only": tag in THINKING,
        "n_ok": n_ok,
        "n_err": n_err,
        "updated_unix": int(time.time()),
    }
    json.dump(payload, open(str(dest) + ".cost.json", "w"), indent=1)
    rec["merged"] = True
    rec["n_ok"] = n_ok
    rec["n_err"] = n_err
    rec["spent_usd"] = cost
    rec["output_file"] = fid
    rec["downloaded"] = True
    print(f"merge {tag} ok={n_ok} err={n_err} batch_usd=${cost:.4f}", flush=True)
    return rec


def poll() -> int:
    """Return 0 if all success/merged, 2 if any still running, 1 if any failed and none running."""
    st = load_state()
    jobs = st.setdefault("jobs", {})
    if not jobs:
        print("poll: no jobs", flush=True)
        return 1
    pending = 0
    failed = 0
    for tag, rec in jobs.items():
        if rec.get("merged") and out_path(tag).exists():
            print(f"poll already merged {tag} job={rec.get('job_id')}", flush=True)
            continue
        if not rec.get("job_id"):
            print(f"poll {tag}: no job_id", flush=True)
            failed += 1
            continue
        job = get_job(rec["job_id"])
        rec["status"] = job.get("status")
        rec["succeeded"] = job.get("succeeded_requests")
        rec["failed"] = job.get("failed_requests")
        rec["completed"] = job.get("completed_requests")
        rec["total"] = job.get("total_requests")
        rec["output_file"] = job.get("output_file")
        rec["error_file"] = job.get("error_file")
        print(
            f"poll {tag} {rec.get('status')} {rec.get('completed')}/{rec.get('total')} "
            f"ok={rec.get('succeeded')} fail={rec.get('failed')}",
            flush=True,
        )
        status = rec.get("status")
        if status == "SUCCESS" and rec.get("output_file"):
            merge_one(tag, job, rec)
        elif status in {"FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}:
            if rec.get("error_file") and not rec.get("error_downloaded"):
                try:
                    (ROOT / "outputs" / f"{job_name(tag)}.errors.jsonl").write_text(
                        download_file(rec["error_file"])
                    )
                    rec["error_downloaded"] = True
                except Exception as e:
                    rec["error_download"] = str(e)[:200]
            print(f"poll FAILED {tag}", flush=True)
            failed += 1
        else:
            pending += 1
        jobs[tag] = rec
    save_state(st)
    if pending:
        return 2
    if failed:
        return 1
    return 0


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    tags = sys.argv[2:] or None
    if cmd == "build":
        for tag in tags or MODELS:
            build_one(tag)
    elif cmd == "submit":
        submit(tags)
    elif cmd == "poll":
        sys.exit(poll())
    elif cmd == "merge":
        st = load_state()
        for tag, rec in (st.get("jobs") or {}).items():
            if rec.get("job_id") and not rec.get("merged"):
                merge_one(tag, get_job(rec["job_id"]), rec)
        save_state(st)
    elif cmd == "status":
        print(json.dumps(load_state(), indent=1))
    else:
        raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
