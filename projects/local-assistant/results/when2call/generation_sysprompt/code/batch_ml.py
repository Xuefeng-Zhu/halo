#!/usr/bin/env python3
"""Submit / poll / merge a Mistral Batch job for When2Call 600 with a system prompt.

TEST-ONLY. Never prints secrets. Isolated state under /workspace/w2c-sysprompt/batch.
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
import mt_core as C

C.bootstrap()
import eval_bfcl_mistral as E
import httpx

ROOT = pathlib.Path("/workspace/w2c-sysprompt/batch")
STATE_PATH = ROOT / "STATE.json"
ITEMS = "/workspace/halo-private/projects/local-assistant/results/when2call/generation/items_sample600.jsonl"
PROMPT_PATH = "/workspace/w2c-sysprompt/SYSTEM_PROMPT.txt"
OUT = pathlib.Path(
    "/workspace/halo-private/projects/local-assistant/results/when2call/generation_sysprompt/raw/mistral-large.jsonl"
)
MODEL = "mistral-large-latest"
JOB_NAME = "w2c600_sysprompt_mistral-large"
BASE = "https://api.mistral.ai"
DISCOUNT = 0.50
MAX_TOKENS = 512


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


def w2c_body(item: dict) -> dict:
    tools = E.sanitize_tools_schema(item["tools"]) if item.get("tools") else None
    body: dict[str, Any] = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": prompt()},
            {"role": "user", "content": item["question"]},
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
    }
    effort = E.REASONING_EFFORT.get(MODEL)
    if effort is not None:
        body["reasoning_effort"] = effort
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
        body["parallel_tool_calls"] = True
    return body


def build() -> pathlib.Path:
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]
    rows = []
    for it in items:
        rows.append({"custom_id": f"w2c|mistral-large|{it['uuid']}", "body": w2c_body(it)})
    path = ROOT / "inputs" / f"{JOB_NAME}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"build {path} n={len(rows)}", flush=True)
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


def create_job(file_id: str) -> dict:
    r = httpx.post(
        f"{BASE}/v1/batch/jobs",
        headers=json_headers(),
        json={
            "input_files": [file_id],
            "model": MODEL,
            "endpoint": "/v1/chat/completions",
            "metadata": {"name": JOB_NAME, "purpose": "w2c-sysprompt-600", "test_only": "1"},
        },
        timeout=60.0,
    )
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": (r.text or "")[:400]}
    if r.status_code >= 300:
        raise RuntimeError(f"create {JOB_NAME} HTTP {r.status_code}: {json.dumps(data)[:600]}")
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
    prices = E.PRICES.get(model) or E.PRICES.get("mistral-large-latest")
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


def submit() -> dict:
    st = load_state()
    rec = st.get("job") or {}
    if rec.get("job_id") and rec.get("status") not in {"FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}:
        print(f"submit already job={rec.get('job_id')} status={rec.get('status')}", flush=True)
        return rec
    path = build()
    print(f"upload {path.name}", flush=True)
    file_id = upload_file(path)
    print(f"create job file={file_id}", flush=True)
    job = create_job(file_id)
    rec = {
        "job_id": job["id"],
        "file_id": file_id,
        "status": job.get("status"),
        "submitted_unix": int(time.time()),
        "n": 600,
        "model": MODEL,
    }
    st["job"] = rec
    save_state(st)
    print(f"submit {JOB_NAME} job={job['id']} status={job.get('status')}", flush=True)
    return rec


def poll() -> int:
    """Return 0 if SUCCESS (merged), 2 if still running, 1 if failed."""
    st = load_state()
    rec = st.get("job") or {}
    if rec.get("merged") and OUT.exists():
        print(f"poll already merged job={rec.get('job_id')}", flush=True)
        return 0
    if not rec.get("job_id"):
        print("poll: no job", flush=True)
        return 1
    job = get_job(rec["job_id"])
    rec["status"] = job.get("status")
    rec["succeeded"] = job.get("succeeded_requests")
    rec["failed"] = job.get("failed_requests")
    rec["completed"] = job.get("completed_requests")
    rec["total"] = job.get("total_requests")
    rec["output_file"] = job.get("output_file")
    rec["error_file"] = job.get("error_file")
    st["job"] = rec
    save_state(st)
    print(
        f"poll {rec['job_id']} {rec.get('status')} {rec.get('completed')}/{rec.get('total')} "
        f"ok={rec.get('succeeded')} fail={rec.get('failed')}",
        flush=True,
    )
    status = rec.get("status")
    if status == "SUCCESS" and rec.get("output_file"):
        merge(job)
        return 0
    if status in {"FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}:
        if rec.get("error_file") and not rec.get("error_downloaded"):
            try:
                (ROOT / "outputs" / f"{JOB_NAME}.errors.jsonl").write_text(download_file(rec["error_file"]))
                rec["error_downloaded"] = True
                st["job"] = rec
                save_state(st)
            except Exception as e:
                rec["error_download"] = str(e)[:200]
                st["job"] = rec
                save_state(st)
        print("poll FAILED", flush=True)
        return 1
    return 2


def merge(job: dict | None = None) -> dict:
    st = load_state()
    rec = st.get("job") or {}
    if rec.get("merged") and OUT.exists():
        n = sum(1 for _ in open(OUT, encoding="utf-8"))
        print(f"merge already n={n}", flush=True)
        return rec
    if job is None:
        job = get_job(rec["job_id"])
    out_ids = []
    fid = job.get("output_file") or rec.get("output_file")
    if fid:
        out_ids.append(fid)
    for extra in job.get("output_files") or []:
        if isinstance(extra, dict):
            extra = extra.get("id") or extra.get("file_id")
        if extra and extra not in out_ids:
            out_ids.append(extra)
    if not out_ids:
        raise RuntimeError(f"no output file on job status={job.get('status')} keys={sorted(job)[:30]}")
    rows = []
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fid in out_ids:
        text = download_file(fid)
        (out_dir / f"{fid}.jsonl").write_text(text)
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
    n_err_rows = 0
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
        cost += usage_cost(p.get("model") or MODEL, u)
        tokens["prompt_tokens"] += u.get("prompt_tokens") or 0
        tokens["completion_tokens"] += u.get("completion_tokens") or 0
        det = u.get("prompt_tokens_details") or {}
        if isinstance(det, dict):
            tokens["cached_tokens"] += det.get("cached_tokens") or 0
        if not is_ok_finish(p["finish"]):
            n_err_rows += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".jsonl.tmp")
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
    os.replace(tmp, OUT)
    payload = {
        "model": MODEL,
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
        "n_ok": n_ok,
        "n_err": n_err,
        "updated_unix": int(time.time()),
    }
    json.dump(payload, open(str(OUT) + ".cost.json", "w"), indent=1)
    rec["merged"] = True
    rec["n_ok"] = n_ok
    rec["n_err"] = n_err
    rec["spent_usd"] = cost
    rec["output_files"] = out_ids
    st["job"] = rec
    save_state(st)
    print(f"merge mistral-large ok={n_ok} err={n_err} batch_usd=${cost:.4f}", flush=True)
    if n_ok < 600:
        return rec
    return rec


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "build":
        build()
    elif cmd == "submit":
        submit()
    elif cmd == "poll":
        rc = poll()
        sys.exit(rc)
    elif cmd == "merge":
        merge()
    elif cmd == "status":
        st = load_state()
        print(json.dumps(st, indent=1))
    else:
        raise SystemExit(f"unknown cmd {cmd}")


if __name__ == "__main__":
    main()
