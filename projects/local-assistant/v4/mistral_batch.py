"""Mistral Batch client for open models only. Never prints the API key."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

from costs import add_cost, load_state, remaining, save_state, usage_cost
from extract import message_text, strip_think
from paths import ALLOWED_MODELS, BASE, POLL_SEC, work


def _key() -> str:
    k = os.environ.get("MISTRAL_API_KEY") or ""
    if not k:
        raise SystemExit("MISTRAL_API_KEY is not set")
    return k


def _headers() -> dict:
    return {"Authorization": f"Bearer {_key()}"}


def _json_headers() -> dict:
    return {**_headers(), "Content-Type": "application/json"}


def _check_model(model: str) -> None:
    if model not in ALLOWED_MODELS:
        raise SystemExit(f"refusing to submit disallowed model {model!r}")


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def upload_file(path: Path) -> str:
    with path.open("rb") as f:
        r = requests.post(
            f"{BASE}/v1/files",
            headers=_headers(),
            files={"file": (path.name, f, "application/jsonl")},
            data={"purpose": "batch"},
            timeout=300,
        )
    data = r.json() if "application/json" in (r.headers.get("content-type") or "") else {"raw": (r.text or "")[:400]}
    if r.status_code >= 300:
        raise RuntimeError(f"upload {path.name} HTTP {r.status_code}: {json.dumps(data)[:500]}")
    return data["id"]


def create_job(file_id: str, model: str, name: str, *, purpose: str = "v4-sft-open-models") -> dict:
    _check_model(model)
    r = requests.post(
        f"{BASE}/v1/batch/jobs",
        headers=_json_headers(),
        json={
            "input_files": [file_id],
            "model": model,
            "endpoint": "/v1/chat/completions",
            "metadata": {"name": name, "purpose": purpose},
        },
        timeout=60,
    )
    data = r.json() if "application/json" in (r.headers.get("content-type") or "") else {"raw": (r.text or "")[:400]}
    if r.status_code >= 300:
        raise RuntimeError(f"create {name} HTTP {r.status_code}: {json.dumps(data)[:600]}")
    return data


def get_job(job_id: str) -> dict:
    r = requests.get(f"{BASE}/v1/batch/jobs/{job_id}", headers=_headers(), timeout=60)
    r.raise_for_status()
    return r.json()


def download_file(file_id: str) -> str:
    r = requests.get(
        f"{BASE}/v1/files/{file_id}/content",
        headers=_headers(),
        timeout=300,
        allow_redirects=True,
    )
    if r.status_code >= 300:
        raise RuntimeError(f"download {file_id} HTTP {r.status_code}: {(r.text or '')[:300]}")
    return r.text


def parse_row(row: dict) -> dict:
    resp = row.get("response") or {}
    body = resp.get("body") or {}
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    txt = strip_think(message_text(msg.get("content")))
    http = resp.get("status_code")
    err = row.get("error")
    if http and http >= 300:
        fin = f"error:http{http}"
    elif err:
        fin = "error:" + str(err)[:150]
    else:
        fin = ch.get("finish_reason") or "stop"
    return {
        "custom_id": row.get("custom_id"),
        "content": txt,
        "finish": fin,
        "usage": body.get("usage") or {},
        "model": body.get("model"),
    }


def submit_job(name: str, model: str, rows: list[dict]) -> dict:
    """Build, upload, and create a batch job. Idempotent if already submitted."""
    _check_model(model)
    st = load_state()
    jobs = st.setdefault("jobs", {})
    rec = jobs.get(name) or {}
    if rec.get("job_id") and rec.get("status") not in {"FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}:
        print(f"submit already {name} job={rec.get('job_id')} status={rec.get('status')}", flush=True)
        return rec
    path = work("batch_in", f"{name}.jsonl")
    write_jsonl(path, rows)
    print(f"upload {path.name} n={len(rows)} model={model}", flush=True)
    file_id = upload_file(path)
    job = create_job(file_id, model, name)
    rec = {
        "job_id": job["id"],
        "file_id": file_id,
        "status": job.get("status"),
        "submitted_unix": int(time.time()),
        "n": len(rows),
        "model": model,
        "name": name,
    }
    jobs[name] = rec
    st["jobs"] = jobs
    save_state(st)
    print(f"submit {name} job={job['id']} status={job.get('status')}", flush=True)
    return rec


def _output_ids(job: dict, rec: dict) -> list[str]:
    out_ids = []
    fid = job.get("output_file") or rec.get("output_file")
    if fid:
        out_ids.append(fid)
    for extra in job.get("output_files") or []:
        if isinstance(extra, dict):
            extra = extra.get("id") or extra.get("file_id")
        if extra and extra not in out_ids:
            out_ids.append(extra)
    return out_ids


def merge_job(name: str, job: dict | None = None) -> dict:
    st = load_state()
    rec = (st.get("jobs") or {}).get(name) or {}
    out_path = work("batch_out", f"{name}.jsonl")
    if rec.get("merged") and out_path.exists():
        print(f"merge already {name} n={sum(1 for _ in open(out_path))}", flush=True)
        return rec
    if job is None:
        job = get_job(rec["job_id"])
    out_ids = _output_ids(job, rec)
    if not out_ids:
        raise RuntimeError(f"merge {name}: no output file")
    raw_txt = []
    for fid in out_ids:
        raw_txt.append(download_file(fid))
        (work("batch_out") / f"{name}.{fid}.raw.jsonl").write_text(raw_txt[-1])
    parsed = []
    cost = 0.0
    pt = ct = 0
    n_ok = n_err = 0
    model = rec.get("model")
    for block in raw_txt:
        for line in block.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            p = parse_row(row)
            p["raw_custom_id"] = row.get("custom_id")
            parsed.append(p)
            cost += usage_cost(p.get("model") or model, p.get("usage") or {})
            u = p.get("usage") or {}
            pt += u.get("prompt_tokens") or 0
            ct += u.get("completion_tokens") or 0
            if str(p.get("finish") or "").startswith("error"):
                n_err += 1
            else:
                n_ok += 1
    write_jsonl(out_path, parsed)
    add_cost(name, model, cost, {"prompt_tokens": pt, "completion_tokens": ct, "n_ok": n_ok, "n_err": n_err, "batch": True})
    # Reload: add_cost already saved spend; a stale `st` would wipe it.
    st = load_state()
    rec = (st.get("jobs") or {}).get(name) or rec
    rec["merged"] = True
    rec["n_ok"] = n_ok
    rec["n_err"] = n_err
    rec["spent_usd"] = round(cost, 6)
    rec["output_files"] = out_ids
    rec["status"] = job.get("status") or rec.get("status")
    st.setdefault("jobs", {})[name] = rec
    save_state(st)
    print(f"merge {name} ok={n_ok} err={n_err} batch_usd=${cost:.4f}", flush=True)
    return rec


def poll_job(name: str) -> str:
    """Return SUCCESS, FAILED, or the current running status."""
    st = load_state()
    rec = (st.get("jobs") or {}).get(name) or {}
    if rec.get("merged"):
        return "SUCCESS"
    if not rec.get("job_id"):
        return "FAILED"
    job = get_job(rec["job_id"])
    rec["status"] = job.get("status")
    rec["succeeded"] = job.get("succeeded_requests")
    rec["failed"] = job.get("failed_requests")
    rec["completed"] = job.get("completed_requests")
    rec["total"] = job.get("total_requests")
    rec["output_file"] = job.get("output_file")
    rec["error_file"] = job.get("error_file")
    st.setdefault("jobs", {})[name] = rec
    save_state(st)
    print(
        f"poll {name} {rec['job_id']} {rec.get('status')} {rec.get('completed')}/{rec.get('total')} "
        f"ok={rec.get('succeeded')} fail={rec.get('failed')}",
        flush=True,
    )
    status = rec.get("status")
    if status == "SUCCESS" and (rec.get("output_file") or job.get("output_files")):
        merge_job(name, job)
        return "SUCCESS"
    if status in {"FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}:
        if rec.get("error_file") and not rec.get("error_downloaded"):
            try:
                work("batch_out", f"{name}.errors.jsonl").write_text(download_file(rec["error_file"]))
                rec["error_downloaded"] = True
            except Exception as e:  # noqa: BLE001
                rec["error_download"] = type(e).__name__
            st.setdefault("jobs", {})[name] = rec
            save_state(st)
        return "FAILED"
    return status or "RUNNING"


def wait_jobs(names: list[str], poll_sec: int = POLL_SEC) -> dict[str, str]:
    """Sleep between polls until every named job is SUCCESS or FAILED."""
    pending = list(names)
    final = {}
    while pending:
        still = []
        for name in pending:
            st = poll_job(name)
            if st in {"SUCCESS", "FAILED"}:
                final[name] = st
            else:
                still.append(name)
        pending = still
        if pending:
            print(f"wait {len(pending)} job(s) sleeping {poll_sec}s cap_left=${remaining():.2f}", flush=True)
            time.sleep(poll_sec)
    return final
