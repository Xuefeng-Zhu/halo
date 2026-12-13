#!/usr/bin/env python3
"""Resume v6 data generation, training and evaluation under one lock."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import logging
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "v4"))

import extract
import paths as v4_paths
import quality
import specs

WORK = v4_paths.WORK.with_name("v6")
REUSE = WORK.with_name("v5") / "decon.jsonl"
REPLAY = v4_paths.WORK / "sft_mix_v4.jsonl"
RUN = WORK.with_name("v6train")
CAP = 10.0
API_BATCH_CAP = 1.5
AWS_RATE = 1.41
# Smoke, 110 projected training steps plus export/setup, ACE and When2Call.
PROJECTED_AWS = AWS_RATE * (900 + 110 * 55 + 2400 + 1320 + 540) / 3600
API_RESERVE = 1.05  # Embeddings and Terra judge.
MODELS = {"deepseek": v4_paths.DEFAULT_DS, "glm": v4_paths.DEFAULT_GLM}
RAW = {"B5": 1350}
BATCH_WAIT_SECONDS = 24 * 3600


class PipelineError(RuntimeError):
    """An error whose message is safe to persist."""


_SECRET_PATTERN = re.compile(
    r"(?i)(?:bearer\s+[A-Za-z0-9._\-+=/]+|"
    r"sk-[A-Za-z0-9]{8,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"(?:api[_-]?key|secret[_-]?key|access[_-]?token|password|authorization"
    r"|x-api-key)\s*[:=]\s*\S+)"
)
_SECRET_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "AUTH", "CREDENTIAL")


def redact_error(exc: BaseException) -> str:
    """Keep the exception text, but strip credentials and secret-looking env values."""
    text = f"{type(exc).__name__}: {exc}"
    for key, value in os.environ.items():
        if (
            value
            and len(value) >= 8
            and any(marker in key.upper() for marker in _SECRET_ENV_MARKERS)
        ):
            text = text.replace(value, "[REDACTED]")
    return _SECRET_PATTERN.sub("[REDACTED]", text)


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_rows(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def build_requests(rows):
    assignments = ["glm"] * (len(rows) * 2 // 5)
    assignments += ["deepseek"] * (len(rows) - len(assignments))
    random.Random(20261207).shuffle(assignments)
    batches = {name: [] for name in MODELS}
    estimated = 0.0
    for row, name in zip(rows, assignments, strict=True):
        model = MODELS[name]
        if model not in {"deepseek-v4-1-flash-1017", "zai-glm-5-3-flash"}:
            raise PipelineError("disallowed batch model")
        prompt = specs.build_phrasing_prompt(row)
        maximum = 4096 if name == "glm" else 512
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.8,
            "max_tokens": maximum,
        }
        batches[name].append({"custom_id": row["id"], "body": body})
        input_price, output_price, _ = v4_paths.PRICES[model]
        # Approximate input tokens and reserve the full completion allowance.
        estimated += (len(prompt.encode()) / 3 * input_price + maximum * output_price) * 0.5e-6
    return batches, estimated


def lint_rows(rows, phrasing, work):
    kept = []
    reasons = Counter()
    by_bucket = Counter()
    for spec in rows:
        proposal = phrasing.get(spec["id"])
        if proposal is None:
            reasons["missing_response"] += 1
            continue
        if isinstance(proposal, str):
            reasons[proposal] += 1
            continue
        try:
            user_lines, model = proposal
            if not isinstance(user_lines, list) or not all(isinstance(line, str) for line in user_lines):
                raise ValueError("response_shape")
            row = specs.render_row(spec, user_lines, model)
        except ValueError as exc:
            reasons[str(exc)] += 1
            continue
        kept.append(row)
        by_bucket[spec["bucket"]] += 1
    stats = {"in": len(rows), "kept": len(kept), "rejected": len(rows) - len(kept),
             "reasons": dict(reasons), "kept_by_bucket": dict(by_bucket)}
    write_rows(work / "linted.jsonl", kept)
    save_json(work / "lint_stats.json", stats)
    return kept, stats


def dry_run(size):
    if size < 1:
        raise PipelineError("dry run requires a positive row count")
    work = Path(tempfile.mkdtemp(prefix="local-assistant-v6-"))
    counts = {"B5": (size + 2) // 3 * 3}
    save_json(work / "tools_v6.json", specs.build_library())
    rows = specs.build_specs(counts)[:size]
    write_rows(work / "specs.jsonl", rows)
    # Exercise the same output extraction shape used after batch completion.
    phrasing = {row["id"]: (extract.extract_json(json.dumps({"user_lines": row["user_lines"]}))["user_lines"],
                            "offline-template") for row in rows}
    linted, lint = lint_rows(rows, phrasing, work)
    if lint["rejected"]:
        raise PipelineError("offline lint rejected generated rows")
    reused = quality.reuse_candidates(read_rows(REUSE))
    stats = quality.mix(linted + reused, work, REPLAY, small=True)
    projected, estimated = build_requests(specs.build_specs(RAW))
    print(json.dumps({"projected_total_usd": round(estimated + PROJECTED_AWS + API_RESERVE, 4), "work": str(work), "lint": lint, "mix": stats,
                      "projected_batch_requests": {k: len(v) for k, v in projected.items()},
                      "estimated_batch_usd": round(estimated, 4)}, ensure_ascii=False, indent=2))


class DataPipeline:
    def __init__(self, state, save_training):
        self.state = state
        self.save_training = save_training
        self.path = WORK / "STATE.json"
        self.cost_path = WORK / "cost_log.jsonl"

    def save(self, data):
        save_json(self.path, data)
        self.state["batch_jobs"] = {name: job["job_id"] for name, job in data.get("jobs", {}).items()
                                    if "job_id" in job}
        self.state["data_api_usd"] = data.get("spent_usd", 0)
        self.save_training(self.state)

    def run(self):
        # v4 clients bind these paths on import. The dry run never imports cloud clients.
        v4_paths.WORK = WORK
        v4_paths.S3_PREFIX = "local-assistant/v6"
        v4_paths.SPEND_CAP_USD = CAP
        import costs  # noqa: PLC0415
        import mistral_batch  # noqa: PLC0415
        import s3util  # noqa: PLC0415

        self.batch = mistral_batch
        self.costs = costs
        self.s3 = s3util
        phases = ("init", "programmatic", "submit_gen", "wait_gen", "lint", "decon", "mix", "upload")
        self.costs.reconcile_from_log()
        data = read_json(self.path)
        if data.get("status") == "done":
            return  # Training owns API totals after the data phase.
        data.update(status="running", started_unix=data.get("started_unix", time.time()))
        data.pop("error", None)
        data.pop("error_phase", None)
        self.save(data)
        for phase in phases:
            if data.get("phases", {}).get(phase, {}).get("done"):
                continue
            self.state.update(status="running", phase=f"data:{phase}")
            self.save(data)
            print(f"data:{phase}", flush=True)
            result = getattr(self, phase)()
            data = read_json(self.path)
            data["spend"] = {"api_usd": data.get("spent_usd", 0), "cap_usd": CAP}
            data.setdefault("phases", {})[phase] = {"done": True, "t": time.time(), **result}
            self.save(data)
        data.update(status="done", finished_unix=time.time())
        self.save(data)

    def init(self):
        library = specs.build_library()
        save_json(WORK / "tools_v6.json", library)
        return {"n_tools": len(library)}

    def programmatic(self):
        rows = specs.build_specs(RAW)
        write_rows(WORK / "specs.jsonl", rows)
        return {"rows": len(rows), "by_bucket": dict(Counter(row["bucket"] for row in rows))}

    def submit_gen(self):
        batches, estimate = build_requests(read_rows(WORK / "specs.jsonl"))
        data = read_json(self.path)
        if (estimate > API_BATCH_CAP or
            self.state["spend"]["total_usd"] + estimate + PROJECTED_AWS + API_RESERVE > CAP):
            raise PipelineError("spend cap")
        for tag, rows in batches.items():
            if not rows:
                continue
            name = f"v6_gen_{tag}"
            data = read_json(self.path)
            job = data.setdefault("jobs", {}).get(name, {})
            if job.get("job_id"):
                continue
            if job.get("creating"):
                raise PipelineError(f"batch creation outcome unknown for {name}; recover its job ID before retry")
            file_id = job.get("file_id")
            if not file_id:
                path = v4_paths.work("batch_in", f"{name}.jsonl")
                write_rows(path, rows)
                file_id = self.batch.upload_file(path)
            job = {"name": name, "file_id": file_id, "model": MODELS[tag], "n": len(rows),
                   "creating": True}
            data["jobs"][name] = job
            self.save(data)
            submitted = self.batch.create_job(file_id, MODELS[tag], name, purpose="v6-sft-phrasing")
            job.update(job_id=submitted["id"], status=submitted.get("status"),
                       submitted_unix=int(time.time()), creating=False)
            self.save(data)
        return {"estimate_usd": round(estimate, 6), "n": sum(map(len, batches.values()))}

    def wait_gen(self):
        names = list(read_json(self.path)["jobs"])
        # A crash between billing and writing the merged marker must not bill
        # the same local batch usage twice.
        if self.cost_path.exists():
            data = read_json(self.path)
            for entry in read_rows(self.cost_path):
                name = entry["tag"]
                if name in data["jobs"] and (WORK / "batch_out" / f"{name}.jsonl").exists():
                    data["jobs"][name].update(merged=True, status="SUCCESS")
            self.save(data)
        final = {}
        deadline = time.time() + BATCH_WAIT_SECONDS
        while len(final) < len(names):
            if time.time() >= deadline:
                raise PipelineError("batch polling timed out")
            for name in names:
                if name in final:
                    continue
                try:
                    status = self.batch.poll_job(name)
                except Exception as exc:
                    logging.warning("Batch poll failed for %s (%s)", name, type(exc).__name__)
                    continue
                finally:
                    self.save(read_json(self.path))
                if status == "FAILED":
                    raise PipelineError(f"batch {name} failed")
                if status == "SUCCESS":
                    if not (WORK / "batch_out" / f"{name}.jsonl").is_file():
                        raise PipelineError(f"batch {name} completed without output")
                    final[name] = status
            if len(final) < len(names):
                time.sleep(v4_paths.POLL_SEC)
        return {"jobs": final}

    def lint(self):
        phrasing = {}
        for name, job in read_json(self.path)["jobs"].items():
            for result in read_rows(WORK / "batch_out" / f"{name}.jsonl"):
                key = result["custom_id"]
                if result.get("finish") != "stop":
                    phrasing[key] = "incomplete_response"
                    continue
                value = extract.extract_json(result["content"])
                phrasing[key] = ((value.get("user_lines"), job["model"])
                                 if isinstance(value, dict) else "unparseable_response")
        _, stats = lint_rows(read_rows(WORK / "specs.jsonl"), phrasing, WORK)
        return stats

    def decon(self):
        if self.state["spend"]["total_usd"] + API_RESERVE > CAP:
            raise PipelineError("spend cap")
        # Screening the full eligible v5 pool up front leaves clean replacements
        # within each quota when decontamination drops a candidate.
        candidates = read_rows(WORK / "linted.jsonl") + quality.reuse_candidates(read_rows(REUSE))
        kept = quality.run_decon(candidates, WORK)
        write_rows(WORK / "decon.jsonl", kept)
        return read_json(WORK / "decon_stats.json")

    def mix(self):
        return quality.mix(read_rows(WORK / "decon.jsonl"), WORK, replay_path=REPLAY)

    def upload(self):
        return {"uris": self.s3.upload_outputs([
            WORK / name for name in ("sft_mix_v6.jsonl", "data_stats_v6.json",
                                     "lint_stats.json", "decon_stats.json", "cost_log.jsonl")
        ])}

    def fail(self, phase, error):
        data = read_json(self.path)
        data.update(status="error", error_phase=phase, error=error)
        data["spend"] = {"api_usd": data.get("spent_usd", 0), "cap_usd": CAP}
        self.save(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-data", type=int, metavar="N")
    if "--dry-run-data" in sys.argv or any(arg.startswith("--dry-run-data=") for arg in sys.argv):
        dry_run(parser.parse_args().dry_run_data)
        return 0

    from train.orchestrate_v6 import TrainingError, prepare_resume, run_pipeline, save_state  # noqa: PLC0415
    from train.submit_train import add_training_args, stamp  # noqa: PLC0415

    add_training_args(parser)
    parser.add_argument("--resume-train", action="store_true",
                        help="resume a failed or stopped non-OOM training job")
    parser.add_argument("--judge-python", default="/workspace/benchmark-research/mt-venv/bin/python")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (RUN / "orchestrate.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("v6 pipeline already running", file=sys.stderr)
            return 1
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(RUN / "orchestrate.log"), logging.StreamHandler()],
        )
        state = read_json(RUN / "STATE.json")
        if state.get("status") == "done":
            return 0
        state.setdefault("stamp", stamp())
        state.setdefault("jobs", {})
        state.setdefault("done", [])
        state.setdefault("training", {"instance": args.instance, "image": args.image, "spot": args.spot})
        state.setdefault("spend", {"api_usd": 0, "aws_usd": 0, "total_usd": 0, "cap_usd": CAP})
        state.update(status="running", phase="data:init")
        state.pop("error", None)
        pipeline = DataPipeline(state, save_state)
        try:
            pipeline.run()
            state["phase"] = "training_setup"
            prepare_resume(state, args)
            run_pipeline(state, args)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            # Remote exception bodies and subprocess commands may contain credentials.
            error = redact_error(exc)
            phase = state.get("phase", "init")
            state.update(status="failed", error=error)
            if phase.startswith("data:"):
                pipeline.fail(phase.removeprefix("data:"), error)
            else:
                save_state(state)
            print(f"{phase} failed: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
