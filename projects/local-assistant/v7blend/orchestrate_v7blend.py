"""Evaluate one v4+v6 weight blend (v7-blend) on ACEBench and When2Call 600.

The blend GGUF (Q4_K_M) is produced on CPU by blend.py plus llama.cpp. This
orchestrator uploads it, runs the ACE and When2Call SageMaker eval jobs one at a
time on ml.g5.xlarge, scores both, runs the resumable Terra judge, and writes the
gate report. It records gpu_busy/current_job in STATE.json for the GRPO worker.
"""

import json
import logging
import math
import os
import re
import subprocess
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectionError, HTTPClientError

from .gates import write_gate_report
from .submit_common import BUCKET, DLC, PREFIX, REGION, REPO, channel, job_request, stamp

WORK = Path("/workspace/local-assistant-work")
RUN = WORK / "v7blend"
STATE = RUN / "STATE.json"
VARIANT = None
ALPHA = None
GGUF_SOURCE = None
RESULTS = REPO / "projects/local-assistant/results"
ACE = RESULTS / "acebench"
W2C = RESULTS / "when2call/generation"
EVAL_FILES = Path("/workspace/ace-sm")
LABEL = None
GGUF_KEY = None
ITEMS = W2C / "items_sample600.jsonl"
COST_FILE = None
CACHE = "ace/cache/llama_build_b12907_cu124_sm86.tar.gz"
LOG_GROUP = "/aws/sagemaker/TrainingJobs"
OOM = re.compile(r"OutOfMemory|CUDA out of memory", re.IGNORECASE)
PROGRESS = re.compile(r"""['"]?(loss|step|epoch)['"]?\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)""")
MARKERS = ("TRAIN_DONE", "MERGE_DONE", "UPLOAD_DONE")
AWS_CONFIG = Config(connect_timeout=15, read_timeout=60, retries={"total_max_attempts": 3})
TERMINAL = frozenset({"Completed", "Failed", "Stopped"})
CAP_USD = 10
AWS_HOURLY_USD = 1.41
MAX_RUNTIME = {"smoke": 3600, "train": 10800, "ace": 5400, "w2c": 3600}
PROJECTED_TRAIN_STEPS = 110
TRAIN_SETUP_SECONDS = 40 * 60
MIN_TRAIN_RUNTIME = PROJECTED_TRAIN_STEPS * 55 + TRAIN_SETUP_SECONDS
MIN_RUNTIME = {"smoke": 35 * 60, "train": MIN_TRAIN_RUNTIME, "ace": 30 * 60, "w2c": 15 * 60}
logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """A training failure described using local, log-safe diagnostics."""


def spent(state):
    """Refresh the public cost totals and return the observed spend."""
    jobs = [job for variant in state.get("variants", {}).values() for job in variant.get("jobs", {}).values()]
    billable = sum(max(job.get("billable_seconds") or 0, job.get("elapsed_seconds", 0)) for job in jobs)
    api = sum(
        json.loads(path.read_text())["spent_usd"]
        for path in (W2C / "v7blend").glob("*/*.judge-terra.jsonl.cost.json")
    )
    aws = billable * AWS_HOURLY_USD / 3600
    total = api + aws
    state["spend"] = {"api_usd": api, "aws_usd": aws, "total_usd": total, "cap_usd": CAP_USD}
    return total


def runtime_budget(state, phase, minimum=None):
    remaining = CAP_USD - spent(state)
    runtime = min(MAX_RUNTIME[phase], math.floor(remaining * 3600 / AWS_HOURLY_USD))
    if runtime < (MIN_RUNTIME[phase] if minimum is None else minimum):
        raise TrainingError("spend cap")
    return runtime


def save_state(state):
    spent(state)
    temporary = STATE.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(state, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(STATE)


def _describe(sm, name):
    try:
        return sm.describe_training_job(TrainingJobName=name)
    except ClientError as error:
        code = error.response["Error"]["Code"]
        message = error.response["Error"]["Message"].lower()
        missing = ("could not find", "does not exist", "not found")
        if code == "ResourceNotFound" or (code == "ValidationException" and any(text in message for text in missing)):
            return None
        raise



def describe(sm, name):
    for attempt in range(5):
        try:
            return _describe(sm, name)
        except (ClientError, ConnectionError, HTTPClientError) as exc:
            if isinstance(exc, ClientError):
                response = exc.response
                if (response["ResponseMetadata"]["HTTPStatusCode"] < 500 and
                    response["Error"]["Code"] not in {"Throttling", "ThrottlingException", "TooManyRequestsException"}):
                    raise
            logger.warning("SageMaker describe failed for %s (%s)", name, type(exc).__name__)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)

def tail_logs(logs, job):
    cursors = job.setdefault("log_tokens", {})
    records = []
    try:
        pages = logs.get_paginator("describe_log_streams").paginate(
            logGroupName=LOG_GROUP, logStreamNamePrefix=job["name"] + "/",
        )
        for page in pages:
            for stream in page["logStreams"]:
                name = stream["logStreamName"]
                request = {"logGroupName": LOG_GROUP, "logStreamName": name, "startFromHead": True}
                token = cursors.get(name)
                # A busy stream can keep appending while it is being read.
                for _ in range(20):
                    if token:
                        request["nextToken"] = token
                    batch = logs.get_log_events(**request)
                    for event in batch["events"]:
                        for line in event["message"].splitlines():
                            if OOM.search(line):
                                job["oom"] = True
                                logger.error("%s CUDA out of memory", job["name"])
                            elif line.strip() in MARKERS:
                                records.append((event["timestamp"], line.strip()))
                            else:
                                metrics = PROGRESS.findall(line)
                                if metrics:
                                    summary = " ".join(f"{key}={value}" for key, value in metrics)
                                    records.append((event["timestamp"], summary))
                    next_token = batch["nextForwardToken"]
                    if next_token == token:
                        break
                    token = next_token
                cursors[name] = token
    except ClientError as error:
        if error.response["Error"]["Code"] not in {"ResourceNotFoundException", "AccessDeniedException"}:
            raise
        if error.response["Error"]["Code"] == "AccessDeniedException":
            logger.warning("CloudWatch log access denied for %s", job["name"])
    for _, line in sorted(records)[-5:]:
        logger.info("%s: %s", job["name"], line)


def wait_job(state, variant, phase, sm, logs, launch, minimum=None):
    job = variant["jobs"].setdefault(phase, build_job(phase, state["stamp"]))
    state.update(gpu_busy=True, current_job=job["name"])
    save_state(state)
    name = job["name"]
    description = describe(sm, name)
    if description is None:
        runtime = runtime_budget(state, phase, minimum)
        launch(name, runtime)
        state.update(gpu_busy=True, current_job=name)
        logger.info("Submitted %s", name)
    deadline = time.time() + 25 * 3600
    while time.time() < deadline:
        description = describe(sm, name)
        if description:
            status = description["TrainingJobStatus"]
            update_job_accounting(job, description)
            try:
                tail_logs(logs, job)
            except (ClientError, ConnectionError, HTTPClientError) as exc:
                logger.warning("CloudWatch poll failed for %s (%s)", name, type(exc).__name__)
            reason = description.get("FailureReason", "")
            if OOM.search(reason):
                job["oom"] = True
            save_state(state)
            logger.info("%s %s/%s billable_seconds=%s", name, status, job["secondary_status"], job["billable_seconds"])
            if status == "Completed":
                return description["ModelArtifacts"]["S3ModelArtifacts"]
            if status in {"Failed", "Stopped"}:
                detail = "CUDA out of memory" if job.get("oom") else status
                raise TrainingError(f"SageMaker {phase} job: {detail}")
        time.sleep(300 if description else 10)
    raise TrainingError(f"SageMaker {phase} wait timed out")


def build_job(phase, job_stamp):
    return {
        "name": f"gpu-workloads-v7blend-{phase}-{VARIANT}-{job_stamp}", "status": None,
        "secondary_status": None, "billable_seconds": None, "log_tokens": {},
    }


def update_job_accounting(job, description):
    status = description["TrainingJobStatus"]
    started = description.get("TrainingStartTime")
    billable = description.get("BillableTimeInSeconds")
    now = datetime.now(UTC)
    if status not in TERMINAL:
        started = started or description.get("CreationTime")
        elapsed = max(0, int((now - started).total_seconds())) if started else 0
    elif billable is None and started:
        elapsed = max(0, int((description.get("TrainingEndTime", now) - started).total_seconds()))
    else:
        elapsed = 0
    job.update(status=status, secondary_status=description.get("SecondaryStatus"),
               billable_seconds=billable, elapsed_seconds=elapsed)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r} in the v3 script")
    return source.replace(old, new)


def submit_eval(sm, s3, name, kind, instance, runtime):
    ace = kind == "ace"
    filename = "job.sh" if ace else "job_w2c.sh"
    scripts = (ACE if ace else W2C) / "code"
    prefix = f"{PREFIX}/code/{name}"
    entrypoint = (scripts / filename).read_text()
    entrypoint = replace_once(
        entrypoint, '"sft-v3 qwen35-4b-v3" "base-4b qwen35-4b-base" "sft-v2 qwen35-4b-v2"',
        f'"{LABEL} qwen35-4b-v7blend-{VARIANT}"',
    )
    entrypoint = replace_once(entrypoint, "kill $SPID; continue;", "kill $SPID; exit 21;")
    entrypoint = replace_once(
        entrypoint, '  echo "== MODEL_DONE', '  [ "$rc" -eq 0 ] || exit 22\n  echo "== MODEL_DONE',
    )
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/{filename}", Body=entrypoint.encode())
    files = (
        {"ace_gen.py": scripts / "ace_gen.py", "acebench.tar.gz": EVAL_FILES / "code/acebench.tar.gz"}
        if ace else {"w2c_gen.py": scripts / "w2c_gen.py", "w2c_items.jsonl": ITEMS}
    )
    channels = [channel("code", prefix + "/"), channel("gguf", GGUF_KEY)]
    cache_key = CACHE
    if not s3.list_objects_v2(Bucket=BUCKET, Prefix=CACHE, MaxKeys=1).get("KeyCount"):
        previous_build = EVAL_FILES / "job1" / Path(CACHE).name
        if previous_build.is_file():
            cache_key = f"{PREFIX}/cache/{previous_build.name}"
            s3.upload_file(str(previous_build), BUCKET, cache_key)
        else:
            cache_key = None
    if cache_key:
        channels.append(channel("cache", cache_key))
    elif ace:
        files["src.tar.gz"] = WORK / "llamacpp/src.tar.gz"
    else:
        raise RuntimeError(f"When2Call requires the v3 llama-server cache at s3://{BUCKET}/{CACHE}")
    for key, path in files.items():
        s3.upload_file(str(path), BUCKET, f"{prefix}/{key}")
    sm.create_training_job(**job_request(
        name, DLC + "2.5.1-gpu-py311-cu124-ubuntu22.04-sagemaker", filename, channels,
        f"{PREFIX}/eval/{kind}/", instance, runtime, 60,
    ))


def extract_eval(s3, artifact, destination):
    bucket, key = artifact.removeprefix("s3://").split("/", 1)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        archive = Path(tmp) / "model.tar.gz"
        s3.download_file(bucket, key, str(archive))
        with tarfile.open(archive) as tar:
            members = [member for member in tar if Path(member.name).parts[:1] in {("raw",), ("logs",)}]
            tar.extractall(destination, members=members, filter="data")


def score_ace():
    destination = ACE / "v7blend" / VARIANT
    score = (ACE / "code/score.py").read_text()
    score = re.sub(r"^MODELS = .*", f"MODELS = [{LABEL!r}]", score, flags=re.M)
    score = replace_once(score, '"/workspace/ace-sm/evalwork"', repr(str(RUN / "ace-evalwork")))
    subprocess.run(
        [EVAL_FILES / "venv/bin/python", "-c", score, destination / "raw", destination], check=True, timeout=600,
    )
    scores = json.loads((destination / "scores.json").read_text()).get(LABEL, {})
    if set(scores) != {"en", "zh"} or any(len(categories) != 18 for categories in scores.values()):
        raise RuntimeError("ACEBench scoring is missing a language or category")


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score_w2c(state, judge_python):
    destination = W2C / "v7blend" / VARIANT
    raw = destination / f"raw/{LABEL}.jsonl"
    judged = destination / f"{LABEL}.judge-terra.jsonl"
    expected = {row["uuid"] for row in jsonl(ITEMS)}
    responses = jsonl(raw)
    if len(responses) != 600 or len(expected) != 600 or {row["uuid"] for row in responses} != expected:
        raise RuntimeError("When2Call generation did not cover all 600 items")
    if not judged.is_file():
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set the judge credential in the orchestrator environment")
        allowance = min(2.0, CAP_USD - spent(state))
        if allowance <= 0:
            raise TrainingError("spend cap")
        log_path = RUN / "judge.log"
        with log_path.open("a") as log:
            try:
                subprocess.run(
                    [judge_python, "-u", Path(__file__).with_name("finish_w2c_score.py"),
                     "--variant", VARIANT, "--cap", str(allowance)], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    check=True, timeout=45 * 60,
                )
            except subprocess.TimeoutExpired:
                raise TrainingError("When2Call judge timed out. See judge.log") from None
            except subprocess.CalledProcessError:
                raise TrainingError("When2Call judge failed. See judge.log") from None
    rows = jsonl(judged)
    actual = {row["uuid"] for row in rows}
    if len(rows) != 600 or actual != expected or any(row["pred"] in {"judge_fail", "error", "empty"} for row in rows):
        raise TrainingError("When2Call judging is incomplete")

    subprocess.run(
        [judge_python, W2C / "code/metrics.py", destination / "metrics.json", f"{LABEL}={judged}"], check=True, timeout=300,
    )


def set_variant(variant, alpha, gguf_source):
    global VARIANT, ALPHA, GGUF_SOURCE, LABEL, GGUF_KEY
    VARIANT, ALPHA, GGUF_SOURCE = variant, alpha, gguf_source
    LABEL = f"sft-v7blend-{variant}"
    GGUF_KEY = f"{PREFIX}/gguf/{variant}/qwen35-4b-v7blend-{variant}-Q4_K_M.gguf"


def read_state():
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def other_gpu_jobs(sm):
    """Names of in-progress SageMaker training jobs that this pipeline did not submit."""
    ours = {
        job["name"]
        for variant in read_state().get("variants", {}).values()
        for job in variant.get("jobs", {}).values()
    }
    names = []
    for page in sm.get_paginator("list_training_jobs").paginate(StatusEquals="InProgress"):
        names.extend(job["TrainingJobName"] for job in page["TrainingJobSummaries"])
    return sorted(set(names) - ours)


def upload_gguf(s3):
    source = Path(GGUF_SOURCE)
    if not source.is_file():
        raise TrainingError(f"blend GGUF missing: {source}")
    head = s3.list_objects_v2(Bucket=BUCKET, Prefix=GGUF_KEY, MaxKeys=1).get("Contents", [])
    if not head or head[0]["Size"] != source.stat().st_size:
        s3.upload_file(str(source), BUCKET, GGUF_KEY)
    return {"gguf_key": GGUF_KEY, "bytes": source.stat().st_size}


def run_variant(state, args):
    sm = boto3.client("sagemaker", region_name=REGION, config=AWS_CONFIG)
    s3 = boto3.client("s3", region_name=REGION, config=AWS_CONFIG)
    logs = boto3.client("logs", region_name=REGION, config=AWS_CONFIG)
    variant = state["variants"].setdefault(VARIANT, {"alpha": ALPHA, "label": LABEL, "done": [], "jobs": {}})
    done = variant["done"]

    def phase(name, action):
        if name in done:
            return
        logger.info("Starting %s %s", VARIANT, name)
        state.update(status="running", phase=f"{VARIANT}:{name}")
        save_state(state)
        action()
        done.append(name)
        save_state(state)

    def evaluate(kind, destination):
        # Never share the single g5 slot with another worker.
        while True:
            busy = other_gpu_jobs(sm)
            job = variant["jobs"].get(kind)
            if not busy or (job and describe(sm, job["name"])):
                break
            logger.warning("Waiting for other SageMaker jobs before %s: %s", kind, ", ".join(busy))
            state.update(phase=f"{VARIANT}:{kind}:waiting_for_gpu_slot", gpu_busy=False, current_job=None)
            save_state(state)
            time.sleep(300)
        try:
            artifact = wait_job(
                state, variant, kind, sm, logs,
                lambda job_name, runtime: submit_eval(sm, s3, job_name, kind, "ml.g5.xlarge", runtime),
            )
        finally:
            job = variant["jobs"].get(kind)
            remote = describe(sm, job["name"]) if job else None
            if remote is None or remote["TrainingJobStatus"] in TERMINAL:
                state.update(gpu_busy=False, current_job=None)
            else:
                state.update(gpu_busy=True, current_job=job["name"])
            save_state(state)
        extract_eval(s3, artifact, destination)

    phase("upload", lambda: upload_gguf(s3))
    phase("ace", lambda: evaluate("ace", ACE / "v7blend" / VARIANT))
    phase("w2c", lambda: evaluate("w2c", W2C / "v7blend" / VARIANT))
    phase("ace_score", score_ace)
    phase("w2c_score", lambda: score_w2c(state, args.judge_python))
    phase("quality_gates", lambda: variant.update(decision=write_gate_report(ACE, W2C, VARIANT)["decision"]))
    state.update(status="idle", phase=f"{VARIANT}:done", gpu_busy=False, current_job=None)
    save_state(state)


def main():
    import argparse
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, help="e.g. a050")
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--judge-python", default="/workspace/benchmark-research/mt-venv/bin/python")
    args = parser.parse_args()
    set_variant(args.variant, args.alpha, args.gguf)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "orchestrate.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("v7blend pipeline already running")
            return 1
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler()])
        state = read_state()
        state.setdefault("stamp", stamp())
        state.setdefault("variants", {})
        state.setdefault("gpu_busy", False)
        state.setdefault("current_job", None)
        try:
            run_variant(state, args)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            state.update(status="failed", error=f"{type(exc).__name__}")
            # A crash while a job is still running must keep the slot marked busy.
            save_state(state)
            # Only the exception type is logged; remote error bodies may carry credentials.
            logger.error("%s failed (%s)", state.get("phase"), type(exc).__name__)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
