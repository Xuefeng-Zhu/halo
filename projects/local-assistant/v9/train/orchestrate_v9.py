"""Run and resume the v9 training, conversion, and evaluation pipeline."""

import json
import logging
import math
import os
import re
import subprocess
import shutil
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectionError, HTTPClientError

from .gates import write_gate_report
from .submit_train import BUCKET, DLC, INIT, PREFIX, REGION, REPO, channel, job_request, stamp, submit

WORK = Path("/workspace/local-assistant-work")
RUN = WORK / "v9train"
STATE = RUN / "STATE.json"
RESULTS = REPO / "projects/local-assistant/results"
ACE = RESULTS / "acebench"
W2C = RESULTS / "when2call/generation"
EVAL_FILES = Path("/workspace/ace-sm")
SCRATCH = Path("/var/tmp/la-v9")  # root FS: /workspace is nearly full
MERGED = SCRATCH / "v9-merged"
GGUF = WORK / "gguf/qwen35-4b-v9-Q4_K_M.gguf"
GGUF_KEY = f"{PREFIX}/gguf/{GGUF.name}"
LABEL = "sft-v9"
ITEMS = W2C / "items_sample600.jsonl"
COST_FILE = W2C / "v9" / f"{LABEL}.judge-terra.jsonl.cost.json"
V4_MODEL = "local-assistant/v4/train/gpu-workloads-v4-train-20261206-225723-r2/merged/"
V2_TOKENIZER = "local-assistant/checkpoints/v2-merged/"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
CACHE = "ace/cache/llama_build_b12907_cu124_sm86.tar.gz"
LOG_GROUP = "/aws/sagemaker/TrainingJobs"
OOM = re.compile(r"OutOfMemory|CUDA out of memory", re.IGNORECASE)
PROGRESS = re.compile(r"""['"]?(loss|step|epoch)['"]?\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)""")
MARKERS = ("TRAIN_DONE", "MERGE_DONE", "UPLOAD_DONE")
AWS_CONFIG = Config(connect_timeout=15, read_timeout=60, retries={"total_max_attempts": 3})
TERMINAL = frozenset({"Completed", "Failed", "Stopped"})
CAP_USD = 8
AWS_HOURLY_USD = 1.41
MAX_RUNTIME = {"smoke": 3600, "train": 10800, "ace": 5400, "w2c": 3600}
PROJECTED_TRAIN_STEPS = 70
TRAIN_SETUP_SECONDS = 40 * 60
MIN_TRAIN_RUNTIME = PROJECTED_TRAIN_STEPS * 55 + TRAIN_SETUP_SECONDS
MIN_RUNTIME = {"smoke": 35 * 60, "train": MIN_TRAIN_RUNTIME, "ace": 30 * 60, "w2c": 15 * 60}
logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """A training failure described using local, log-safe diagnostics."""


def spent(state):
    """Refresh the public cost totals and return the observed spend."""
    current = list(state["jobs"].values())
    previous = state.get("previous_train_jobs", [])
    billable = sum(max(job.get("billable_seconds") or 0, job.get("elapsed_seconds", 0))
                   for job in current + previous)
    api = state.get("data_api_usd", 0.0)
    if COST_FILE.exists():
        api += json.loads(COST_FILE.read_text())["spent_usd"]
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


def wait_job(state, phase, sm, logs, launch, minimum=None):
    job = state["jobs"].setdefault(phase, build_job(phase, state["stamp"]))
    save_state(state)
    name = job["name"]
    description = describe(sm, name)
    if description is None:
        runtime = runtime_budget(state, phase, minimum)
        save_state(state)
        launch(name, runtime)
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
        "name": f"gpu-workloads-v9-{phase}-{job_stamp}", "status": None,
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


def checkpoint_objects(s3, prefix):
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
    return {
        obj["Key"].removeprefix(prefix): obj["Size"]
        for page in pages for obj in page.get("Contents", []) if not obj["Key"].endswith("/")
    }


def resume_runtime(s3, checkpoint_job):
    prefix = f"{PREFIX}/checkpoints/{checkpoint_job}/"
    objects = checkpoint_objects(s3, prefix)
    steps = [
        int(match[1]) for key in objects
        if (match := re.fullmatch(r"checkpoint-(\d+)/trainer_state.json", key))
    ]
    if not steps:
        return MIN_TRAIN_RUNTIME
    key = f"{prefix}checkpoint-{max(steps)}/trainer_state.json"
    with s3.get_object(Bucket=BUCKET, Key=key)["Body"] as body:
        state = json.load(body)
    remaining = max(0, state["max_steps"] - state["global_step"])
    return remaining * 55 + TRAIN_SETUP_SECONDS


def init_checkpoint(s3):
    model = checkpoint_objects(s3, V4_MODEL)
    tokenizer = checkpoint_objects(s3, V2_TOKENIZER)
    model = {key: size for key, size in model.items()
             if not key.startswith("original_adapter_config/") and key not in TOKENIZER_FILES}
    if not model.get("config.json") or not any(key.endswith(".safetensors") for key in model):
        raise RuntimeError("The v4 merged checkpoint is missing config or weights")
    if any(not tokenizer.get(key) for key in TOKENIZER_FILES):
        raise RuntimeError("The v2 merged checkpoint is missing tokenizer files")
    target = checkpoint_objects(s3, INIT)
    expected = model | {key: tokenizer[key] for key in TOKENIZER_FILES}
    if target == expected:
        return
    if target.keys() - expected.keys():
        raise RuntimeError("Unexpected objects in the v9 initialization prefix")
    for key, size in expected.items():
        if target.get(key) != size:
            source = V2_TOKENIZER if key in TOKENIZER_FILES else V4_MODEL
            s3.copy({"Bucket": BUCKET, "Key": source + key}, BUCKET, INIT + key)
    if checkpoint_objects(s3, INIT) != expected:
        raise RuntimeError("The v9 initialization checkpoint copy is incomplete")


def download_model(s3, train_job):
    prefix = f"{PREFIX}/{train_job}/merged/"
    marker = MERGED / ".v9-train-job"
    if MERGED.exists():
        if marker.is_file() and marker.read_text() == train_job:
            return
        raise RuntimeError(f"{MERGED} already exists with no matching training job")
    MERGED.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MERGED.parent) as tmp:
        model = Path(tmp) / "model"
        model.mkdir()
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                relative = Path(key.removeprefix(prefix))
                if relative.is_absolute() or ".." in relative.parts:
                    raise RuntimeError("Invalid merged-model object path")
                target = model / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(BUCKET, key, str(target))
        if not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
            raise RuntimeError("Merged model is missing config or weights")
        for name in TOKENIZER_FILES:
            s3.download_file(BUCKET, V2_TOKENIZER + name, str(model / name))
        (model / marker.name).write_text(train_job)
        model.replace(MERGED)


def convert():
    GGUF.parent.mkdir(parents=True, exist_ok=True)
    llama = WORK / "llamacpp"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        bf16 = Path(tmp) / "qwen35-4b-v9-bf16.gguf"
        quantized = Path(tmp) / GGUF.name
        subprocess.run(
            [llama / "venv/bin/python", llama / "llama.cpp-b12907/convert_hf_to_gguf.py", MERGED,
             "--outtype", "bf16", "--outfile", bf16], check=True, cwd=WORK, timeout=1800,
        )
        subprocess.run(
            [llama / "llama-b12907/llama-quantize", bf16, quantized, "Q4_K_M"], check=True, cwd=WORK, timeout=1800,
        )
        shutil.move(str(quantized), GGUF)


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
        '"sft-v9 qwen35-4b-v9"',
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
    destination = ACE / "v9"
    score = (ACE / "code/score.py").read_text()
    score = re.sub(r"^MODELS = .*", f"MODELS = [{LABEL!r}]", score, flags=re.M)
    score = replace_once(score, '"/workspace/ace-sm/evalwork"', repr(str(RUN / "ace-evalwork")))
    subprocess.run(
        [EVAL_FILES / "venv/bin/python", "-c", score, destination / "raw", destination], check=True, timeout=600,
    )
    scores = json.loads((destination / "scores.json").read_text()).get(LABEL, {})
    if set(scores) != {"en", "zh"} or any(len(categories) != 18 for categories in scores.values()):
        raise RuntimeError("ACEBench scoring is missing a language or category")


def ace_sanity():
    """Cheap stop before paying for W2C + judge: v8 failed on ACE special (en irrelevant 96 -> 26)."""
    scores = json.loads((ACE / "v9/scores.json").read_text())[LABEL]
    overall = 100 * sum(scores[lang]["_overall_non_agent"] for lang in ("en", "zh")) / 2
    irrelevant = min(100 * scores[lang]["special_irrelevant"]["accuracy"] for lang in ("en", "zh"))
    error_param = 100 * sum(scores[lang]["special_error_param"]["accuracy"] for lang in ("en", "zh")) / 2
    logger.info("ACE sanity: overall=%.2f min_irrelevant=%.1f error_param=%.1f", overall, irrelevant, error_param)
    if overall < 70.0 or irrelevant < 80.0:
        raise TrainingError(f"ACE sanity stop: overall={overall:.2f} min_irrelevant={irrelevant:.1f}")


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score_w2c(state, judge_python):
    destination = W2C / "v9"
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
                     "--cap", str(allowance)], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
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


def run_pipeline(state, args):
    sm = boto3.client("sagemaker", region_name=REGION, config=AWS_CONFIG)
    s3 = boto3.client("s3", region_name=REGION, config=AWS_CONFIG)
    logs = boto3.client("logs", region_name=REGION, config=AWS_CONFIG)
    done = state["done"]

    def phase(name, action):
        if name not in done:
            logger.info("Starting %s", name)
            state["phase"] = name
            save_state(state)
            action()
            done.append(name)
            save_state(state)

    def train(name, steps):
        checkpoint_job = state["training"].get("checkpoint_job") if name == "train" else None
        minimum = resume_runtime(s3, checkpoint_job) if checkpoint_job else None
        wait_job(state, name, sm, logs, lambda job, runtime: submit(
            sm, s3, job, runtime=runtime, max_steps=steps, **state["training"],
        ), minimum)

    phase("init_ckpt", lambda: init_checkpoint(s3))
    # v9: no smoke job; the identical job.sh/recipe ran end to end for v6.
    phase("train", lambda: train("train", 0))
    phase("download", lambda: download_model(s3, state["jobs"]["train"]["name"]))

    def gguf():
        job = state["jobs"]["train"]["name"]
        if not GGUF.is_file() or state.get("gguf_job") != job:
            convert()
            state["gguf_job"] = job
            save_state(state)
        s3.upload_file(str(GGUF), BUCKET, GGUF_KEY)

    def evaluate(kind, destination):
        instance = state["training"]["instance"]
        artifact = wait_job(
            state, kind, sm, logs, lambda job, runtime: submit_eval(sm, s3, job, kind, instance, runtime),
        )
        extract_eval(s3, artifact, destination)

    phase("gguf", gguf)
    phase("ace", lambda: evaluate("ace", ACE / "v9"))
    phase("ace_score", score_ace)
    phase("ace_sanity", ace_sanity)
    phase("w2c", lambda: evaluate("w2c", W2C / "v9"))
    phase("w2c_score", lambda: score_w2c(state, args.judge_python))
    phase("quality_gates", lambda: write_gate_report(ACE, W2C))
    state.update(status="done", phase="done")
    save_state(state)


def prepare_resume(state, args):
    if any(job.get("oom") and job.get("status") in {"Failed", "Stopped"} for job in state["jobs"].values()):
        raise TrainingError("The recorded job failed with CUDA OOM")
    if not args.resume_train:
        return
    train = state["jobs"].get("train", {})
    if state["training"].get("checkpoint_job") and train.get("status") not in {"Failed", "Stopped"}:
        return
    if train.get("status") not in {"Failed", "Stopped"} or "train" in state["done"]:
        raise TrainingError("--resume-train requires a failed or stopped full training job")
    state["training"].setdefault("checkpoint_job", train["name"])
    state.setdefault("previous_train_jobs", []).append(train)
    state["jobs"]["train"] = build_job("train", stamp())
    save_state(state)
