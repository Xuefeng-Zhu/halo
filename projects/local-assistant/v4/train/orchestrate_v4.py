"""Run and resume the v4 training, conversion, and evaluation pipeline."""

import argparse
import fcntl
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from submit_train import BUCKET, DLC, PREFIX, REGION, REPO, add_training_args, channel, job_request, stamp, submit

WORK = Path("/workspace/local-assistant-work")
RUN = WORK / "v4train"
STATE = RUN / "STATE.json"
RESULTS = REPO / "projects/local-assistant/results"
ACE = RESULTS / "acebench"
W2C = RESULTS / "when2call/generation"
EVAL_FILES = Path("/workspace/ace-sm")
MERGED = WORK / "raw/v4-merged"
GGUF = WORK / "gguf/qwen35-4b-v4-Q4_K_M.gguf"
GGUF_KEY = f"w2c/gguf/{GGUF.name}"
LABEL = "sft-v4"
ITEMS = W2C / "items_sample600.jsonl"
CACHE = "ace/cache/llama_build_b12907_cu124_sm86.tar.gz"
LOG_GROUP = "/aws/sagemaker/TrainingJobs"
OOM = re.compile(r"OutOfMemory|CUDA out of memory", re.IGNORECASE)
PROGRESS = re.compile(r"\b(loss|step)\b|TRAIN_DONE|MERGE_DONE|UPLOAD_DONE", re.IGNORECASE)
logger = logging.getLogger(__name__)


def save_state(state):
    temporary = STATE.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(state, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(STATE)


def describe(sm, name):
    try:
        return sm.describe_training_job(TrainingJobName=name)
    except ClientError as error:
        code = error.response["Error"]["Code"]
        message = error.response["Error"]["Message"].lower()
        if code == "ResourceNotFound" or (
            code == "ValidationException" and ("could not find" in message or "does not exist" in message or "not found" in message)
        ):
            return None
        raise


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
                while True:
                    if token:
                        request["nextToken"] = token
                    batch = logs.get_log_events(**request)
                    for event in batch["events"]:
                        for line in event["message"].splitlines():
                            if OOM.search(line):
                                job["oom"] = True
                                logger.error("%s: %s", job["name"], line[:500])
                            elif PROGRESS.search(line):
                                records.append((event["timestamp"], line[:500]))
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


def wait_job(state, phase, sm, logs, launch):
    job = state["jobs"].setdefault(phase, {"name": f"gpu-workloads-v4-{phase}-{state['stamp']}"})
    save_state(state)
    name = job["name"]
    description = describe(sm, name)
    if description is None:
        launch(name)
        logger.info("Submitted %s", name)
    while True:
        description = describe(sm, name)
        if description:
            status = description["TrainingJobStatus"]
            job.update({
                "status": status, "secondary_status": description.get("SecondaryStatus"),
                "billable_seconds": description.get("BillableTimeInSeconds"),
            })
            tail_logs(logs, job)
            reason = description.get("FailureReason", "")
            if OOM.search(reason):
                job["oom"] = True
            save_state(state)
            logger.info("%s %s/%s billable_seconds=%s", name, status, job["secondary_status"], job["billable_seconds"])
            if status == "Completed":
                return description["ModelArtifacts"]["S3ModelArtifacts"]
            if status in {"Failed", "Stopped"}:
                detail = "CUDA out of memory" if job.get("oom") else reason or status
                raise RuntimeError(f"{name}: {detail}")
        time.sleep(300 if description else 10)


def download_model(s3, train_job):
    prefix = f"{PREFIX}/{train_job}/merged/"
    marker = MERGED / ".v4-train-job"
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
        for name in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"):
            shutil.copyfile(WORK / "raw/qwen35-4b-full" / name, model / name)
        (model / marker.name).write_text(train_job)
        model.replace(MERGED)


def convert():
    GGUF.parent.mkdir(parents=True, exist_ok=True)
    llama = WORK / "llamacpp"
    with tempfile.TemporaryDirectory(dir=GGUF.parent) as tmp:
        bf16 = Path(tmp) / "qwen35-4b-v4-bf16.gguf"
        quantized = Path(tmp) / GGUF.name
        subprocess.run(
            [llama / ".venv/bin/python", llama / "llama.cpp-b12907/convert_hf_to_gguf.py", MERGED,
             "--outtype", "bf16", "--outfile", bf16], check=True, cwd=WORK,
        )
        subprocess.run(
            [llama / "llama-b12907/llama-quantize", bf16, quantized, "Q4_K_M"], check=True, cwd=WORK,
        )
        quantized.replace(GGUF)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of {old!r} in the v3 script")
    return source.replace(old, new)


def submit_eval(sm, s3, name, kind):
    ace = kind == "ace"
    filename = "job.sh" if ace else "job_w2c.sh"
    scripts = (ACE if ace else W2C) / "code"
    prefix = f"{PREFIX}/code/{name}"
    entrypoint = (scripts / filename).read_text()
    entrypoint = replace_once(
        entrypoint, '"sft-v3 qwen35-4b-v3" "base-4b qwen35-4b-base" "sft-v2 qwen35-4b-v2"',
        '"sft-v4 qwen35-4b-v4"',
    )
    entrypoint = replace_once(entrypoint, "kill $SPID; continue;", "kill $SPID; exit 21;")
    entrypoint = replace_once(entrypoint, '  echo "== MODEL_DONE', '  [ "$rc" -eq 0 ] || exit 22\n  echo "== MODEL_DONE')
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
    # Historical A10G evaluation. The py311 image runs ace_gen.py with --allow-python-other (see job.sh);
    # the matched H100 evaluation is results/h100_eval/modal_eval.py.
    sm.create_training_job(**job_request(
        name, DLC + "2.5.1-gpu-py311-cu124-ubuntu22.04-sagemaker", filename, channels,
        f"{PREFIX}/eval/{kind}/", "ml.g5.xlarge", 4 if ace else 2, 60,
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
    destination = ACE / "v4"
    score = (ACE / "code/score.py").read_text()
    score = re.sub(r"^MODELS = .*", f"MODELS = [{LABEL!r}]", score, flags=re.M)
    score = replace_once(score, '"/workspace/ace-sm/evalwork"', repr(str(RUN / "ace-evalwork")))
    subprocess.run(
        [EVAL_FILES / "venv/bin/python", "-c", score, destination / "raw", destination], check=True,
    )
    scores = json.loads((destination / "scores.json").read_text()).get(LABEL, {})
    if set(scores) != {"en", "zh"} or any(len(categories) != 18 for categories in scores.values()):
        raise RuntimeError("ACEBench scoring is missing a language or category")


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score_w2c(judge_python):
    destination = W2C / "v4"
    raw = destination / f"raw/{LABEL}.jsonl"
    judged = destination / f"{LABEL}.judge-terra.jsonl"
    expected = {row["uuid"] for row in jsonl(ITEMS)}
    responses = jsonl(raw)
    if len(responses) != 600 or len(expected) != 600 or {row["uuid"] for row in responses} != expected:
        raise RuntimeError("When2Call generation did not cover all 600 items")
    if not judged.is_file():
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set the judge credential in the orchestrator environment")
        script = W2C / "code/judge.py"
        # Keep provider error bodies out of judge artifacts and CloudWatch/local logs.
        source = replace_once(script.read_text(), '"ERR " + str(e)[:100]', 'type(e).__name__')
        runner = "import sys; sys.argv=sys.argv[1:]; exec(compile(sys.stdin.read(), sys.argv[0], 'exec'), {'__file__': sys.argv[0]})"
        temporary = judged.with_suffix(".tmp")
        subprocess.run(
            [judge_python, "-c", runner, script, "--items", ITEMS, "--resp", raw,
             "--out", temporary, "--judge", "gpt-6.1-terra"],
            input=source, text=True, check=True,
        )
        rows = jsonl(temporary)
        if len(rows) != 600 or {row["uuid"] for row in rows} != expected or any(row["pred"] == "judge_fail" for row in rows):
            raise RuntimeError("When2Call judging is incomplete")
        Path(str(temporary) + ".cost.json").replace(Path(str(judged) + ".cost.json"))
        temporary.replace(judged)
    subprocess.run(
        [judge_python, W2C / "code/metrics.py", destination / "metrics.json", f"{LABEL}={judged}"], check=True,
    )


def run_pipeline(state, args):
    sm = boto3.client("sagemaker", region_name=REGION)
    s3 = boto3.client("s3", region_name=REGION)
    logs = boto3.client("logs", region_name=REGION)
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
        wait_job(state, name, sm, logs, lambda job: submit(
            sm, s3, job, max_steps=steps, **state["training"],
        ))

    phase("smoke", lambda: train("smoke", 3))
    phase("train", lambda: train("train", 0))
    phase("download", lambda: download_model(s3, state["jobs"]["train"]["name"]))
    phase("gguf", convert)
    phase("upload", lambda: s3.upload_file(str(GGUF), BUCKET, GGUF_KEY))
    for kind, destination in (("ace", ACE / "v4"), ("w2c", W2C / "v4")):
        def evaluate():
            artifact = wait_job(state, kind, sm, logs, lambda job: submit_eval(sm, s3, job, kind))
            extract_eval(s3, artifact, destination)

        phase(kind, evaluate)
    phase("ace_score", score_ace)
    phase("w2c_score", lambda: score_w2c(args.judge_python))
    state.update(status="done", phase="done")
    save_state(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    parser.add_argument("--judge-python", default="/workspace/benchmark-research/mt-venv/bin/python")
    parser.add_argument(
        "--resume-train", action="store_true",
        help="Restart a failed or stopped non-OOM training job from its S3 checkpoints",
    )
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(RUN / "orchestrate.log"), logging.StreamHandler()],
    )
    with (RUN / "orchestrate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(STATE.read_text()) if STATE.exists() else {
            "stamp": stamp(), "jobs": {}, "done": [], "training": {"instance": args.instance, "image": args.image, "spot": args.spot},
        }
        if state.get("status") == "done":
            return
        if any(job.get("oom") and job.get("status") in {"Failed", "Stopped"} for job in state["jobs"].values()):
            raise SystemExit("The recorded job failed with CUDA OOM")
        if args.resume_train:
            train = state["jobs"].get("train", {})
            if train.get("status") not in {"Failed", "Stopped"} or "train" in state["done"]:
                parser.error("--resume-train requires a failed or stopped full training job")
            state["training"].setdefault("checkpoint_job", train["name"])
            state.setdefault("previous_train_jobs", []).append(train)
            state["jobs"]["train"] = {"name": f"gpu-workloads-v4-train-{stamp()}"}
        state["status"] = "running"
        state.pop("error", None)
        save_state(state)
        try:
            run_pipeline(state, args)
        except Exception as error:
            state.update(status="failed", error=str(error))
            save_state(state)
            raise


if __name__ == "__main__":
    main()
