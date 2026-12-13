"""Build/upload the GRPO prompt set, then run the smoke, GRPO train, GGUF, ACE + W2C and gate pipeline.

Resumable: state lives in /workspace/local-assistant-work/grpo/STATE.json. Never prints secrets.

  python run_grpo.py                      # full pipeline from v4 (waits for a free GPU)
  python run_grpo.py --init-prefix local-assistant/checkpoints/v7-merged/   # start from the v7 blend
  python run_grpo.py --gpu-status         # print whether the GPU gate is open and exit
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

WORK = Path("/workspace/local-assistant-work/grpo")
DATA = WORK / "data"
PROMPTS = DATA / "grpo_prompts.jsonl"
BUILD_PYTHON = WORK / ".venv/bin/python"
SECRET = re.compile(r"(?i)(key|token|secret|password|authorization)[^\s]*\s*[:=]\s*\S+")


def redact_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return SECRET.sub(r"\1=<redacted>", text)[:500]


def build_and_upload(state, save_state):
    from train.submit_train import BUCKET, PROMPTS_KEY, REGION  # noqa: PLC0415
    import boto3  # noqa: PLC0415

    if not PROMPTS.is_file():
        with (WORK / "build_prompts.log").open("a") as log:
            subprocess.run([BUILD_PYTHON, HERE / "build_prompts.py"], cwd=HERE, check=True, timeout=3600,
                           stdout=log, stderr=subprocess.STDOUT)
    cost_state = DATA / "STATE.json"
    if cost_state.is_file():
        state["data_api_usd"] = json.loads(cost_state.read_text()).get("spent_usd", 0.0)
    stats = json.loads((DATA / "prompt_stats.json").read_text())
    state["prompts"] = {k: stats[k] for k in ("n", "by_lang", "by_kind", "by_channel")}
    boto3.client("s3", region_name=REGION).upload_file(str(PROMPTS), BUCKET, PROMPTS_KEY)
    save_state(state)


def main():
    from train.orchestrate_grpo import (  # noqa: PLC0415
        CAP_USD, PLANNED_TRAIN_STEPS, RUN, TrainingError, gpu_busy, prepare_resume, run_pipeline, save_state,
    )
    from train.submit_train import REGION, add_training_args, stamp  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_training_args(parser)
    parser.add_argument("--max-steps", type=int, default=PLANNED_TRAIN_STEPS)
    parser.add_argument("--grpo-args", default="", help="extra grpo_train.py flags, e.g. '--learning_rate 5e-6'")
    parser.add_argument("--resume-train", action="store_true", help="resume a failed or stopped non-OOM train job")
    parser.add_argument("--judge-python", default="/workspace/benchmark-research/mt-venv/bin/python")
    parser.add_argument("--gpu-status", action="store_true")
    args = parser.parse_args()
    if args.gpu_status:
        import boto3  # noqa: PLC0415
        print(gpu_busy(boto3.client("sagemaker", region_name=REGION)) or "free")
        return 0
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "orchestrate.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("GRPO pipeline already running", file=sys.stderr)
            return 1
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(RUN / "orchestrate.log"), logging.StreamHandler()],
        )
        path = RUN / "STATE.json"
        state = json.loads(path.read_text()) if path.is_file() else {}
        if state.get("status") == "done":
            return 0
        state.setdefault("stamp", stamp())
        state.setdefault("jobs", {})
        state.setdefault("done", [])
        state.setdefault("training", {"instance": args.instance, "image": args.image, "spot": args.spot,
                                      "init": args.init_prefix})
        state.setdefault("grpo_args", args.grpo_args)
        state.setdefault("spend", {"api_usd": 0, "aws_usd": 0, "total_usd": 0, "cap_usd": CAP_USD})
        state.update(status="running", phase="prompts")
        state.pop("error", None)
        try:
            if "prompts" not in state["done"]:
                build_and_upload(state, save_state)
                state["done"].append("prompts")
                save_state(state)
            prepare_resume(state, args)
            run_pipeline(state, args)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            error = redact_error(exc)
            state.update(status="failed", error=error)
            save_state(state)
            print(f"{state.get('phase')} failed: {error}", file=sys.stderr)
            return 1
        if isinstance(state.get("error"), str):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
