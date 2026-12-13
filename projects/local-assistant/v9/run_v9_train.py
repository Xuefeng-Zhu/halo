#!/usr/bin/env python3
"""Upload the v9 mix and run/resume the v9 SageMaker pipeline (train from merged v4 -> merge -> GGUF -> ACE + W2C ->
Terra judge -> quality gates). State: /workspace/local-assistant-work/v9train/STATE.json. Rerun to resume."""
import argparse, fcntl, json, logging, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train.orchestrate_v9 import RUN, STATE, TrainingError, prepare_resume, run_pipeline, save_state  # noqa: E402
from train.submit_train import BUCKET, add_training_args, stamp  # noqa: E402

MIX = Path("/workspace/local-assistant-work/v9/sft_mix_v9.jsonl")
MIX_KEY = "local-assistant/v9/sft_mix_v9.jsonl"


def main():
    ap = argparse.ArgumentParser()
    add_training_args(ap)
    ap.add_argument("--resume-train", action="store_true")
    ap.add_argument("--judge-python", default="/workspace/benchmark-research/mt-venv/bin/python")
    args = ap.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "orchestrate.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("v9 pipeline already running", file=sys.stderr); return 1
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.FileHandler(RUN / "orchestrate.log"), logging.StreamHandler()])
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        if state.get("status") == "done":
            return 0
        state.setdefault("stamp", stamp()); state.setdefault("jobs", {}); state.setdefault("done", [])
        state.setdefault("training", {"instance": args.instance, "image": args.image, "spot": args.spot})
        state["data_api_usd"] = 0.0  # no new generation: v9 reuses v8 rows
        state.update(status="running"); state.pop("error", None)
        try:
            if "upload_mix" not in state["done"]:
                import boto3
                boto3.client("s3", region_name="us-west-2").upload_file(str(MIX), BUCKET, MIX_KEY)
                state["done"].append("upload_mix"); save_state(state)
            prepare_resume(state, args)
            run_pipeline(state, args)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
            save_state(state)
            print("failed:", state["error"], file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
