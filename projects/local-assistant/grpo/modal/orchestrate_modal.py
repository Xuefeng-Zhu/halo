"""GRPO on Modal H100 (training), then the unchanged AWS g5 eval pipeline (GGUF Q4_K_M, ACE, When2Call, Terra).

Phases in /workspace/local-assistant-work/grpo/STATE.json (backend: modal):
  upload_inputs -> modal_smoke -> plan -> modal_train -> download -> upload_merged -> gguf -> ace -> w2c
  -> ace_score -> w2c_score -> quality_gates

Each Modal call runs server-side (spawned); this process polls the ``halo-la-grpo-calls`` Dict, so a
restarted orchestrator re-attaches to a running call instead of starting a second one. Checkpoints are
committed to the ``halo-runs`` volume after every step; a rerun of the same run resumes from the newest.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import os

os.environ["GRPO_MERGED_NAME"] = "grpo-modal-merged"   # keep the AWS-trained merged dir untouched

import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRPO_DIR = HERE.parent
sys.path.insert(0, str(GRPO_DIR))

from train.orchestrate_grpo import (  # noqa: E402
    ACE, BUCKET, GGUF, GGUF_KEY, MERGED, REGION, W2C, WORK,
    blend_state, convert, extract_eval, save_state, score_ace, score_w2c, submit_eval, wait_job,
)
from train.gates import write_gate_report  # noqa: E402

RUN_DIR = WORK / "grpo"
STATE = RUN_DIR / "STATE.json"
MODAL = "/workspace/local-assistant-work/grpo-modal/.venv/bin/modal"
MODAL_PY = "/workspace/local-assistant-work/grpo-modal/.venv/bin/python"
APP = "halo-la-grpo"
CALLS = "halo-la-grpo-calls"
VOLUME = "halo-runs"
SMOKE_RUN = "smoke"
TRAIN_RUN = "train"
SMOKE_STEPS = 3
TARGET_STEPS = 400
MIN_STEPS = 60
MAX_INTERRUPT_RESUMES = 2   # auto-resume after Modal SIGINT (preemption/stop), at most twice
SMOKE_MIN_REWARD = 0.5
SMOKE_MAX_CLIPPED = 0.3
MODAL_CAP_USD = 40.0
MODAL_HOURLY_USD = 4.55            # H100 $4.29/h + 8 CPU / 64 GiB overhead (list prices, upper bound)
TRAIN_OVERHEAD_SECONDS = 12 * 60   # container start, model load, merge, tar
MERGE_SECONDS = 8 * 60
EXTRA_ARGS = "--num_generations 8 --prompts_per_step 4 --micro_batch 8 --generation_batch_size 32"
BLEND_STALE_SECONDS = 3600
logger = logging.getLogger("grpo.modal")


class PipelineError(RuntimeError):
    pass


def modal_env():
    env = dict(os.environ)
    env.pop("MODAL_TOKEN_ID", None)       # the env token fails validation; ~/.modal.toml is used
    env.pop("MODAL_TOKEN_SECRET", None)
    return env


def load_state():
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def modal_spent(state):
    total = 0.0
    modal_state = state.get("modal", {})
    for call in list(modal_state.get("calls", {}).values()) + list(modal_state.get("previous_calls", [])):
        seconds = call.get("seconds") or 0
        if call.get("status") == "running" and call.get("started"):
            seconds = max(seconds, time.time() - call["started"])
        total += seconds
    return total * MODAL_HOURLY_USD / 3600


def refresh_spend(state):
    modal_usd = modal_spent(state)
    spend = state.setdefault("spend", {})
    spend["modal_usd"] = round(modal_usd, 3)
    spend["modal_cap_usd"] = MODAL_CAP_USD
    save_state(state)


GATE_STATS = GRPO_DIR.parent / "gate_stats.py"
GATE_PY = "/workspace/local-assistant-work/v4/.venv/bin/python"   # has numpy
BLEND_PY = "/workspace/local-assistant-work/llamacpp/.venv/bin/python"   # has torch + safetensors
GATE_OUT = RUN_DIR / "gate_stats"


def run_gate_stats(extra=()):
    """Run the statistical gate (paired bootstrap + exact McNemar vs v4); outputs go to the GRPO work dir."""
    GATE_OUT.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([GATE_PY, str(GATE_STATS), "--out", str(GATE_OUT), *extra], cwd=GRPO_DIR.parent,
                            capture_output=True, text=True, timeout=3600)
    summary = json.loads((GATE_OUT / "summary.json").read_text())
    if result.returncode != 0 and not summary.get("versions"):
        raise PipelineError("gate_stats failed: " + result.stderr.strip()[-300:])
    return {name: {"old": v["old_gate"]["verdict"], "new": v["new_gate"]["verdict"],
                   "new_holm": v["new_gate"]["verdict_holm"],
                   "checks": v["new_gate"]["checks"], "category_fails": v["new_gate"]["category_fails"]}
            for name, v in summary["versions"].items()}


def stats_gate(state):
    verdicts = run_gate_stats(["--version",
                               "grpo=acebench/grpo:sft-grpo:when2call/generation/grpo/sft-grpo.judge-terra.jsonl"])
    state["gate_stats"] = verdicts
    state["decision_new_gate"] = "candidate" if verdicts.get("grpo", {}).get("new") == "PASS" else "keep_current"
    logger.info("Statistical gate: %s", json.dumps({k: v["new"] for k, v in verdicts.items()}))


# ------------------------------------------------------------------ inputs
def upload_inputs(state):
    env = modal_env()
    listing = subprocess.run([MODAL, "volume", "ls", VOLUME, "/grpo/init/v4-merged"],
                             capture_output=True, text=True, env=env, timeout=300).stdout
    have = {Path(line.strip()).name for line in listing.splitlines() if line.strip()}
    local = WORK / "raw/v4-merged"
    for path in sorted(local.iterdir()):
        if path.is_file() and path.name not in have:
            subprocess.run([MODAL, "volume", "put", VOLUME, str(path), f"/grpo/init/v4-merged/{path.name}"],
                           check=True, env=env, timeout=3600)
    prompts = RUN_DIR / "data/grpo_prompts.jsonl"
    subprocess.run([MODAL, "volume", "put", "-f", VOLUME, str(prompts), "/grpo/data/grpo_prompts.jsonl"],
                   check=True, env=env, timeout=600)
    state["modal"]["inputs"] = "v4-merged + grpo_prompts.jsonl on volume halo-runs:/grpo"


def choose_start(state):
    """Start point is v4.

    The v7 blend experiment is over: a050 and a030 both failed the statistical gate
    (results/GATE_STATS.md, commit 361bc480 and later; both only on W2C ask 75 -> 71), and no more
    alphas will be tried. No waiting on the blend pipeline.
    """
    state["start_point"] = {
        "init": "v4-merged",
        "gate": "statistical (gate_stats.py)",
        "reason": "v7 blend a050 and a030 both FAIL the statistical gate (W2C ask 75->71); blend experiment over",
    }
    logger.info("GRPO start point v4-merged (blend failed the statistical gate)")


# ------------------------------------------------------------------ modal calls
def call_status(call_id):
    code = (
        "import json, modal\n"
        f"d = modal.Dict.from_name({CALLS!r}, create_if_missing=True)\n"
        f"print('CALL_JSON' + json.dumps(d.get({call_id!r})))\n"
    )
    out = subprocess.run([MODAL_PY, "-c", code], capture_output=True, text=True, env=modal_env(), cwd="/tmp", timeout=300).stdout
    for line in out.splitlines():
        if line.startswith("CALL_JSON"):
            value = line[len("CALL_JSON"):]
            return json.loads(value) if value != "None" else None
    raise PipelineError("could not read Modal call status")


def spawn(state, phase, run, steps, init, extra_args, smoke):
    code = (
        "import modal\n"
        f"fn = modal.Function.from_name({APP!r}, 'grpo')\n"
        f"call = fn.spawn(run={run!r}, max_steps={steps}, init={init!r}, extra_args={extra_args!r}, smoke={smoke!r},"
        f" save_steps={3 if smoke else 25})\n"
        "print('CALL_ID' + call.object_id)\n"
    )
    out = subprocess.run([MODAL_PY, "-c", code], capture_output=True, text=True, env=modal_env(), cwd="/tmp", timeout=600)
    for line in out.stdout.splitlines():
        if line.startswith("CALL_ID"):
            call_id = line[len("CALL_ID"):].strip()
            state["modal"].setdefault("calls", {})[phase] = {
                "call_id": call_id, "run": run, "steps": steps, "init": init, "status": "running",
                "started": time.time(), "spawned_at": datetime.now(UTC).isoformat(),
            }
            logger.info("Spawned Modal %s call %s (%s steps, init %s)", phase, call_id, steps, init)
            refresh_spend(state)
            return call_id
    raise PipelineError("Modal spawn failed: " + out.stderr.strip()[-300:])


def run_modal(state, phase, run, steps, init, extra_args, smoke=False):
    calls = state["modal"].setdefault("calls", {})
    # "interrupted" = the Modal container got SIGINT (preemption / stop); older code recorded that as
    # "failed" with error "KeyboardInterrupt". Both are resumable from the newest volume checkpoint.
    def resumable(entry):
        return entry.get("status") == "interrupted" or entry.get("error") == "heartbeat lost" or (
            entry.get("status") == "failed" and "KeyboardInterrupt" in str(entry.get("error", "")))
    if phase in calls and calls[phase].get("status") == "failed" and not resumable(calls[phase]):
        # never respawn training on its own: the 400-step run finished and only the in-container merge failed
        raise PipelineError(f"Modal {phase} call {calls[phase].get('call_id')} failed; inspect before any respawn")
    interruptions = 0
    while True:
        if phase in calls and resumable(calls[phase]):
            interruptions += 1
            if interruptions > MAX_INTERRUPT_RESUMES:
                raise PipelineError(f"Modal {phase} was interrupted {interruptions - 1} times; not resuming again")
            previous = calls.pop(phase)
            previous["status"] = "interrupted"
            state["modal"].setdefault("previous_calls", []).append(previous)
            save_state(state)
            logger.info("Modal %s call %s was interrupted (KeyboardInterrupt); resuming from the newest checkpoint",
                        phase, previous.get("call_id"))
        if phase not in calls:
            live = live_app_tasks()
            if live:
                raise PipelineError(f"Not spawning Modal {phase}: {live} halo-la-grpo container(s) still running")
            spawn(state, phase, run, steps, init, extra_args, smoke)
        call = calls[phase]
        outcome = poll_modal(state, phase, call)
        if outcome in {"interrupted", "lost"}:
            call["status"] = "interrupted"
            call.setdefault("error", "KeyboardInterrupt" if outcome == "interrupted" else "heartbeat lost")
            continue
        return outcome


def modal_call_graph_status(call_id):
    """Modal's own status of a call (PENDING, SUCCESS, FAILURE, TERMINATED, ...) or None if unknown."""
    code = (
        "import modal\n"
        f"fc = modal.functions.FunctionCall.from_id({call_id!r})\n"
        "for n in fc.get_call_graph():\n"
        f"    if n.function_call_id == {call_id!r}:\n"
        "        print('GRAPH_STATUS', n.status.name)\n"
    )
    try:
        out = subprocess.run([MODAL_PY, "-c", code], capture_output=True, text=True, env=modal_env(),
                             cwd="/tmp", timeout=300).stdout
    except Exception:  # noqa: BLE001
        return None
    for line in out.splitlines():
        if line.startswith("GRAPH_STATUS"):
            return line.split()[1]
    return None


def live_app_tasks():
    """Number of running containers of the Modal app (to avoid a duplicate H100 call). Fails closed."""
    out = subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, text=True, env=modal_env(),
                         cwd="/tmp", timeout=300)
    if out.returncode != 0:
        raise PipelineError("could not list Modal apps to check for running containers")
    for app in json.loads(out.stdout):
        if app.get("description") == APP and app.get("state") == "deployed":
            return int(app.get("tasks") or 0)
    return 0


def poll_modal(state, phase, call):
    while True:
        status = call_status(call["call_id"])
        if status and status.get("status") in {"done", "failed", "interrupted"}:
            call["status"] = status["status"]
            call["seconds"] = status.get("seconds")
            call["result"] = status.get("result")
            refresh_spend(state)
            steps_logged = (status.get("result") or {}).get("steps") or {}
            for step, fields in sorted(steps_logged.items(), key=lambda kv: int(kv[0])):
                logger.info("Modal %s GRPO_STEP step=%s %s", phase, step,
                            " ".join(f"{k}={v}" for k, v in fields.items() if k != "step"))
            if status["status"] == "interrupted" or (
                    status["status"] == "failed" and "KeyboardInterrupt" in str(status.get("error", ""))):
                call["error"] = status.get("error")
                return "interrupted"
            if status["status"] == "failed":
                raise PipelineError(f"Modal {phase} failed: {str(status.get('error'))[:300]}")
            return status.get("result") or {}
        if status is None:
            pending = time.time() - call["started"]
            if pending > 3 * 3600:
                raise PipelineError(f"Modal {phase} call never reported a status")
        elif status.get("status") == "running":
            beat = status.get("heartbeat") or status.get("started") or call["started"]
            if time.time() - beat > 30 * 60:
                # The status Dict heartbeat is not reliable (it was never written for the 17:23 call although
                # training kept going), so confirm with Modal's own call graph and container list before
                # declaring the container dead.
                graph = modal_call_graph_status(call["call_id"])
                live = live_app_tasks()
                if graph in {"PENDING", None} and live:
                    logger.warning("Modal %s status-dict heartbeat stale (%.0f min) but the call is %s with %d "
                                   "container(s) running; continuing to poll", phase, (time.time() - beat) / 60,
                                   graph, live)
                else:
                    return "lost"
        refresh_spend(state)
        logger.info("Modal %s running call=%s elapsed=%.0fs modal_usd=%.2f", phase, call["call_id"],
                    time.time() - call["started"], state["spend"].get("modal_usd", 0))
        time.sleep(120)


def recover_steps_from_volume(run):
    """Step metrics from the newest checkpoint's trainer_state.json on the Modal volume.

    Fallback for the smoke call, whose in-container log parser missed GRPO_STEP lines that tqdm
    printed right after a carriage-return progress bar (fixed in modal_grpo.py for later calls).
    """
    import tempfile
    env = modal_env()
    listing = subprocess.run([MODAL, "volume", "ls", VOLUME, f"/grpo/{run}/checkpoints"],
                             capture_output=True, text=True, env=env, cwd="/tmp", timeout=300).stdout
    numbers = sorted(int(m) for m in re.findall(r"checkpoint-(\d+)", listing))
    if not numbers:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "trainer_state.json"
        subprocess.run([MODAL, "volume", "get", VOLUME,
                        f"/grpo/{run}/checkpoints/checkpoint-{numbers[-1]}/trainer_state.json", str(target)],
                       capture_output=True, env=env, cwd="/tmp", timeout=300)
        if not target.is_file():
            return {}
        history = json.loads(target.read_text()).get("log_history", [])
    steps = {}
    for entry in history:
        if "reward" in entry and "step" in entry:
            fields = {k: str(v) for k, v in entry.items() if not isinstance(v, (list, dict))}
            if "step_seconds" not in fields and "step_time" in fields:
                fields["step_seconds"] = fields["step_time"]
            steps[str(entry["step"])] = fields
    return steps


def ensure_steps(state, phase):
    call = state["modal"].get("calls", {}).get(phase) or {}
    result = call.get("result") or {}
    if result and not result.get("steps"):
        steps = recover_steps_from_volume(call.get("run", phase))
        if steps:
            result["steps"] = steps
            result["steps_source"] = "volume trainer_state.json"
            call["result"] = result
            logger.info("Recovered %d step records for Modal %s from the volume checkpoint", len(steps), phase)
    return result


def step_stats(result):
    steps = result.get("steps") or {}
    later = [v for k, v in steps.items() if int(k) > 1] or list(steps.values())
    def avg(key):
        values = [float(v[key]) for v in later if key in v]
        return sum(values) / len(values) if values else None
    allv = list(steps.values())
    def avg_all(key):
        values = [float(v[key]) for v in allv if key in v]
        return sum(values) / len(values) if values else None
    return {
        "n_steps_logged": len(steps),
        "step_seconds": avg("step_seconds"),
        "first_step_seconds": float(steps["1"]["step_seconds"]) if "1" in steps else None,
        "reward_mean": avg_all("reward"),
        "clipped_max": max((float(v.get("completions/clipped_ratio", 0)) for v in allv), default=None),
        "frac_reward_zero_std": avg_all("frac_reward_zero_std"),
        "mean_completion_length": avg_all("completions/mean_length"),
    }


def plan(state, args):
    smoke = ensure_steps(state, "smoke")
    stats = step_stats(smoke)
    state["modal"]["smoke_stats"] = stats
    if stats["n_steps_logged"] < SMOKE_STEPS or stats["reward_mean"] is None:
        raise PipelineError("Smoke logged no GRPO step metrics")
    if stats["reward_mean"] < SMOKE_MIN_REWARD or (stats["clipped_max"] or 0) > SMOKE_MAX_CLIPPED:
        raise PipelineError(f"Smoke rewards look wrong: {stats}")
    choose_start(state)
    step_seconds = max(stats["step_seconds"] or 0, 1)
    remaining = MODAL_CAP_USD - modal_spent(state)
    affordable = remaining * 3600 / MODAL_HOURLY_USD - TRAIN_OVERHEAD_SECONDS
    steps = min(args.max_steps, math.floor(affordable / (step_seconds * 1.15)))
    if steps < MIN_STEPS:
        raise PipelineError(f"Only {steps} steps fit the Modal budget")
    state["plan"] = {"steps": steps, "step_seconds": step_seconds, "extra_args": EXTRA_ARGS,
                     "init": state["start_point"]["init"],
                     "projected_train_usd": round((steps * step_seconds * 1.15 + TRAIN_OVERHEAD_SECONDS)
                                                  * MODAL_HOURLY_USD / 3600, 2)}
    logger.info("GRPO plan %s", state["plan"])


# ------------------------------------------------------------------ outputs
def download_merged(state):
    call = state["modal"]["calls"]["train"]
    if (call.get("result") or {}).get("status") != "merged":
        raise PipelineError("Modal train call did not produce a merged model")
    marker = MERGED / ".grpo-train-job"
    tag = f"modal:{TRAIN_RUN}:{call['call_id']}"
    if MERGED.exists():
        if marker.is_file() and marker.read_text() == tag:
            return
        raise PipelineError(f"{MERGED} exists with no matching run")
    env = modal_env()
    with subprocess.Popen([MODAL, "volume", "get", VOLUME, f"/grpo/{TRAIN_RUN}/merged.tar", "-"],
                          stdout=subprocess.PIPE, env=env) as getter, \
         tempfile_dir(MERGED.parent) as tmp:
        subprocess.run(["tar", "-xf", "-", "-C", tmp], stdin=getter.stdout, check=True)
        getter.stdout.close()
        if getter.wait() != 0:
            raise PipelineError("Modal volume download failed")
        model = Path(tmp) / "merged"
        if not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
            raise PipelineError("Merged model is missing config or weights")
        (model / marker.name).write_text(tag)
        model.replace(MERGED)


class tempfile_dir:
    def __init__(self, parent):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory(dir=parent)

    def __enter__(self):
        return self._tmp.name

    def __exit__(self, *exc):
        self._tmp.cleanup()


def upload_merged(state, s3):
    prefix = "local-assistant/grpo/modal/train/merged/"
    for path in sorted(MERGED.iterdir()):
        if path.is_file():
            s3.upload_file(str(path), BUCKET, prefix + path.name)
    state["merged_s3"] = f"s3://{BUCKET}/{prefix}"


# ------------------------------------------------------------------ main
def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=TARGET_STEPS)
    parser.add_argument("--judge-python", default="/workspace/benchmark-research/mt-venv/bin/python")
    parser.add_argument("--stop-after", default="", help="stop after this phase (e.g. modal_smoke)")
    args = parser.parse_args()
    # survive the end of the launching session: ignore hangups (started with setsid nohup anyway)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "orchestrate.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("GRPO pipeline already running", file=sys.stderr)
            return 1
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.FileHandler(RUN_DIR / "orchestrate.log"), logging.StreamHandler()])
        state = load_state()
        state["backend"] = "modal"
        modal_state = state.setdefault("modal", {})
        modal_state.update(app=APP, gpu="H100", volume=f"{VOLUME}:/grpo",
                           image="ubuntu 22.04 + venv /opt/halo-venv (torch 2.11 cu130, transformers 5.24.1, "
                                 "trl 1.14.2, peft 0.22.0, FLA 0.6.0, causal-conv1d 1.6.2.post1, tilelang)")
        state.setdefault("jobs", {})
        done = state.setdefault("done", [])
        state.update(status="running")
        state.pop("error", None)
        state.pop("waiting_for_gpu", None)
        s3 = boto3.client("s3", region_name=REGION)

        def phase(name, action):
            if name in done:
                return
            logger.info("Starting %s", name)
            state["phase"] = name
            save_state(state)
            action()
            done.append(name)
            save_state(state)
            if args.stop_after == name:
                raise SystemExit(0)

        try:
            if "prompts" not in done and "upload_inputs" not in done:
                done.append("prompts")      # prompt set already built for the AWS plan
            phase("upload_inputs", lambda: upload_inputs(state))
            phase("modal_smoke", lambda: run_modal(state, "smoke", SMOKE_RUN, SMOKE_STEPS, "v4-merged",
                                                   EXTRA_ARGS, smoke=True))
            phase("plan", lambda: plan(state, args))
            phase("modal_train", lambda: run_modal(state, "train", TRAIN_RUN, state["plan"]["steps"],
                                                   state["plan"]["init"], EXTRA_ARGS))
            phase("download", lambda: download_merged(state))
            phase("upload_merged", lambda: upload_merged(state, s3))

            def gguf():
                tag = (state["modal"]["calls"].get("train") or {}).get("call_id") or \
                    state["modal"]["previous_calls"][-1]["call_id"]
                if not GGUF.is_file() or state.get("gguf_job") != tag:
                    convert()
                    state["gguf_job"] = tag
                    save_state(state)
                s3.upload_file(str(GGUF), BUCKET, GGUF_KEY)

            def evaluate(kind, destination):
                sm = boto3.client("sagemaker", region_name=REGION)
                logs = boto3.client("logs", region_name=REGION)
                artifact = wait_job(state, kind, sm, logs,
                                    lambda job, runtime: submit_eval(sm, s3, job, kind, "ml.g5.xlarge", runtime))
                extract_eval(s3, artifact, destination)

            phase("gguf", gguf)
            phase("ace", lambda: evaluate("ace", ACE / "grpo"))
            phase("w2c", lambda: evaluate("w2c", W2C / "grpo"))
            phase("ace_score", score_ace)
            phase("w2c_score", lambda: score_w2c(state, args.judge_python))
            phase("quality_gates", lambda: write_gate_report(ACE, W2C))   # old fixed-threshold gate, for reference
            phase("gate_stats", lambda: stats_gate(state))                # official statistical gate
            state.update(status="done", phase="done")
            save_state(state)
        except SystemExit:
            state.update(status="paused")
            save_state(state)
            return 0
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:400])
            save_state(state)
            logger.error("%s failed: %s", state.get("phase"), state["error"])
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
