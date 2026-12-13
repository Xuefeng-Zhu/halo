"""GRPO on Modal (1x H100) for the local-assistant project, with the same pinned stack as the AWS jobs.

The image is a plain Ubuntu 22.04 + Python 3.12 base, and every package is installed into an isolated
venv at /opt/halo-venv (same pins as ``train/job.sh``: torch 2.11 cu130, Transformers 5.24.1, TRL 1.14.2,
PEFT 0.22.0, FLA 0.6.0, causal-conv1d 1.6.2.post1). tilelang is added for the FLA GatedDeltaNet backward
on Hopper. Training checkpoints, the adapter and the merged model live on the ``halo-runs`` volume under
/mnt/halo/grpo/<run>/, and the merged model is also written as a compressed tar for download.

Data lives on the volume: /mnt/halo/grpo/init/<name> (merged start checkpoint) and
/mnt/halo/grpo/data/grpo_prompts.jsonl.

``ctx/halo_code.tar`` (not committed) bundles the repo root files pyproject.toml, README.md, LICENSE,
halo/, scripts/after_training/merge_peft_adapters.py and scripts/cli_arguments.py, plus
projects/local-assistant/grpo/{rewards.py,train/grpo_train.py} at the tar root. Rebuild it from the repo
root with::

    tar -cf projects/local-assistant/grpo/modal/ctx/halo_code.tar pyproject.toml README.md LICENSE \
        APACHE-2.0.txt halo jinja-templates scripts/after_training/merge_peft_adapters.py \
        scripts/cli_arguments.py -C projects/local-assistant/grpo rewards.py -C train grpo_train.py
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOLUME_ROOT = "/mnt/halo"
GRPO = "/mnt/halo/grpo"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu22.04", add_python="3.12")   # nvcc for causal-conv1d
    .apt_install("git", "build-essential", "gcc", "g++", "ca-certificates", "curl")
    .run_commands(
        "python -m venv /opt/halo-venv",
        "/opt/halo-venv/bin/python -m pip install -q --index-url https://download.pytorch.org/whl/cu130 "
        "'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' 'triton==3.6.0'",
        "/opt/halo-venv/bin/python -m pip install -q --upgrade pip",
        "/opt/halo-venv/bin/python -m pip install -q packaging setuptools wheel ninja numpy boto3",
        # no prebuilt causal-conv1d wheel exists for torch 2.11; build from source with gcc (not clang)
        "CAUSAL_CONV1D_FORCE_BUILD=TRUE CC=gcc CXX=g++ MAX_JOBS=8 /opt/halo-venv/bin/python -m pip install -q --no-build-isolation --no-deps 'causal-conv1d==1.6.2.post1'",
        "/opt/halo-venv/bin/python -m pip install -q --no-build-isolation --no-deps tilelang",
        "/opt/halo-venv/bin/python -m pip install -q z3-solver",   # unpinned; corrected in a later layer (keeps cache)
    )
    .add_local_file(str(HERE / "ctx" / "halo_code.tar"), "/opt/code/halo_code.tar", copy=True)
    .run_commands(
        "mkdir -p /opt/halo-src && tar xf /opt/code/halo_code.tar -C /opt/halo-src",
        "cd /opt/halo-src && /opt/halo-venv/bin/python -m pip install -q . "
        "'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130' 'triton==3.6.0' "
        "'transformers==5.24.1' 'trl==1.14.2' 'peft==0.22.0' 'liger-kernel==0.8.4' "
        "'accelerate==1.11.0' 'datasets==5.0.1' 'flash-linear-attention==0.6.0' 'fla-core==0.6.0' "
        "'gram-newton-schulz @ git+https://github.com/Dao-AILab/gram-newton-schulz.git@244a451d684a39d68f593aef03b6fe7cfa6a31d1'",
        "/opt/halo-venv/bin/python -m pip freeze | grep -i -E '^(torch|triton|transformers|trl|peft|flash-linear|fla-core|causal-conv1d|tilelang|liger)'",
    )
    .env({
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": "/opt/halo-src",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "TMPDIR": "/mnt/halo/tmp",
        "TRITON_CACHE_DIR": "/root/.triton",
    })
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-la-grpo")
calls = modal.Dict.from_name("halo-la-grpo-calls", create_if_missing=True)
PY = "/opt/halo-venv/bin/python"


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=14 * 3600, cpu=8, memory=65536)
def grpo(run: str, max_steps: int, init: str = "v4-merged", extra_args: str = "", smoke: bool = False,
         save_steps: int = 25, merge_result: bool = True) -> dict:
    import time
    import traceback

    import threading

    call_id = modal.current_function_call_id()
    begin = time.time()
    calls[call_id] = {"status": "running", "run": run, "started": begin}
    try:
        result = _grpo(run, max_steps, init, extra_args, smoke, save_steps, merge_result)
    except BaseException as exc:  # noqa: BLE001 - recorded for the orchestrator, then re-raised
        # KeyboardInterrupt = SIGINT from Modal (preemption or container stop), not a training error
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        calls[call_id] = {"status": status, "run": run, "seconds": round(time.time() - begin),
                          "error": f"{type(exc).__name__}: {exc}"[:500], "trace": traceback.format_exc()[-3000:]}
        raise
    calls[call_id] = {"status": "done" if result.get("status") in {"trained", "merged"} else "failed",
                      "run": run, "seconds": round(time.time() - begin), "result": result}
    return result


def _grpo(run: str, max_steps: int, init: str, extra_args: str, smoke: bool, save_steps: int,
          merge_result: bool) -> dict:
    import json
    import subprocess
    import threading
    import time

    volume.reload()
    run_dir = Path(GRPO) / run
    checkpoints = run_dir / "checkpoints"
    adapter = run_dir / "adapter"
    merged = run_dir / "merged"
    for path in (checkpoints, run_dir):
        path.mkdir(parents=True, exist_ok=True)
    info = {"run": run, "max_steps": max_steps, "init": init, "smoke": smoke, "extra_args": extra_args}
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    info["gpu"] = gpu
    print("GPU", gpu, flush=True)
    versions = subprocess.run([PY, "-c",
        "from importlib.metadata import version\nimport torch\n"
        "from causal_conv1d import causal_conv1d_fn\nfrom fla.ops.gated_delta_rule import chunk_gated_delta_rule\n"
        "print('cuda_capability', torch.cuda.get_device_capability())\n"
        "print(' '.join(f'{p}=={version(p)}' for p in ('torch','triton','transformers','trl','peft',"
        "'flash-linear-attention','fla-core','causal-conv1d')))\n"], capture_output=True, text=True)
    print(versions.stdout, versions.stderr[-2000:], flush=True)
    info["versions"] = versions.stdout.strip()
    # keep the status dict fresh so a restarted orchestrator can tell a live call from a dead one
    heartbeat_stop = threading.Event()

    def beat():
        while not heartbeat_stop.wait(60):
            try:
                record = dict(calls.get(modal.current_function_call_id()) or {})
                record["heartbeat"] = time.time()
                if record.get("status") == "running":
                    calls[modal.current_function_call_id()] = record
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=beat, daemon=True).start()

    subprocess.run(["rm", "-rf", str(adapter)], check=True)
    command = [PY, "/opt/halo-src/grpo_train.py", "--model", f"{GRPO}/init/{init}",
               "--prompts", f"{GRPO}/data/grpo_prompts.jsonl", "--output_dir", str(checkpoints),
               "--adapter_out", str(adapter), "--max_steps", str(max_steps), "--save_steps", str(save_steps)]
    command += extra_args.split()
    print("RUN", " ".join(command), flush=True)
    started = time.time()
    # own session: a SIGINT sent to the wrapper (Modal preemption / container stop) must not also hit the
    # trainer before the wrapper has committed the volume; the wrapper terminates the trainer itself.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                               start_new_session=True)
    steps = {}
    info["steps"] = steps
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            # tqdm progress bars end with \r, so the step line can follow a progress bar on the same "line"
            index = line.find("GRPO_STEP ")
            if index >= 0:
                fields = dict(part.split("=", 1) for part in line[index:].split()[1:] if "=" in part)
                steps[fields["step"]] = fields
                volume.commit()                      # persist the newest checkpoint after each step
            try:
                call_id = modal.current_function_call_id()
                record = dict(calls.get(call_id) or {})
                record["heartbeat"] = time.time()
                record["last_step"] = int(fields["step"])
                if record.get("status") == "running":
                    calls[call_id] = record
            except Exception:  # noqa: BLE001
                pass
    except BaseException:
        # SIGINT (Modal preemption / container stop): stop the trainer, persist the newest checkpoint
        import os
        import signal
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=20)
        except Exception:  # noqa: BLE001
            pass
        volume.commit()
        raise
    rc = process.wait()
    info.update(returncode=rc, train_seconds=round(time.time() - started), steps=steps)
    if heartbeat_stop is not None:
        heartbeat_stop.set()
    if rc != 0 or not (adapter / "adapter_model.safetensors").is_file():
        info["status"] = "failed"
        (run_dir / "result.json").write_text(json.dumps(info, indent=1))
        volume.commit()
        return info
    (adapter / "training_args.bin").unlink(missing_ok=True)
    info["status"] = "trained"
    if merge_result and not smoke:
        subprocess.run(["rm", "-rf", str(merged)], check=True)
        # Plain transformers + peft merge. merge_peft_adapters.py (halo) imports the FLA/tilelang path, which
        # fails with "OSError: libz3.so.4.15" in this image (it broke the merge after the 400-step run).
        merge_code = (
            "import sys, torch\n"
            "from transformers import AutoModelForCausalLM\n"
            "from peft import PeftModel\n"
            "base, adapter, out = sys.argv[1:4]\n"
            "model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)\n"
            "model = PeftModel.from_pretrained(model, adapter).merge_and_unload()\n"
            "model.save_pretrained(out, safe_serialization=True, max_shard_size='5GB')\n"
        )
        subprocess.run([PY, "-c", merge_code, f"{GRPO}/init/{init}", str(adapter), str(merged)], check=True)
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"):
            source = Path(f"{GRPO}/init/{init}") / name
            if not (merged / name).exists() and source.exists():
                subprocess.run(["cp", str(source), str(merged / name)], check=True)
        bundle = run_dir / "merged.tar"          # safetensors barely compress; plain tar streams fast
        subprocess.run(["tar", "-cf", str(bundle), "-C", str(run_dir), "merged"], check=True)
        info["merged"] = str(merged)
        info["bundle"] = str(bundle)
        info["status"] = "merged"
    (run_dir / "result.json").write_text(json.dumps(info, indent=1))
    volume.commit()
    return info
