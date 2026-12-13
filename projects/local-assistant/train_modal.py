"""Halo 1.3.0 SFT on Modal (1xH100) for the local-assistant project, plus LoRA merge.

  modal run train_modal.py --max-steps 20 --run smoke          # smoke (no eval)
  modal run train_modal.py --run v1                            # full run (config as written)
  # robust to the local client dying (box freeze / snapshot): deploy, then spawn server-side
  modal deploy train_modal.py && python -c "import modal; modal.Function.from_name('halo-la-sft','train_and_merge').spawn(run='v1', resume=True)
  # v2 (continued from v1-merged): ...spawn(run='v2', config='configs/sft-qwen35-4b-tools-lora-v2.yaml')"
  modal run train_modal.py::merge --run v1                     # merge adapter -> /mnt/halo/checkpoints/la-qwen35-4b-<run>-merged

The config is uploaded to the Volume (/mnt/halo/configs/) by the local entrypoint.
"""
from pathlib import Path

import modal

app = modal.App("halo-la-sft")
CFG = "configs/sft-qwen35-4b-tools-lora.yaml"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'",
        # FLA refuses the GatedDeltaNet backward on Hopper with Triton 3.4-3.7.0 (fla #640) unless tilelang is
        # installed; pin torch/triton so the install cannot swap them.
        "pip freeze | grep -E '^(torch|triton)==' > /tmp/pins.txt && cat /tmp/pins.txt && pip install tilelang -c /tmp/pins.txt",
        "pip list 2>/dev/null | grep -i -E '^(torch|triton|tilelang|flash)'",
    )
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_dir(str(Path(__file__).parent / "configs"), "/opt/la/configs")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=150 * 60)
def train_sft(run: str, max_steps: int = 0, resume: bool = False, config: str = CFG) -> int:
    import os
    import whitehalo as wh

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    out = f"/mnt/halo/checkpoints/la-qwen35-4b-lora-{run}"
    ov = [wh.override("output_dir", out)]
    if resume:  # continue from the newest checkpoint-N in output_dir (e.g. after a cancelled run)
        ov += [wh.override("resume_from_checkpoint", True), wh.override("save_steps", 100)]
    if max_steps:
        ov += [wh.override("max_steps", max_steps), wh.override("eval_strategy", "no"),
               wh.override("save_steps", max_steps)]
    res = wh.sft(wh.config_file(Path("/opt/la/configs") / Path(config).name), overrides=ov)
    volume.commit()
    return res.returncode


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=40 * 60)
def merge(run: str, adapter_subdir: str = "") -> str:
    import os
    import subprocess

    os.chdir("/workspace")
    adapter = f"/mnt/halo/checkpoints/la-qwen35-4b-lora-{run}" + (f"/{adapter_subdir}" if adapter_subdir else "")
    out = f"/mnt/halo/checkpoints/la-qwen35-4b-{run}-merged"
    print(os.listdir(adapter), flush=True)
    if not os.path.exists(f"{adapter}/adapter_config.json"):  # final adapter lives in the last checkpoint-N
        ck = sorted((d for d in os.listdir(adapter) if d.startswith("checkpoint-")), key=lambda d: int(d.split("-")[1]))
        adapter = f"{adapter}/{ck[-1]}"
        print("using", adapter, os.listdir(adapter), flush=True)
    subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter, "--output_dir", out], check=True)
    print(os.listdir(out), flush=True)
    volume.commit()
    return out


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=200 * 60)
def train_and_merge(run: str, max_steps: int = 0, resume: bool = False, config: str = CFG) -> str:
    """Server-side driver: train then merge, so nothing depends on a local client staying connected."""
    rc = train_sft.remote(run=run, max_steps=max_steps, resume=resume, config=config)
    if rc != 0:
        raise RuntimeError(f"train_sft rc={rc}")
    out = merge.remote(run=run)
    print("merged ->", out, flush=True)
    return out


@app.local_entrypoint()
def main(run: str = "smoke", max_steps: int = 0, do_merge: bool = True, resume: bool = False):
    rc = train_sft.remote(run=run, max_steps=max_steps, resume=resume)
    if rc != 0:
        raise SystemExit(rc)
    if do_merge:
        print("merged ->", merge.remote(run=run))
