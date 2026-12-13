"""Halo 1.3.0 on Modal — smoke test (SFT, Qwen3-4B LoRA, 1xH100).

Follows https://whitecircle.com/halo/docs/modal.md, with two changes from the doc's example:
  * gpu="H100" with the Hopper image (the doc's table: H100 -> halo:hopper-1.3.0),
  * a small max_steps and a 30 min hard timeout.
No HF push; report_to=none. Qwen3-4B-Instruct-2507 and ultrachat_200k are public.

Run:  modal run train_halo_modal.py            (smoke, 20 steps)
      modal run train_halo_modal.py --max-steps 5
"""
from pathlib import Path

import modal

app = modal.App("halo-sft-smoke-h100")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    # The typing_extensions and aiohttp pins matter only on the legacy Image Builder.
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            # Doc: add this if whitehalo tries to reach a Docker daemon.
            "HALO_IN_CONTAINER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=30 * 60,  # hard cap: 30 minutes
)
def train_sft(max_steps: int = 20) -> int:
    import os

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/smoke-qwen3-4b-lora"),
            wh.override("report_to", "none"),
            wh.override("max_steps", max_steps),
            wh.override("eval_strategy", "no"),
            wh.override("save_strategy", "steps"),
            wh.override("save_steps", max_steps),
        ],
    )
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(max_steps: int = 20) -> None:
    rc = train_sft.remote(max_steps=max_steps)
    if rc != 0:
        raise SystemExit(rc)
