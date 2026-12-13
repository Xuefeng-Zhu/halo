"""OOD test-set eval on Modal (vLLM, greedy, thinking off) — same generation setup as ../la_eval_modal.py, several models in parallel.

  modal volume put halo-runs ood_test.jsonl /data/local-assistant/ood_test.jsonl --force
  modal run ood_eval_modal.py --models "Qwen/Qwen3.5-4B,/mnt/halo/checkpoints/la-qwen35-4b-v1-merged" --tags "base-4b,sft-v1"
Writes results/ood_<tag>_metrics.json + results/ood_<tag>_rows.jsonl locally (scored with ood_checker.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

app = modal.App("halo-la-ood-eval")
gen_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.17.0", "datasets", "huggingface_hub[hf_transfer]")
    .run_commands("pip install --no-deps bfcl-eval && pip install filelock")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "BFCL_PROJECT_ROOT": "/mnt/halo/bfcl"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
TEST = "/mnt/halo/data/local-assistant/ood_test.jsonl"


def _hf_messages(msgs):
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if v is not None}
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {"name": c["function"]["name"],
                                "arguments": json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


@app.function(image=gen_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=40 * 60, memory=65536)
def generate(model: str) -> dict:
    import time

    from vllm import LLM, SamplingParams

    volume.reload()
    rows = [json.loads(x) for x in open(TEST)]
    t0 = time.time()
    llm = LLM(model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=0, trust_remote_code=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(_hf_messages(r["messages"]), tools=r["tools"], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for r in rows]
    ts = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024, skip_special_tokens="gemma" not in model.lower()), use_tqdm=False)
    gen_s = time.time() - ts
    res = [{"id": r["id"], "category": r["category"], "lang": r.get("lang", "en"), "tags": r.get("tags", []), "generator": r.get("generator"),
            "expected": r["expected"], "text": o.outputs[0].text, "tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)]
    return {"model": model, "gen_seconds": gen_s, "load_seconds": ts - t0, "total_seconds": time.time() - t0, "rows": res}


@app.function(image=gen_image, volumes={"/mnt/halo": volume}, timeout=5 * 60)
def list_checkpoints() -> list[str]:
    import os
    volume.reload()
    return sorted(os.listdir("/mnt/halo/checkpoints"))


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen3.5-4B", tags: str = "base-4b", list_only: bool = False):
    if list_only:
        print(list_checkpoints.remote())
        return
    here = Path(__file__).parent
    sys.path.insert(0, str(here))
    from ood_checker import summarize

    ms, ts = models.split(","), tags.split(",")
    calls = [generate.spawn(m) for m in ms]
    for m, t, c in zip(ms, ts, calls):
        payload = c.get()
        rows = payload["rows"]
        metrics = {"model": m, **summarize(rows), "gen_seconds": payload["gen_seconds"], "total_seconds": payload["total_seconds"]}
        gens = {}
        for r in rows:
            gens.setdefault(r["generator"].split(":")[0], []).append(r["correct"])
        metrics["per_generator"] = {g: {"n": len(v), "accuracy": sum(v) / len(v)} for g, v in sorted(gens.items())}
        (here / "results").mkdir(exist_ok=True)
        (here / "results" / f"ood_{t}_metrics.json").write_text(json.dumps(metrics, indent=2))
        with open(here / "results" / f"ood_{t}_rows.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(t, json.dumps({"accuracy": metrics["accuracy"], "tokens": metrics["mean_output_tokens"],
                             "per_cat": {k: round(v["accuracy"], 3) for k, v in metrics["per_category"].items()}}), flush=True)
