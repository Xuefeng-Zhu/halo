"""Local-assistant test set eval (vLLM on Modal, greedy, thinking off, Qwen3.5 native tool template).

  modal run la_eval_modal.py --model Qwen/Qwen3.5-4B --tag base-4b
  modal run la_eval_modal.py --model /mnt/halo/checkpoints/la-qwen35-4b-v1-merged --tag sft-v1
Test set: /mnt/halo/data/local-assistant/local_assistant_test.jsonl (built by build_data.py).
Writes results/la_<tag>_metrics.json locally (per-category accuracy, mean output tokens) and per-row dumps to the Volume.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

app = modal.App("halo-la-eval")
gen_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.17.0", "datasets", "huggingface_hub[hf_transfer]")
    .run_commands("pip install --no-deps bfcl-eval && pip install filelock")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "BFCL_PROJECT_ROOT": "/mnt/halo/bfcl"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
TEST = "/mnt/halo/data/local-assistant/local_assistant_test.jsonl"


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
def generate(model: str, tp: int = 1, max_num_seqs: int = 0) -> dict:
    import time

    from vllm import LLM, SamplingParams

    rows = [json.loads(x) for x in open(TEST)]
    t0 = time.time()
    llm = LLM(model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=0, trust_remote_code=True,
              tensor_parallel_size=tp, **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}))
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(_hf_messages(r["messages"]), tools=r["tools"], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for r in rows]
    ts = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1024, skip_special_tokens="gemma" not in model.lower()), use_tqdm=False)
    gen_s = time.time() - ts
    res = [{"id": r["id"], "category": r["category"], "lang": r.get("lang", "en"), "tags": r.get("tags", []), "expected": r["expected"], "text": o.outputs[0].text,
            "tokens": len(o.outputs[0].token_ids)} for r, o in zip(rows, outs)]
    return {"model": model, "gen_seconds": gen_s, "load_seconds": ts - t0, "rows": res}


@app.function(image=gen_image, volumes={"/mnt/halo": volume}, timeout=5 * 60)
def save(tag: str, rows: list, metrics: dict) -> str:
    d = Path("/mnt/halo/evals/local-assistant") / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(d / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    volume.commit()
    return str(d)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3.5-4B", tag: str = "base-4b", tp: int = 1, max_num_seqs: int = 0):
    sys.path.insert(0, str(Path(__file__).parent))
    from la_checker import summarize

    payload = generate.remote(model, tp, max_num_seqs)
    allr = payload["rows"]
    metrics = {"model": model, **summarize(allr), "gen_seconds": payload["gen_seconds"]}
    out = Path(__file__).parent / "results" / f"la_{tag}_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("volume ->", save.remote(tag, allr, metrics))
