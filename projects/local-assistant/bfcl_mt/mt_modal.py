"""BFCL v4 multi-turn generation for open models on Modal (1x H100, vLLM, Qwen3.5 template, thinking off, greedy).

All conversations advance in lock-step rounds: each round renders every active conversation with the model's
chat template (per-conversation tools), generates one assistant step for all of them in one vLLM batch, parses
Qwen <tool_call> blocks (same parser as the single-turn eval), executes the calls in the official BFCL
backends (mt_core.Conv) and continues. Scoring happens locally (mt_score.py) with the official checker.

  unset MODAL_TOKEN_ID MODAL_TOKEN_SECRET
  modal run mt_modal.py --models /mnt/halo/checkpoints/la-qwen35-4b-v3-merged --tags sft-v3 --per-cat 3   # pilot
  modal run mt_modal.py --models "Qwen/Qwen3.5-4B,/mnt/halo/checkpoints/la-qwen35-4b-v2-merged" --tags "base-4b,sft-v2"
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

app = modal.App("halo-tools-eval")
HERE = Path(__file__).parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.17.0", "datasets", "huggingface_hub[hf_transfer]")
    .run_commands("pip install --no-deps bfcl-eval==2026.3.23 && pip install filelock mpmath")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "BFCL_PROJECT_ROOT": "/tmp/bfcl"})
    .add_local_file(str(HERE / "mt_core.py"), "/root/mt_core.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=False, version=2)
H100_USD_PER_S = 0.001097  # Modal list price for H100 (CPU/RAM extra, small)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600, memory=65536)
def generate(model: str, tag: str, categories: list[str] | None = None, per_cat: int = 0,
             max_tokens: int = 1024, max_model_len: int = 32768, max_num_seqs: int = 0) -> dict:
    import sys

    sys.path.insert(0, "/root")
    import mt_core as C
    from vllm import LLM, SamplingParams

    t0 = time.time()
    entries = C.load_entries(categories, per_cat)
    llm = LLM(model, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=0.9, seed=0,
              trust_remote_code=True, enable_prefix_caching=True,
              **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}))
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    t_load = time.time() - t0
    convs = [C.Conv(e, f"gen_{tag}") for e in entries]
    rounds = 0
    max_prompt = 0
    sample_prompt = ""
    while True:
        active = [c for c in convs if not c.done]
        if not active:
            break
        reqs, keep = [], []
        for c in active:
            text = tok.apply_chat_template(c.qwen_messages(), tokenize=False, add_generation_prompt=True,
                                           tools=c.tools, enable_thinking=False)
            if not sample_prompt and c.turn >= 1:
                sample_prompt = text
            ids = tok(text, add_special_tokens=False).input_ids
            max_prompt = max(max_prompt, len(ids))
            if len(ids) + max_tokens > max_model_len:
                c.abort("context_overflow", overflow=True)
                continue
            reqs.append({"prompt_token_ids": ids})
            keep.append((c, len(ids)))
        if not reqs:
            continue
        outs = llm.generate(reqs, sp, use_tqdm=False)
        for (c, n), o in zip(keep, outs):
            out = o.outputs[0]
            text = out.text or ""
            calls = C.parse_qwen_tool_calls(text, c.tools)
            c.feed(calls, C.visible_text(text) if calls else text, len(out.token_ids), n,
                   out.finish_reason == "length", raw=text)
        rounds += 1
        print(f"[{tag}] round {rounds}: batch {len(reqs)}, done {sum(c.done for c in convs)}/{len(convs)}, "
              f"max_prompt {max_prompt}, {time.time() - t0:.0f}s", flush=True)
    wall = time.time() - t0
    payload = {"model": model, "tag": tag, "n": len(convs), "rounds": rounds, "max_prompt_tokens": max_prompt,
               "load_s": t_load, "wall_s": wall, "est_gpu_usd": wall * H100_USD_PER_S,
               "settings": {"max_tokens": max_tokens, "max_model_len": max_model_len, "temperature": 0.0,
                            "enable_thinking": False, "max_num_seqs": max_num_seqs, "per_cat": per_cat,
                            "categories": categories or C.CATEGORIES},
               "sample_prompt_turn2": sample_prompt[-6000:],
               "rows": [c.row() for c in convs]}
    os.makedirs("/mnt/halo/evals/bfcl-mt", exist_ok=True)
    with open(f"/mnt/halo/evals/bfcl-mt/{tag}.json", "w") as f:
        json.dump(payload, f)
    volume.commit()
    return payload


@app.local_entrypoint()
def main(models: str, tags: str, per_cat: int = 0, categories: str = "", max_num_seqs: str = "",
         out_dir: str = "../results/bfcl_multiturn/raw", max_tokens: int = 1024):
    ms = [m.strip() for m in models.split(",") if m.strip()]
    ts = [t.strip() for t in tags.split(",") if t.strip()]
    seqs = [int(x) if x else 0 for x in (max_num_seqs.split(",") if max_num_seqs else [""] * len(ms))]
    cats = [c.strip() for c in categories.split(",") if c.strip()] or None
    assert len(ms) == len(ts) == len(seqs)
    calls = [generate.spawn(m, t, cats, per_cat, max_tokens, 32768, s) for m, t, s in zip(ms, ts, seqs)]
    out = Path(HERE / out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for t, fc in zip(ts, calls):
        p = fc.get()
        name = f"{t}{('_pilot' if per_cat < 10 else f'_sub{per_cat * 4}') if per_cat else ''}.json"
        (out / name).write_text(json.dumps(p, ensure_ascii=False))
        print(f"{t}: n={p['n']} rounds={p['rounds']} wall={p['wall_s']:.0f}s est_gpu=${p['est_gpu_usd']:.2f} "
              f"max_prompt={p['max_prompt_tokens']} -> {out / name}")
