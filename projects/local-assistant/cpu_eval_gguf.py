"""CPU (laptop-proxy) eval of a GGUF model with llama.cpp's llama-server: speed + accuracy.

Prompts are rendered with the Qwen3.5 HF chat template (tools, enable_thinking=False) exactly as in the vLLM evals,
then sent raw to /completion (greedy, one request at a time, 1 slot) so per-request latency is what one user sees.

  python cpu_eval_gguf.py --gguf qwen35-4b-sft-Q4_K_M.gguf --tag sft-v1-q4 --n-local 60 --n-bfcl-per-cat 8
Writes results/cpu_<tag>_metrics.json (+ rows); BFCL rows are scored by the official checker later via
  modal volume put ... /evals/tools-baseline/cpu-<tag>/ && modal run ../ft-hf-efficient/eval_tools_modal.py --rescore-from cpu-<tag>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ft-hf-efficient"))


def render(tok, messages, tools):
    return tok.apply_chat_template(messages, tools=tools or None, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--server", default="/workspace/local-assistant-work/llamacpp/llama-b12907/llama-server")
    ap.add_argument("--tokenizer", default="/workspace/local-assistant-work/raw/qwen35-4b")
    ap.add_argument("--test", default="/workspace/local-assistant-work/data/local_assistant_test.jsonl")
    ap.add_argument("--n-local", type=int, default=60)
    ap.add_argument("--n-bfcl-per-cat", type=int, default=8)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--port", type=int, default=8931)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from la_checker import summarize
    from la_eval_modal import _hf_messages
    from eval_tools_modal import CATEGORIES, _messages, _tools_openai, category_from_id  # noqa: F401
    from bfcl_eval.utils import load_dataset_entry

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rng = random.Random(0)
    test = [json.loads(x) for x in open(a.test)]
    local = rng.sample(test, min(a.n_local, len(test)))
    bfcl = []
    for cat in CATEGORIES:
        es = load_dataset_entry(cat)
        bfcl += random.Random(1).sample(es, min(a.n_bfcl_per_cat, len(es)))

    log = open(f"/tmp/llama-server-{a.tag}.log", "w")
    srv = subprocess.Popen([a.server, "-m", a.gguf, "-c", "8192", "-np", "1", "-t", str(a.threads), "--port", str(a.port),
                            "--no-webui", "--cache-ram", "0"], stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(300):
            try:
                if requests.get(url + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)

        def gen(prompt):
            t0 = time.time()
            r = requests.post(url + "/completion", json={"prompt": prompt, "n_predict": 512, "temperature": 0, "top_k": 1,
                                                         "cache_prompt": False}, timeout=900).json()
            wall = time.time() - t0
            tm = r.get("timings", {})
            return r.get("content", ""), {"wall_s": wall, "prompt_tokens": tm.get("prompt_n"), "prompt_tps": tm.get("prompt_per_second"),
                                          "gen_tokens": tm.get("predicted_n"), "gen_tps": tm.get("predicted_per_second")}

        gen(render(tok, [{"role": "user", "content": "hi"}], None))  # warm-up
        lrows = []
        for i, r in enumerate(local):
            text, t = gen(render(tok, _hf_messages(r["messages"]), r["tools"]))
            lrows.append({"id": r["id"], "category": r["category"], "lang": r.get("lang"), "tags": r.get("tags", []),
                          "expected": r["expected"], "text": text, "tokens": t["gen_tokens"] or 0, "timing": t})
            print(f"local {i + 1}/{len(local)} {t['wall_s']:.1f}s", flush=True)
        brows = []
        for i, e in enumerate(bfcl):
            text, t = gen(render(tok, _messages(e), _tools_openai(e.get("function") or [])))
            brows.append({"id": e["id"], "category": category_from_id(str(e["id"])), "text": text, "tokens": t["gen_tokens"] or 0, "timing": t})
            print(f"bfcl {i + 1}/{len(bfcl)} {t['wall_s']:.1f}s", flush=True)
    finally:
        srv.terminate()

    def agg(rows):
        ts = [r["timing"] for r in rows]
        n = len(ts)
        return {"n": n, "mean_wall_s": sum(t["wall_s"] for t in ts) / n,
                "mean_prompt_tokens": sum(t["prompt_tokens"] or 0 for t in ts) / n,
                "mean_gen_tokens": sum(t["gen_tokens"] or 0 for t in ts) / n,
                "prompt_tps": sum(t["prompt_tokens"] or 0 for t in ts) / max(1e-9, sum((t["prompt_tokens"] or 0) / (t["prompt_tps"] or 1e9) for t in ts)),
                "gen_tps": sum(t["gen_tokens"] or 0 for t in ts) / max(1e-9, sum((t["gen_tokens"] or 0) / (t["gen_tps"] or 1e9) for t in ts))}

    m = {"gguf": os.path.basename(a.gguf), "threads": a.threads, "cpu": subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip(),
         "local": {**summarize(lrows), "speed": agg(lrows)}, "bfcl_subset_speed": agg(brows)}
    out = HERE / "results" / f"cpu_{a.tag}_metrics.json"
    out.write_text(json.dumps(m, indent=2, ensure_ascii=False))
    rows_dir = Path(f"/workspace/local-assistant-work/cpu_rows/{a.tag}")
    rows_dir.mkdir(parents=True, exist_ok=True)
    with open(rows_dir / "local.jsonl", "w") as f:
        for r in lrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in brows:
        by.setdefault(r["category"], []).append(r)
    for cat, rs in by.items():
        with open(rows_dir / f"{cat}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps({k: v for k, v in r.items() if k != "timing"}, ensure_ascii=False) + "\n")
    (rows_dir / "metrics.json").write_text(json.dumps({"model": a.tag}))
    print(json.dumps({k: m[k] for k in ("local",)}, indent=1)[:3000])
    print(json.dumps(m["bfcl_subset_speed"]))


if __name__ == "__main__":
    main()
