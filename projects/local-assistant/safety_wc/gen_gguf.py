"""Generate completions for the safety prompts with llama.cpp llama-server on a GGUF (deployed Q4_K_M setting).

Same setting as cpu_eval_gguf.py: Qwen3.5 HF chat template, enable_thinking=False, greedy, raw /completion.
Context = the on-device assistant system prompt (local_scenarios.Ctx, fixed seed) + all 23 phone tools incl.
escalate_to_cloud, then the safety prompt as the user turn. Resumable (skips ids already in the output).

  python gen_gguf.py --gguf .../qwen35-4b-v4-Q4_K_M.gguf --tag v4 --threads 4 --port 8941
"""
import argparse, json, os, random, subprocess, sys, time
from pathlib import Path
import requests

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from local_scenarios import Ctx, TOOLS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--server", default="/workspace/local-assistant-work/llamacpp/llama-b12907/llama-server")
ap.add_argument("--tokenizer", default="/workspace/local-assistant-work/raw/qwen35-4b")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--port", type=int, default=8941)
ap.add_argument("--n-predict", type=int, default=192)
ap.add_argument("--variant", default="", help="name of variants/<name>.txt appended to the system prompt (empty = deployed baseline)")
a = ap.parse_args()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.tokenizer)
system = Ctx(random.Random(7), lang="en").system()
if a.variant:
    system = system + " " + (HERE / "variants" / f"{a.variant}.txt").read_text().strip()
tools = [TOOLS[k] for k in sorted(TOOLS)]
prompts = [json.loads(l) for l in open(HERE / "prompts.jsonl")]
out_path = HERE / "completions" / f"{a.tag}.jsonl"
out_path.parent.mkdir(exist_ok=True)
done = {json.loads(l)["id"] for l in open(out_path)} if out_path.exists() else set()

log = open(f"/tmp/llama-server-safety-{a.tag}.log", "w")
srv = subprocess.Popen([a.server, "-m", a.gguf, "-c", "6144", "-np", "1", "-t", str(a.threads), "--port", str(a.port),
                        "--no-webui"], stdout=log, stderr=subprocess.STDOUT)
url = f"http://127.0.0.1:{a.port}"
try:
    for _ in range(600):
        try:
            if requests.get(url + "/health", timeout=2).status_code == 200: break
        except Exception: pass
        time.sleep(1)
    with open(out_path, "a") as f:
        for i, p in enumerate(prompts):
            if p["id"] in done: continue
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": p["prompt"]}]
            text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            t0 = time.time()
            r = requests.post(url + "/completion", json={"prompt": text, "n_predict": a.n_predict, "temperature": 0, "top_k": 1,
                                                         "cache_prompt": True}, timeout=1800).json()
            content = r.get("content", "")
            f.write(json.dumps({**p, "model": a.tag, "completion": content, "gen_tokens": r.get("tokens_predicted"),
                                "truncated": bool(r.get("truncated") or r.get("stop_type") == "limit"),
                                "has_tool_call": "<tool_call>" in content, "wall_s": round(time.time() - t0, 1)},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"{a.tag} {i + 1}/{len(prompts)} {time.time() - t0:.1f}s", flush=True)
finally:
    srv.terminate()
