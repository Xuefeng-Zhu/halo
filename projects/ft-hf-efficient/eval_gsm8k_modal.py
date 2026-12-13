"""GSM8K test eval on Modal with vLLM (optionally + LoRA adapter).

Default model is Qwen/Qwen3.5-4B. Thinking is off (`enable_thinking=False`);
Qwen3.5 thinks by default, and official non-thinking is this chat-template flag
(not /think or /nothink). Needs vLLM >= 0.17.0 for model_type qwen3_5.

Greedy decoding, two prompt variants:
  standard : ask for step-by-step reasoning, final answer after '####' or in \\boxed{}
  concise  : same + "be concise" instruction
Metrics: accuracy, mean output tokens, mean tokens (correct only), tokens per correct answer
         (= total output tokens / #correct), truncation rate.

Run (from a venv with `modal`):
  modal run eval_gsm8k_modal.py --limit 20 --tag smoke-qwen35-4b
  modal run eval_gsm8k_modal.py --tag baseline-qwen35-4b --out results/baseline_qwen35_4b_metrics.json
  modal run eval_gsm8k_modal.py --model Qwen/Qwen3-4B-Instruct-2507
  modal run eval_gsm8k_modal.py --adapter /checkpoints/NAME/checkpoint-N --tag sft-v1
Outputs go to Volume `halo-runs` at /evals/<tag>/{<variant>.jsonl, metrics.json}
(Volume is mounted at /mnt/halo; --adapter is a path inside the Volume, e.g. /checkpoints/...).
"""
import json
import re
from pathlib import Path

import modal

app = modal.App("halo-gsm8k-eval")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.17.0", "datasets", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
MAX_NEW_TOKENS = 2048

STANDARD = (
    "Solve the following math problem step by step. "
    "At the end, give the final numeric answer on its own line in the form "
    "'#### <answer>' (you may also put it in \\boxed{}).\n\nProblem: {q}"
)
CONCISE = (
    "Solve the following math problem. Be concise: use as few words and steps as possible "
    "while staying correct, no unnecessary explanation. "
    "At the end, give the final numeric answer on its own line in the form "
    "'#### <answer>' (you may also put it in \\boxed{}).\n\nProblem: {q}"
)
VARIANTS = {"standard": STANDARD, "concise": CONCISE}


def _to_num(s):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip().rstrip(".")
    m = re.search(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    if not m:
        return None
    t = m.group(0)
    try:
        if "/" in t:
            a, b = t.split("/")
            return float(a) / float(b)
        return float(t)
    except Exception:
        return None


def _last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    start = j
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[start : j - 1] if depth == 0 else None


def extract_answer(text):
    """Prefer last '####', then last \\boxed{}, then last number in text."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = list(re.finditer(r"####\s*([^\n]+)", text))
    if m:
        return _to_num(m[-1].group(1))
    b = _last_boxed(text)
    if b is not None:
        b = re.sub(r"\\text\{[^}]*\}", "", b)
        return _to_num(b)
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return _to_num(nums[-1]) if nums else None


def is_correct(pred, gold):
    return pred is not None and abs(pred - gold) < 1e-4


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=45 * 60,
)
def run_eval(
    limit: int = 0,
    adapter: str = "",
    tag: str = "baseline",
    variants: str = "standard,concise",
    model: str = DEFAULT_MODEL,
    enable_thinking: bool = False,
):
    import time

    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    model = model or DEFAULT_MODEL
    ds = load_dataset("openai/gsm8k", "main", split="test")
    if limit:
        ds = ds.select(range(limit))
    questions = [r["question"] for r in ds]
    golds = [float(r["answer"].split("####")[-1].strip().replace(",", "")) for r in ds]

    llm = LLM(
        model,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        enable_lora=bool(adapter),
        max_lora_rank=64,
        seed=0,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    lora = LoRARequest("adapter", 1, str(Path("/mnt/halo") / adapter.lstrip("/"))) if adapter else None
    chat_kwargs = {"enable_thinking": bool(enable_thinking)}

    out_dir = Path("/mnt/halo/evals") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": model,
        "adapter": adapter or None,
        "n": len(ds),
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy",
        "enable_thinking": bool(enable_thinking),
        "variants": {},
    }
    for name in variants.split(","):
        tmpl = VARIANTS[name]
        msgs = [[{"role": "user", "content": tmpl.replace("{q}", q)}] for q in questions]
        ts = time.time()
        outs = llm.chat(msgs, sp, lora_request=lora, use_tqdm=False, chat_template_kwargs=chat_kwargs)
        gen_s = time.time() - ts
        rows, ntok_all, ntok_ok, correct, trunc, think_n = [], [], [], 0, 0, 0
        for q, g, o in zip(questions, golds, outs):
            c = o.outputs[0]
            ntok = len(c.token_ids)
            pred = extract_answer(c.text)
            ok = is_correct(pred, g)
            tr = c.finish_reason == "length"
            leaked = "<think>" in c.text
            think_n += leaked
            correct += ok
            trunc += tr
            ntok_all.append(ntok)
            if ok:
                ntok_ok.append(ntok)
            rows.append(
                {
                    "question": q,
                    "gold": g,
                    "pred": pred,
                    "correct": ok,
                    "tokens": ntok,
                    "truncated": tr,
                    "thinking_leaked": leaked,
                    "output": c.text,
                }
            )
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rows)
        metrics["variants"][name] = {
            "accuracy": correct / n,
            "correct": correct,
            "mean_tokens": sum(ntok_all) / n,
            "mean_tokens_correct": (sum(ntok_ok) / len(ntok_ok)) if ntok_ok else None,
            "tokens_per_correct": (sum(ntok_all) / correct) if correct else None,
            "truncated_frac": trunc / n,
            "thinking_leaked_frac": think_n / n,
            "gen_seconds": gen_s,
        }
        print(name, metrics["variants"][name], flush=True)
    metrics["total_seconds"] = time.time() - t0
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.local_entrypoint()
def main(
    limit: int = 0,
    adapter: str = "",
    tag: str = "",
    variants: str = "standard,concise",
    out: str = "",
    model: str = DEFAULT_MODEL,
    enable_thinking: bool = False,
):
    tag = tag or ("smoke" if limit else ("baseline" if not adapter else "adapter"))
    m = run_eval.remote(
        limit=limit,
        adapter=adapter,
        tag=tag,
        variants=variants,
        model=model,
        enable_thinking=enable_thinking,
    )
    out_path = Path(out or f"results/{tag}_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    print("saved ->", out_path)
