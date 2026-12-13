"""Score hosted API models (native function calling) on ood_test.jsonl with the same scorer (ood_checker.py) as the open models.

CAVEAT: the items were written by OpenAI and Mistral models, so those families' scores are likely inflated (see README).
  python eval_api_ood.py --models mistral-large-latest,... --cap 5
Writes results/ood_api_<tag>_rows.jsonl (resumable) + results/ood_api_<tag>_metrics.json + results/ood_api_spend.json
Settings: Mistral temperature 0; GPT default temperature (param not sent); reasoning_effort as in the BFCL runs
(Large 4 'low' = minimum, Small 4 'none', Sol 'low' = minimum, Luna/Terra 'none'); Ministral 3 are non-reasoning."""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ood_checker import render_qwen, summarize  # noqa: E402

RES = HERE / "results"
# (provider, input, output, cached-input) USD per 1M tokens: same list prices as ../eval_bfcl_mistral.py
MODELS = {
    "ministral-3b-latest": ("mistral", 0.10, 0.10, 0.01, None),
    "ministral-8b-latest": ("mistral", 0.15, 0.15, 0.015, None),
    "ministral-14b-latest": ("mistral", 0.20, 0.20, 0.02, None),
    "mistral-small-latest": ("mistral", 0.15, 0.60, 0.015, "none"),
    "mistral-large-latest": ("mistral", 0.70, 2.10, 0.07, "low"),
    "gpt-6-luna": ("openai", 0.10, 0.50, 0.01, "none"),
    "gpt-6.1-terra": ("openai", 1.00, 5.00, 0.05, "none"),
    "gpt-6.2-sol": ("openai", 2.00, 10.00, 0.10, "low"),
}
URL = {"mistral": "https://api.mistral.ai/v1/chat/completions", "openai": "https://api.openai.com/v1/chat/completions"}
KEY = {"mistral": "MISTRAL_API_KEY", "openai": "OPENAI_API_KEY"}
lock = threading.Lock()
spend = {"usd": 0.0}


def convert(msgs):
    """ood messages -> chat API messages with matching tool_call ids (9 alnum chars: Mistral requires that)."""
    out, pending, n = [], [], 0
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            tcs = []
            for c in m["tool_calls"]:
                n += 1
                cid = f"call{n:05d}"
                pending.append((cid, c["function"]["name"]))
                tcs.append({"id": cid, "type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}})
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        elif m["role"] == "tool":
            cid, name = pending.pop(0) if pending else (f"call{n:05d}", "tool")
            out.append({"role": "tool", "tool_call_id": cid, "name": name, "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def text_of(content):
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return content or ""


def responses_input(msgs):
    """chat-style ood messages -> OpenAI Responses API input items (gpt-6.2-sol rejects function tools + reasoning_effort on chat/completions)."""
    out, pending, n = [], [], 0
    for m in msgs:
        if m["role"] == "assistant":
            if m.get("content"):
                out.append({"role": "assistant", "content": m["content"]})
            for c in m.get("tool_calls") or []:
                n += 1
                pending.append(f"call{n:05d}")
                out.append({"type": "function_call", "call_id": pending[-1], "name": c["function"]["name"], "arguments": c["function"]["arguments"]})
        elif m["role"] == "tool":
            out.append({"type": "function_call_output", "call_id": pending.pop(0) if pending else f"call{n:05d}", "output": m["content"]})
        elif m["role"] != "system":
            out.append({"role": m["role"], "content": m["content"]})
    return out


def call_responses(model, row, cap, effort, pin, pout, pcache):
    sysm = next((m["content"] for m in row["messages"] if m["role"] == "system"), "")
    body = {"model": model, "instructions": sysm, "input": responses_input(row["messages"]), "max_output_tokens": 4096,
            "tools": [{"type": "function", **t["function"]} for t in row["tools"]], "tool_choice": "auto", "parallel_tool_calls": True,
            "reasoning": {"effort": effort}}
    err = None
    for a in range(8):
        if spend["usd"] >= cap:
            raise RuntimeError("budget cap reached")
        try:
            req = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(), method="POST",
                                         headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=300))
            u = d.get("usage") or {}
            pt, ct = u.get("input_tokens", 0), u.get("output_tokens", 0)
            cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
            usd = ((pt - cached) * pin + cached * pcache + ct * pout) / 1e6
            with lock:
                spend["usd"] += usd
            calls, texts = [], []
            for it in d.get("output") or []:
                if it.get("type") == "function_call":
                    try:
                        args = json.loads(it.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    calls.append({"name": it["name"], "arguments": args})
                elif it.get("type") == "message":
                    texts += [c.get("text", "") for c in it.get("content") or [] if isinstance(c, dict)]
            return {"text": render_qwen(calls, "\n".join(texts)), "tokens": ct, "prompt_tokens": pt, "usd": usd,
                    "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0), "finish": d.get("status")}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:200]!r}"
            if e.code in (400, 401, 403, 404):
                break
            time.sleep(min(2 ** a, 30))
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__
            time.sleep(min(2 ** a, 30))
    return {"text": "", "tokens": 0, "prompt_tokens": 0, "usd": 0.0, "api_error": err}


def call(model, row, cap):
    prov, pin, pout, pcache, effort = MODELS[model]
    if model == "gpt-6.2-sol":
        return call_responses(model, row, cap, effort, pin, pout, pcache)
    body = {"model": model, "messages": convert(row["messages"]), "tools": row["tools"], "tool_choice": "auto", "parallel_tool_calls": True}
    if prov == "mistral":
        body.update(temperature=0, max_tokens=2048)
    else:
        body["max_completion_tokens"] = 4096
    if effort:
        body["reasoning_effort"] = effort
    err = None
    for a in range(8):
        if spend["usd"] >= cap:
            raise RuntimeError("budget cap reached")
        try:
            req = urllib.request.Request(URL[prov], data=json.dumps(body).encode(), method="POST",
                                         headers={"Authorization": "Bearer " + os.environ[KEY[prov]], "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=180))
            u = d.get("usage") or {}
            pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            usd = ((pt - cached) * pin + cached * pcache + ct * pout) / 1e6
            with lock:
                spend["usd"] += usd
            msg = d["choices"][0]["message"]
            calls = []
            for c in msg.get("tool_calls") or []:
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append({"name": c["function"]["name"], "arguments": args})
            return {"text": render_qwen(calls, text_of(msg.get("content"))), "tokens": ct, "prompt_tokens": pt, "usd": usd,
                    "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                    "finish": d["choices"][0].get("finish_reason")}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:200]!r}"
            if e.code in (400, 401, 403, 404):
                break
            time.sleep(min(2 ** a, 30))
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__
            time.sleep(min(2 ** a, 30))
    return {"text": "", "tokens": 0, "prompt_tokens": 0, "usd": 0.0, "api_error": err}


def run(model, rows, cap, limit=None):
    tag = model.replace("-latest", "")
    path = RES / f"ood_api_{tag}_rows.jsonl"
    done = {}
    if path.exists():
        done = {r["id"]: r for r in map(json.loads, open(path)) if not r.get("api_error")}
    todo = [r for r in rows if r["id"] not in done][:limit]
    print(f"{model}: {len(done)} cached, {len(todo)} to run, spent ${spend['usd']:.3f}", flush=True)

    def one(r):
        o = call(model, r, cap)
        rec = {"id": r["id"], "category": r["category"], "lang": r.get("lang", "en"), "tags": r.get("tags", []), "generator": r.get("generator"),
               "expected": r["expected"], **o}
        with lock, open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with ThreadPoolExecutor(8) as ex:
        for rec in ex.map(one, todo):
            done[rec["id"]] = rec
    return [done[r["id"]] for r in rows if r["id"] in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--cap", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=None, help="smoke test")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(HERE / "ood_test.jsonl")]
    sp = RES / "ood_api_spend.json"
    per = json.loads(sp.read_text()) if sp.exists() else {}
    spend["usd"] = sum(per.values())
    for model in a.models.split(","):
        before = spend["usd"]
        res = run(model, rows, a.cap, a.limit)
        per[model] = per.get(model, 0) + spend["usd"] - before
        sp.write_text(json.dumps(per, indent=1))
        if a.limit:
            continue
        errs = sum(1 for r in res if r.get("api_error"))
        metrics = {"model": model, "api_errors": errs, **summarize(res)}
        metrics["mean_reasoning_tokens"] = sum(r.get("reasoning_tokens", 0) for r in res) / len(res)
        gens = {}
        for r in res:
            gens.setdefault(r["generator"].split(":")[0], []).append(r["correct"])
        metrics["per_generator"] = {g: {"n": len(v), "accuracy": sum(v) / len(v)} for g, v in sorted(gens.items())}
        tag = model.replace("-latest", "")
        (RES / f"ood_api_{tag}_metrics.json").write_text(json.dumps(metrics, indent=2))
        print(model, round(metrics["accuracy"], 4), "tokens", round(metrics["mean_output_tokens"], 1), "errors", errs, f"spent ${spend['usd']:.3f}", flush=True)


if __name__ == "__main__":
    main()
