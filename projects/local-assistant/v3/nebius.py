"""Minimal Nebius Token Factory client (OpenAI-compatible) with per-call cost logging. Never prints the key."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

BASE = "https://api.tokenfactory.nebius.com/v1"
COST_LOG = "/workspace/local-assistant-work/v3/cost_log.jsonl"
# $/1M tokens (input, output), tokenfactory.nebius.com/model-catalog.md, 2026-12-01
PRICES = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
    "zai-org/GLM-5.3-Flash": (0.15, 0.50),
    "moonshotai/Kimi-K3.1-Pro": (2.00, 10.00),
    "Qwen/Qwen3-Embedding-8B": (0.01, 0.0),
}
DS, GLM, KIMI = "deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.3-Flash", "moonshotai/Kimi-K3.1-Pro"
_lock = threading.Lock()


def _post(path, body, timeout=180):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), method="POST", headers={
        "Authorization": "Bearer " + os.environ["NEBIUS_API_KEY"], "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _log(model, tag, pt, ct):
    pin, pout = PRICES.get(model, (0, 0))
    cost = pt * pin / 1e6 + ct * pout / 1e6
    with _lock, open(COST_LOG, "a") as f:
        f.write(json.dumps({"t": time.time(), "model": model, "tag": tag, "pt": pt, "ct": ct, "cost": cost}) + "\n")
    return cost


def chat(model, messages, tag="", max_tokens=1800, temperature=0.8, retries=4):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}
    for i in range(retries):
        try:
            r = _post("/chat/completions", body)
            u = r.get("usage") or {}
            _log(model, tag, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
            return r["choices"][0]["message"].get("content") or ""
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            code = getattr(e, "code", None)
            if code in (400, 401, 403, 404):
                raise
            time.sleep(2 * (i + 1))
    return ""


def embed(texts, model="Qwen/Qwen3-Embedding-8B", batch=64):
    out = []
    for i in range(0, len(texts), batch):
        r = _post("/embeddings", {"model": model, "input": texts[i:i + batch]})
        u = r.get("usage") or {}
        _log(model, "embed", u.get("prompt_tokens", u.get("total_tokens", 0)), 0)
        out += [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
    return out


def extract_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for o, c in (("{", "}"), ("[", "]")):
        i, j = text.find(o), text.rfind(c)
        if i >= 0 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None


def total_cost():
    try:
        return sum(json.loads(x)["cost"] for x in open(COST_LOG))
    except FileNotFoundError:
        return 0.0


# ---- Mistral (verifier only; filter, never a source of training text) ----
MISTRAL = "mistral-large-latest"
PRICES[MISTRAL] = (0.70, 2.10)  # $/1M, as logged for the OOD set


def mistral_chat(messages, tag="verify", max_tokens=2500,  # v3 used 600: thinking block truncated ~65% of verdicts
                 temperature=0.0, retries=5):
    body = {"model": MISTRAL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "response_format": {"type": "json_object"}}
    for i in range(retries):
        try:
            req = urllib.request.Request("https://api.mistral.ai/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                         headers={"Authorization": "Bearer " + os.environ["MISTRAL_API_KEY"], "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            u = d.get("usage") or {}
            _log(MISTRAL, tag, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
            txt = d["choices"][0]["message"]["content"]
            if isinstance(txt, list):
                txt = "".join(c.get("text", "") for c in txt if isinstance(c, dict) and c.get("type") == "text")
            return txt or ""
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            code = getattr(e, "code", None)
            if code in (400, 401, 403, 404):
                raise
            time.sleep(4 * (i + 1) + (10 if code == 429 else 0))
    return ""


def cost_by_model():
    out = {}
    try:
        for x in open(COST_LOG):
            r = json.loads(x)
            out[r["model"]] = out.get(r["model"], 0) + r["cost"]
    except FileNotFoundError:
        pass
    return {k: round(v, 4) for k, v in out.items()}


# ---- OpenAI gpt-6.2-sol (second verifier; filter only, never a source of training text) ----
GPT = "gpt-6.2-sol"
PRICES[GPT] = (2.00, 10.00)


def gpt_chat(messages, tag="verify_gpt", reasoning_effort="low", retries=4):
    body = {"model": GPT, "messages": messages, "response_format": {"type": "json_object"}, "reasoning_effort": reasoning_effort}
    for i in range(retries):
        try:
            req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                         headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            u = d.get("usage") or {}
            _log(GPT, tag, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
            return d["choices"][0]["message"].get("content") or ""
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            code = getattr(e, "code", None)
            if code in (400, 401, 403, 404):
                raise
            time.sleep(4 * (i + 1) + (10 if code == 429 else 0))
    return ""
