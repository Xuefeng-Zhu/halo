"""Synchronous Mistral-API client for the allowed OPEN generator models only (GLM, DeepSeek).
Never prints the key. Logs token usage/cost to v8 work dir."""
import json, os, time, threading
from pathlib import Path
import requests

WORK = Path("/workspace/local-assistant-work/v8")
ALLOWED = {"zai-glm-5-3-flash": (0.15, 0.50), "deepseek-v4-1-flash-1017": (0.30, 1.20)}
_lock = threading.Lock()


def chat(model, messages, max_tokens=2048, temperature=0.8, tag="gen"):
    if model not in ALLOWED:
        raise SystemExit(f"refusing disallowed model {model!r}")
    key = os.environ["MISTRAL_API_KEY"]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    for attempt in range(6):
        try:
            r = requests.post("https://api.mistral.ai/v1/chat/completions", json=body, timeout=(10, 180),
                              headers={"Authorization": f"Bearer {key}"})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * 2); continue
            r.raise_for_status()
            d = r.json()
            break
        except requests.RequestException as e:
            if attempt == 5:
                raise RuntimeError(f"mistral call failed: {type(e).__name__}") from None
            time.sleep(2 ** attempt * 2)
    else:
        raise RuntimeError("mistral call failed after retries")
    u = d.get("usage") or {}
    pi, po = ALLOWED[model]
    cost = u.get("prompt_tokens", 0) * pi / 1e6 + u.get("completion_tokens", 0) * po / 1e6
    with _lock, open(WORK / "cost_log.jsonl", "a") as f:
        f.write(json.dumps({"t": time.time(), "tag": tag, "model": model, "usage": u, "cost": cost}) + "\n")
    c = d["choices"][0]["message"]["content"]
    if isinstance(c, list):  # thinking models: keep text parts only
        c = "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c


def spent():
    p = WORK / "cost_log.jsonl"
    return sum(json.loads(l)["cost"] for l in open(p)) if p.exists() else 0.0
