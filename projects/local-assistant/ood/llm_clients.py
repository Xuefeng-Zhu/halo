"""Minimal OpenAI / Mistral chat clients (JSON mode) with token accounting. Keys come from env; never printed."""
import json, os, time, threading, urllib.request, urllib.error

MODELS = {"openai": "gpt-6.2-sol", "mistral": "mistral-large-latest"}
_URL = {"openai": "https://api.openai.com/v1/chat/completions", "mistral": "https://api.mistral.ai/v1/chat/completions"}
_KEY = {"openai": "OPENAI_API_KEY", "mistral": "MISTRAL_API_KEY"}
USAGE = {"openai": {"prompt": 0, "completion": 0, "reasoning": 0, "calls": 0}, "mistral": {"prompt": 0, "completion": 0, "calls": 0}}
SEEN_MODEL = {}
_lock = threading.Lock()


def chat_json(provider: str, system: str, user: str, temperature: float | None = None, retries: int = 4) -> dict:
    body = {"model": MODELS[provider], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"}}
    if temperature is not None and provider == "mistral":
        body["temperature"] = temperature
    if provider == "openai":
        body["reasoning_effort"] = "medium"
    for a in range(retries):
        try:
            req = urllib.request.Request(_URL[provider], data=json.dumps(body).encode(), method="POST",
                                         headers={"Authorization": "Bearer " + os.environ[_KEY[provider]], "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=600))
            with _lock:
                u = d.get("usage", {})
                USAGE[provider]["prompt"] += u.get("prompt_tokens", 0)
                USAGE[provider]["completion"] += u.get("completion_tokens", 0)
                USAGE[provider]["calls"] += 1
                if provider == "openai":
                    USAGE[provider]["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                SEEN_MODEL[provider] = d.get("model")
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "usage_log.jsonl"), "a") as lf:
                    lf.write(json.dumps({"t": time.time(), "provider": provider, "model": d.get("model"), "prompt": u.get("prompt_tokens", 0),
                                         "completion": u.get("completion_tokens", 0)}) + "\n")
            txt = d["choices"][0]["message"]["content"]
            if isinstance(txt, list):  # Mistral Large 4 returns [{"type":"thinking",...},{"type":"text","text":...}]
                txt = "".join(c.get("text", "") for c in txt if isinstance(c, dict) and c.get("type") == "text")
            txt = txt.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
            return json.loads(txt)
        except urllib.error.HTTPError as e:
            msg = e.read()[:300]
            print(f"[{provider}] HTTP {e.code} attempt {a}: {msg!r}", flush=True)
            time.sleep(5 * (a + 1))
        except Exception as e:  # noqa: BLE001
            print(f"[{provider}] error attempt {a}: {e}", flush=True)
            time.sleep(5 * (a + 1))
    raise RuntimeError(f"{provider} failed")
