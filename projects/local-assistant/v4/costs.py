"""Spend tracker with a hard cap. Never logs secrets."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from paths import BATCH_DISCOUNT, PRICES, SPEND_CAP_USD, EMBED_PRICE_IN, work


LOG = work("cost_log.jsonl")
STATE = work("STATE.json")


def load_state() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, STATE)


def spent(st: dict | None = None) -> float:
    st = st or load_state()
    return float(st.get("spent_usd") or 0.0)


def remaining(st: dict | None = None) -> float:
    return SPEND_CAP_USD - spent(st)


def usage_cost(model: str, usage: dict, batch: bool = True) -> float:
    if not usage:
        return 0.0
    prices = PRICES.get(model)
    if not prices:
        raise ValueError(f"no price for model {model!r}")
    inp, out, cached = prices
    pt = usage.get("prompt_tokens") or 0
    ct = usage.get("completion_tokens") or 0
    details = usage.get("prompt_tokens_details") or {}
    cached_t = details.get("cached_tokens") or 0 if isinstance(details, dict) else 0
    bill_in = max(pt - cached_t, 0)
    usd = (bill_in * inp + cached_t * cached + ct * out) / 1e6
    if batch:
        usd *= BATCH_DISCOUNT
    return usd


def embed_cost(prompt_tokens: int) -> float:
    return prompt_tokens * EMBED_PRICE_IN / 1e6


def add_cost(tag: str, model: str, usd: float, extra: dict | None = None) -> float:
    st = load_state()
    rec = {"t": time.time(), "tag": tag, "model": model, "cost": round(usd, 6)}
    if extra:
        rec.update(extra)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    st["spent_usd"] = round(spent(st) + usd, 6)
    st.setdefault("cost_by_model", {})
    st["cost_by_model"][model] = round(st["cost_by_model"].get(model, 0) + usd, 6)
    st["cost_by_tag"] = st.get("cost_by_tag") or {}
    st["cost_by_tag"][tag] = round(st["cost_by_tag"].get(tag, 0) + usd, 6)
    if st["spent_usd"] >= SPEND_CAP_USD:
        st["cap_hit"] = True
    save_state(st)
    return st["spent_usd"]


def estimate_messages_cost(model: str, messages: list, max_tokens: int, n: int, batch=True) -> float:
    """Rough pre-submit estimate from character count (chars/4)."""
    inp = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) / 4
    # assume ~40% of max_tokens actually used
    out = max_tokens * 0.35
    prices = PRICES[model]
    usd = (inp * prices[0] + out * prices[1]) / 1e6 * n
    if batch:
        usd *= BATCH_DISCOUNT
    return usd


def reconcile_from_log() -> float:
    """Rebuild spent_usd from cost_log.jsonl so a stale STATE save cannot drop it."""
    total = 0.0
    by_model = {}
    by_tag = {}
    if LOG.exists():
        for line in LOG.open():
            if not line.strip():
                continue
            r = json.loads(line)
            c = float(r.get("cost") or 0)
            total += c
            m = r.get("model") or "unknown"
            tag = r.get("tag") or "unknown"
            by_model[m] = by_model.get(m, 0) + c
            by_tag[tag] = by_tag.get(tag, 0) + c
    st = load_state()
    st["spent_usd"] = round(total, 6)
    st["cost_by_model"] = {k: round(v, 6) for k, v in by_model.items()}
    st["cost_by_tag"] = {k: round(v, 6) for k, v in by_tag.items()}
    if st["spent_usd"] >= SPEND_CAP_USD:
        st["cap_hit"] = True
    save_state(st)
    return st["spent_usd"]
