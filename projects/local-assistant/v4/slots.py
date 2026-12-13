"""Build multi-turn generation slots and Mistral Batch request rows."""
from __future__ import annotations

import json
import random
from collections import Counter

from paths import DEFAULT_DS, DEFAULT_GLM, GLM_SHARE, LANG_MIX, MAX_TOKENS, RAW_SLOTS, SEED, work
from profiles import LANG_DESC, profile
from programmatic import _fill, _lang, openai_subset, valid_call
from tools_lib import as_openai, load_tools


SPEC = """You write natural phone-assistant chat for a training example. The FACTS below are fixed.
Do not invent other tools, do not change the argument values, and do not output tool-call markup.

Language: {lang_desc}
Current time: {now}
User profile: {profile}

Turn 1: the user asks to do this. Every value below must appear in their message, in casual wording:
tool={name1}
arguments={args1}

The assistant will then call that tool. Write a short, plausible tool result (1-2 sentences or compact status). No secrets.

Turn 2 ({kind}):
{turn2}

Return ONLY JSON: {{"user_1": "...", "tool_result": "...", "user_2": "..."}}
"""

ADJUST = """The user CHANGES the request so the next call must be:
tool={name2}
arguments={args2}
Changed fields: {diff}
The user should clearly state the change (not repeat the first request unchanged)."""

SWITCH = """The user SWITCHES to a different task and drops the previous one:
tool={name2}
arguments={args2}
They should not ask to repeat the first tool."""


def _changed(a, b):
    keys = sorted(set(a) | set(b))
    diffs = []
    for k in keys:
        if a.get(k) != b.get(k):
            diffs.append(f"{k}: {a.get(k)!r} -> {b.get(k)!r}")
    return diffs


def _tfunc(t):
    return {"function": {"name": t["name"], "parameters": {"type": "object", "properties": t["properties"], "required": t["required"]}}}


def make_slots(kind: str, n: int, rng: random.Random) -> list[dict]:
    tools = load_tools()
    openai = as_openai(tools)
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 10:
        attempts += 1
        lang = _lang(rng)
        now, system, prof = profile(rng, lang)
        if kind == "user_adjust":
            t = rng.choice(tools)
            c1, sp1 = valid_call(_tfunc(t), rng, now, lang)
            c2 = {"name": c1["name"], "arguments": dict(c1["arguments"])}
            props = t["properties"]
            # change one required or present field
            keys = [k for k in c2["arguments"] if k in props]
            if not keys:
                continue
            k = rng.choice(keys)
            spoken = list(sp1)
            new = _fill(props[k], k, rng, now, spoken, lang)
            if new == c2["arguments"][k]:
                continue
            c2["arguments"][k] = new
            diffs = _changed(c1["arguments"], c2["arguments"])
            if not diffs:
                continue
            turn2 = ADJUST.format(name2=c2["name"], args2=json.dumps(c2["arguments"], ensure_ascii=False), diff="; ".join(diffs))
            need = [t["name"]]
        else:
            if len(tools) < 2:
                continue
            t1, t2 = rng.sample(tools, 2)
            c1, sp1 = valid_call(_tfunc(t1), rng, now, lang)
            c2, sp2 = valid_call(_tfunc(t2), rng, now, lang)
            spoken = sp1 + sp2
            turn2 = SWITCH.format(name2=c2["name"], args2=json.dumps(c2["arguments"], ensure_ascii=False))
            need = [t1["name"], t2["name"]]
        prompt = SPEC.format(
            lang_desc=LANG_DESC[lang], now=now.strftime("%A, %Y-%m-%d %H:%M"),
            profile=prof, name1=c1["name"], args1=json.dumps(c1["arguments"], ensure_ascii=False),
            kind=kind, turn2=turn2,
        )
        model = DEFAULT_GLM if rng.random() < GLM_SHARE else DEFAULT_DS
        slot_id = f"{kind[:3]}{len(rows):05d}"
        rows.append({
            "slot": slot_id, "category": kind, "lang": lang, "model": model,
            "system": system, "now": now.isoformat(), "profile": prof,
            "tools": openai_subset(openai, need, rng, 3, 7),
            "call_1": c1, "call_2": c2, "spoken": spoken,
            "prompt": prompt,
        })
    return rows


def batch_rows(slots: list[dict]) -> dict[str, list[dict]]:
    by = {DEFAULT_GLM: [], DEFAULT_DS: []}
    for s in slots:
        model = s["model"]
        body = {
            "model": model,
            "messages": [{"role": "user", "content": s["prompt"]}],
            "temperature": 0.8,
            "max_tokens": MAX_TOKENS[model],
        }
        by[model].append({"custom_id": f"{s['category']}|{s['lang']}|{s['slot']}", "body": body})
    return by


def write_slots():
    rng = random.Random(SEED + 1)
    all_slots = []
    for kind, n in RAW_SLOTS.items():
        all_slots.extend(make_slots(kind, n, rng))
    path = work("slots.jsonl")
    with path.open("w", encoding="utf-8") as f:
        for s in all_slots:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    counts = {
        "n": len(all_slots),
        "by_cat": dict(Counter(s["category"] for s in all_slots)),
        "by_lang": dict(Counter(s["lang"] for s in all_slots)),
        "by_model": dict(Counter(s["model"] for s in all_slots)),
    }
    work("slots_stats.json").write_text(json.dumps(counts, indent=1))
    return all_slots, counts
