"""Parse multi-turn batch outputs, lint, and keep items that pass the gates."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from extract import extract_json
from lint_format import format_gate, lang_ok, short_text_ok
from paths import work


def _mentions(text: str, call: dict) -> bool:
    blob = re.sub(r"[\W_]+", "", (text or "").lower())
    hits = 0
    for v in (call.get("arguments") or {}).values():
        if isinstance(v, bool) or v is None:
            continue
        s = re.sub(r"[\W_]+", "", str(v).lower())
        if s and s in blob:
            hits += 1
    return hits >= 1


def parse_and_lint(slots: list[dict], parsed_by_cid: dict[str, dict]) -> tuple[list[dict], dict]:
    kept, why = [], Counter()
    for s in slots:
        cid = f"{s['category']}|{s['lang']}|{s['slot']}"
        p = parsed_by_cid.get(cid)
        if not p or str(p.get("finish") or "").startswith("error") or not p.get("content"):
            why["no_output"] += 1
            continue
        obj = extract_json(p["content"])
        if not isinstance(obj, dict):
            why["unparseable"] += 1
            continue
        u1, u2, tr = obj.get("user_1") or "", obj.get("user_2") or "", obj.get("tool_result") or ""
        if not isinstance(u1, str) or not isinstance(u2, str) or not isinstance(tr, str):
            why["missing_fields"] += 1
            continue
        e = lang_ok(u1, s["lang"]) or lang_ok(u2, s["lang"])
        if e:
            why[e] += 1
            continue
        e = short_text_ok(u1, 400) or short_text_ok(u2, 400) or short_text_ok(tr, 400)
        if e:
            why[e] += 1
            continue
        if not _mentions(u1, s["call_1"]):
            why["user1_misses_args"] += 1
            continue
        if not _mentions(u2, s["call_2"]):
            why["user2_misses_args"] += 1
            continue
        if s["category"] == "user_adjust":
            # must not be identical to user_1
            if re.sub(r"\W+", "", u2.lower()) == re.sub(r"\W+", "", u1.lower()):
                why["adjust_unchanged"] += 1
                continue
        e = format_gate([s["call_1"]], s["tools"], [u1] + s.get("spoken", [])) or format_gate(
            [s["call_2"]], s["tools"], [u1, u2] + s.get("spoken", [])
        )
        if e:
            why["format:" + e] += 1
            continue
        item = {
            "slot": s["slot"], "category": s["category"], "lang": s["lang"],
            "model": s["model"], "system": s["system"], "now": s["now"],
            "tools": s["tools"], "call_1": s["call_1"], "call_2": s["call_2"],
            "out": {"user_1": u1, "tool_result": tr, "user_2": u2},
            "source": "v4mt", "generator": s["model"],
        }
        kept.append(item)
        why["ok"] += 1
    st = {"in": len(slots), "kept": len(kept), "reasons": dict(why.most_common()),
          "kept_by_cat": dict(Counter(x["category"] for x in kept)),
          "kept_by_lang": dict(Counter(x["lang"] for x in kept))}
    work("mt_lint_stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    return kept, st


def cap_targets(items: list[dict], targets: dict[str, int], seed: int = 0) -> list[dict]:
    import random
    rng = random.Random(seed)
    by = {}
    for it in items:
        by.setdefault(it["category"], []).append(it)
    out = []
    for cat, pool in by.items():
        rng.shuffle(pool)
        out.extend(pool[: targets.get(cat, len(pool))])
    return out
