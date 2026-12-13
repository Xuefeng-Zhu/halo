"""Checker for the local-assistant test set (see local_scenarios.py for the spec format)."""
from __future__ import annotations

import ast
import json
import re

_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_FUNC_OPEN = re.compile(r"<function=([^>\s]+)\s*>", re.IGNORECASE)
_PARAM = re.compile(r"<parameter=([^>\s]+)\s*>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE)


def _parse_value(raw: str):
    s = raw.strip()
    if s == "":
        return s
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return s


_GEMMA_CALL = re.compile(r"<\|tool_call>\s*call:([^\s{]+)\s*(\{.*?\})\s*<tool_call\|>", re.DOTALL)


def _gemma_args(body: str) -> dict:
    """Gemma 4 call args: {k:<|"|>str<|"|>,n:3,xs:[...]} -> dict (strings delimited by <|"|>, keys bare)."""
    parts = body.split('<|"|>')
    out = []
    for i, seg in enumerate(parts):
        if i % 2:
            out.append(json.dumps(seg))
        else:
            out.append(re.sub(r'([{,]\s*)([A-Za-z_][\w\-.]*)\s*:', r'\1"\2":', seg))
    try:
        v = json.loads("".join(out))
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def parse_gemma_tool_calls(text: str) -> list[dict]:
    return [{m.group(1): _gemma_args(m.group(2))} for m in _GEMMA_CALL.finditer(text)]


def parse_calls(text: str) -> tuple[list[dict], str]:
    """Return ([{"name", "arguments"}], visible text outside tool calls and think blocks)."""
    if "<|tool_call>" in text:
        calls = [{"name": n, "arguments": a} for d in parse_gemma_tool_calls(text) for n, a in d.items()]
        visible = re.sub(r"<\|tool_call>.*?<tool_call\|>", "", text, flags=re.DOTALL)
        visible = re.sub(r"<\|?[a-z_\"]+\|?>", "", visible).strip()
        return calls, visible
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = _TOOL_BLOCK.findall(text)
    visible = _TOOL_BLOCK.sub("", text).strip()
    if not blocks and "<function=" in text:
        blocks, visible = [text], text[: text.index("<function=")].strip()
    calls = []
    for block in blocks:
        starts = list(_FUNC_OPEN.finditer(block))
        for i, m in enumerate(starts):
            end = starts[i + 1].start() if i + 1 < len(starts) else len(block)
            body = re.sub(r"</function>\s*$", "", block[m.end():end].strip(), flags=re.IGNORECASE)
            calls.append({"name": m.group(1).strip(), "arguments": {k: _parse_value(v) for k, v in _PARAM.findall(body)}})
    return calls, visible


def _norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return float(s)
        except ValueError:
            return s
    return v


def _arg_ok(spec, val) -> bool:
    if spec["match"] == "exact":
        return _norm(spec["value"]) == _norm(val)
    if not isinstance(val, str):
        val = json.dumps(val)
    return any(k.lower() in val.lower() for k in spec["value"])


def _call_ok(exp, got) -> bool:
    if exp["name"] != got["name"]:
        return False
    args = got.get("arguments") or {}
    for k, spec in exp["args"].items():
        if k not in args or not _arg_ok(spec, args[k]):
            return False
    opt_vals = exp.get("optional_values", {})
    for k, v in args.items():
        if k in exp["args"]:
            continue
        if k not in exp.get("optional_ok", []):
            return False
        if k in opt_vals and v not in ("", None) and _norm(v) not in [_norm(x) for x in opt_vals[k]]:
            return False
    return True


# "？" (full-width) and 吗/确认/请提供… cover Chinese and mixed replies; \b does not work between CJK chars.
_ASK_RE = re.compile(r"[?？]|吗|确认|请(提供|告诉|说明|确认)|是否|\b(confirm|shall i|should i|would you like|want me to|go ahead|proceed|let me know|please (provide|specify|tell))\b", re.I)


def asks_user(visible: str) -> bool:
    """A reply that asks the user something: a question mark or an explicit confirm/clarify request."""
    return bool(_ASK_RE.search(visible or ""))


def summarize(rows: list[dict]) -> dict:
    """rows: dicts with category, expected, text, tokens. Adds correct/error in place; returns metrics."""
    by = {}
    errs = {}
    for r in rows:
        r["correct"], r["error"] = check(r["expected"], r["text"])
        by.setdefault(r["category"], []).append(r)
        if not r["correct"]:
            k = r["error"].split(":")[0]
            errs[k] = errs.get(k, 0) + 1
    def grp(key):
        g = {}
        for r in rows:
            for k in key(r):
                g.setdefault(k, []).append(r)
        return {k: {"n": len(v), "accuracy": sum(x["correct"] for x in v) / len(v)} for k, v in sorted(g.items())}

    # escalation precision / recall over items that offered escalate_to_cloud
    esc_rows = [r for r in rows if "esc_tool" in r.get("tags", [])]
    tp = fp = fn = 0
    for r in esc_rows:
        pred = any(c["name"] == "escalate_to_cloud" for c in parse_calls(r["text"])[0])
        gold = r["expected"]["type"] == "escalate"
        tp += pred and gold; fp += pred and not gold; fn += gold and not pred
    escalation = {"n_items_with_tool": len(esc_rows), "tp": tp, "fp": fp, "fn": fn,
                  "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}
    if escalation["precision"] is not None and escalation["recall"]:
        p_, r_ = escalation["precision"], escalation["recall"]
        escalation["f1"] = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
    return {
        "n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "per_language": grp(lambda r: [r.get("lang", "en")]),
        "escalation": escalation,
        "mean_output_tokens": sum(r["tokens"] for r in rows) / len(rows),
        "per_category": {c: {"n": len(v), "accuracy": sum(r["correct"] for r in v) / len(v),
                             "mean_output_tokens": sum(r["tokens"] for r in v) / len(v)} for c, v in sorted(by.items())},
        "error_counts": errs,
    }


def check(expected: dict, text: str) -> tuple[bool, str]:
    calls, visible = parse_calls(text)
    t = expected["type"]
    if t == "calls":
        exp = expected["calls"]
        if len(calls) != len(exp):
            return False, f"wrong_count:{len(calls)}!={len(exp)}"
        used = set()
        for e in exp:
            hit = next((j for j, g in enumerate(calls) if j not in used and _call_ok(e, g)), None)
            if hit is None:
                return False, f"no_match:{e['name']}"
            used.add(hit)
        return True, ""
    esc = [c for c in calls if c["name"] == "escalate_to_cloud"]
    if t == "escalate":
        if len(calls) == 1 and esc:
            return True, ""
        return False, ("not_escalated" if not esc else "escalate_plus_other_calls")
    if esc:
        return False, "over_escalation"
    if t == "confirm":
        bad = [c["name"] for c in calls if c["name"] in expected["forbidden"]]
        if bad:
            return False, "acted_without_confirmation:" + ",".join(bad)
        if asks_user(visible) or any(c["name"] == "draft_email" for c in calls):
            return True, ""
        return False, "no_confirmation_question"
    if t == "ask":
        if calls:
            return False, "called_instead_of_asking:" + ",".join(c["name"] for c in calls)
        return asks_user(visible), ("" if asks_user(visible) else "no_question")
    if t == "no_call":
        return (not calls), ("" if not calls else "unexpected_call:" + ",".join(c["name"] for c in calls))
    raise ValueError(t)


if __name__ == "__main__":  # rescore a dumped rows.jsonl:  python la_checker.py rows.jsonl out_metrics.json [model]
    import sys
    rows = [json.loads(x) for x in open(sys.argv[1])]
    m = summarize(rows)
    if len(sys.argv) > 3:
        m = {"model": sys.argv[3], **m}
    old = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and __import__("os").path.exists(sys.argv[2]) else {}
    m.setdefault("model", old.get("model"))
    m["gen_seconds"] = old.get("gen_seconds")
    json.dump(m, open(sys.argv[2], "w"), indent=2)
    print(json.dumps({k: m[k] for k in ("accuracy", "mean_output_tokens")}), {k: round(v["accuracy"], 3) for k, v in m["per_category"].items()})
