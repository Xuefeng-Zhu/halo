"""Policy lint + format gate (XML / schema / AST round-trip)."""
from __future__ import annotations

import ast
import json
import re
from typing import Any

from extract import ast_ok, calls_to_ast, calls_to_xml

CJK = re.compile(r"[\u4e00-\u9fff]")
Q = re.compile(r"[?？]|吗|确认|是否|confirm|go ahead|shall i|should i", re.I)


def schema_of(tools: list[dict], name: str) -> dict | None:
    for t in tools:
        fn = t["function"] if "function" in t else t
        if fn.get("name") == name:
            return fn.get("parameters") or {}
    return None


def check_call(tools: list[dict], call: dict, users: list[str]) -> str:
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict) or not call.get("name"):
        return "bad_call"
    sch = schema_of(tools, call["name"])
    if sch is None:
        return "tool_not_offered"
    props, req, args = sch.get("properties") or {}, sch.get("required") or [], call["arguments"]
    if any(k not in args or args[k] in (None, "", []) for k in req):
        return "missing_required"
    if any(k not in props for k in args):
        return "unknown_param"
    text = re.sub(r"[\W_]+", "", " ".join(users).lower())
    for k, v in args.items():
        p = props[k]
        t = p.get("type")
        if t in ("number", "integer") and (isinstance(v, bool) or not isinstance(v, (int, float))):
            return "type_number"
        if t == "integer" and isinstance(v, float) and not v.is_integer():
            return "type_integer"
        if t == "boolean" and not isinstance(v, bool):
            return "type_bool"
        if t == "string" and not isinstance(v, str):
            return "type_string"
        if t == "array" and not isinstance(v, list):
            return "type_array"
        if t == "object" and not isinstance(v, dict):
            return "type_object"
        if "enum" in p and v not in p["enum"]:
            return "enum"
        if t == "integer" and isinstance(v, int) and not isinstance(v, bool):
            lo, hi = p.get("minimum"), p.get("maximum")
            if lo is not None and v < lo:
                return "range"
            if hi is not None and v > hi:
                return "range"
        if re.search(r"(^|_)ids?$", k):
            vals = v if isinstance(v, list) else [v]
            if any(re.sub(r"[\W_]+", "", str(x).lower()) not in text for x in vals):
                return "invented_id"
        if isinstance(v, str) and k.endswith("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            return "date_format"
        if isinstance(v, str) and k.endswith(("datetime", "start_time")) is False and k.endswith("datetime"):
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?", v):
                return "datetime_format"
    return ""


def format_gate(calls: list[dict], tools: list[dict] | None = None, users: list[str] | None = None) -> str:
    if not calls:
        return "no_calls"
    for c in calls:
        if tools is not None:
            e = check_call(tools, c, users or [])
            if e:
                return e
        args = c.get("arguments") or {}
        try:
            json.dumps(args)
        except (TypeError, ValueError):
            return "json_not_serializable"
        # leading-zero integers as Python ints are fine; reject stringy 0-prefixed ints in values we would dump bare
        def bad_zero(v):
            if isinstance(v, str) and re.fullmatch(r"0[0-9]+", v) and "id" not in "":
                return False  # ids may be strings; we never emit bare leading-zero ints
            if isinstance(v, list):
                return any(bad_zero(x) for x in v)
            if isinstance(v, dict):
                return any(bad_zero(x) for x in v.values())
            return False
    try:
        xml = calls_to_xml(calls)
        if xml.count("<function=") != xml.count("</function>"):
            return "unbalanced_function"
        if xml.count("<parameter=") != xml.count("</parameter>"):
            return "unbalanced_parameter"
        if xml.count("<tool_call>") != xml.count("</tool_call>"):
            return "unbalanced_tool_call"
        if not ast_ok(calls):
            return "ast_decode_fail"
        ast.parse(calls_to_ast(calls), mode="eval")
    except (SyntaxError, TypeError, ValueError):
        return "ast_decode_fail"
    return ""


def lang_ok(text: str, lang: str) -> str:
    if lang in ("zh", "mix") and not CJK.search(text or ""):
        return "lang_not_zh"
    if lang == "en" and CJK.search(text or ""):
        return "lang_not_en"
    return ""


def short_text_ok(text: str, limit: int, need_q: bool = False) -> str:
    if not isinstance(text, str) or not text.strip():
        return "empty_text"
    if len(text) > limit:
        return "text_too_long"
    if "tool_call" in text or "<function" in text:
        return "text_has_call_markup"
    if need_q and not Q.search(text):
        return "missing_question"
    return ""
