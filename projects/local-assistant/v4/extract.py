"""JSON and message-text helpers. GLM thinking parts are dropped."""
from __future__ import annotations

import json
import re
from typing import Any


def message_text(content: Any) -> str:
    """Flatten OpenAI/Mistral message content; drop thinking/reasoning parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                typ = (p.get("type") or "text").lower()
                if typ in {"thinking", "reasoning", "thought"}:
                    continue
                if typ in {"text", "output_text", "input_text"}:
                    parts.append(p.get("text") or p.get("content") or "")
        return "\n".join(parts)
    return str(content)


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.S)
    return text.strip()


def extract_json(text: str):
    text = strip_think(text or "")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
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


def py_lit(v):
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(py_lit(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{py_lit(k)}: {py_lit(val)}" for k, val in v.items()) + "}"
    raise TypeError(type(v))


def calls_to_ast(calls: list[dict]) -> str:
    parts = []
    for c in calls:
        args = ", ".join(f"{k}={py_lit(v)}" for k, v in (c.get("arguments") or {}).items())
        parts.append(f"{c['name']}({args})")
    return "[" + ", ".join(parts) + "]"


def calls_to_xml(calls: list[dict]) -> str:
    chunks = ["<tool_call>"]
    for c in calls:
        chunks.append(f"<function={c['name']}>")
        for k, v in (c.get("arguments") or {}).items():
            if isinstance(v, (dict, list)):
                inner = json.dumps(v, ensure_ascii=False)
            elif isinstance(v, bool):
                inner = "true" if v else "false"
            elif v is None:
                inner = "null"
            else:
                inner = str(v)
            chunks.append(f"<parameter={k}>{inner}</parameter>")
        chunks.append("</function>")
    chunks.append("</tool_call>")
    return "".join(chunks)


def ast_ok(calls: list[dict]) -> bool:
    import ast
    try:
        tree = ast.parse(calls_to_ast(calls), mode="eval")
    except (SyntaxError, TypeError, ValueError):
        return False
    return tree is not None
