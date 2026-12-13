#!/usr/bin/env python3
"""BFCL v4 AST (non-live) evaluation of Mistral API models.

Reuses the data, OpenAI-style tool conversion, Qwen/XML tool-call parser
(schema-typed: string parameters stay strings), and official bfcl-eval AST /
irrelevance checker from ``projects/ft-hf-efficient/eval_tools_modal.py``.
Generation calls the Mistral OpenAI-compatible Chat Completions API
(https://api.mistral.ai/v1) instead of vLLM. The key is read from
``MISTRAL_API_KEY`` and is never printed.

Two generation modes (report them separately):

* ``text`` — tools are placed in the prompt; the model must emit the same
  ``<tool_call>`` XML our open models produce via their chat template.
  This is the apples-to-apples comparison.
* ``native`` — tools are passed with the ``tools`` parameter (Mistral
  function calling). Structured ``tool_calls`` are converted to the same
  ``[{name: args}, ...]`` AST the checker expects.

Temperature is 0 (greedy). ``max_tokens`` defaults to 1024, matching the
harness. Mistral Large 4 cannot disable reasoning; we set
``reasoning_effort=low`` (the minimum). Mistral Small 4 is run with
``reasoning_effort=none`` so it matches our thinking-off open-model runs.

Do not use this script on the OOD set (Mistral generated half of it).

Example::

    /tmp/bfcl-venv/bin/python eval_bfcl_mistral.py --limit 3 --models ministral-3b-latest
    /tmp/bfcl-venv/bin/python eval_bfcl_mistral.py --modes text,native
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Helpers copied from projects/ft-hf-efficient/eval_tools_modal.py so this
# script does not import Modal. Keep in sync with that file (schema-typed
# parser, convert_to_tool / fallback, category prefix matching).
# ---------------------------------------------------------------------------

CATEGORIES = [
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
]
MAX_NEW_TOKENS = 1024

_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_FUNC_OPEN = re.compile(r"<function=([^>\s]+)\s*>", re.IGNORECASE)
_PARAM = re.compile(r"<parameter=([^>\s]+)\s*>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE)
_GEMMA_CALL = re.compile(r"<\|tool_call>\s*call:([^\s{]+)\s*(\{.*?\})\s*<tool_call\|>", re.DOTALL)


def category_from_id(eid: str) -> str:
    """Map a BFCL id such as parallel_multiple_3 to its category.

    Longest-prefix first: otherwise ``parallel_multiple_*`` matches ``parallel``
    and ``simple_javascript_*`` matches ``simple_java``.
    """
    for known in sorted(CATEGORIES, key=len, reverse=True):
        if eid == known or eid.startswith(known + "_"):
            return known
    return eid.rsplit("_", 1)[0]


def _parse_value(raw: str):
    s = raw.strip()
    if s == "":
        return s
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        import ast

        return ast.literal_eval(s)
    except Exception:
        return s


def _gemma_args(body: str) -> dict:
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


def _param_types(tools: list[dict] | None) -> dict:
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = ((fn.get("parameters") or {}).get("properties") or {})
        out[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items()}
    return out


def _typed_value(raw: str, typ):
    """Convert an XML parameter value the way vLLM's qwen3_coder parser does.

    A ``string`` parameter keeps its text (so Java/JS literals like ``true``
    or ``50`` stay strings).
    """
    if typ == "string":
        return raw.strip()
    return _parse_value(raw)


def parse_qwen_tool_calls(text: str, tools: list[dict] | None = None) -> list[dict]:
    """Parse Qwen native tool calls into BFCL AST format: [{name: args}, ...].

    With ``tools``, parameter values are typed by the declared schema
    (string params stay strings).
    """
    if "<|tool_call>" in text:
        return parse_gemma_tool_calls(text)
    types = _param_types(tools)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = _TOOL_BLOCK.findall(text)
    if not blocks and "<function=" in text:
        blocks = [text]
    calls: list[dict] = []
    for block in blocks:
        starts = list(_FUNC_OPEN.finditer(block))
        if not starts:
            continue
        for i, m in enumerate(starts):
            name = m.group(1).strip()
            end = starts[i + 1].start() if i + 1 < len(starts) else len(block)
            body = block[m.end() : end]
            body = re.sub(r"</function>\s*$", "", body, flags=re.IGNORECASE)
            ptypes = types.get(name, {})
            args = {k: _typed_value(v, ptypes.get(k)) for k, v in _PARAM.findall(body)}
            calls.append({name: args})
    return calls


def _tools_openai(functions: list[dict]) -> list[dict]:
    """Map BFCL function docs to OpenAI tools, using official convert_to_tool when possible."""
    try:
        from bfcl_eval.constants.enums import ModelStyle
        from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
        from bfcl_eval.model_handler.utils import convert_to_tool

        converted = convert_to_tool(functions, GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
    except Exception:
        import copy
        import re as _re

        def _cast(props):
            mapping = {"float": "number", "dict": "object", "tuple": "array", "any": "string"}
            for v in props.values():
                typ = v.get("type", "string")
                if typ in mapping:
                    if typ == "float":
                        v["description"] = (v.get("description") or "") + " This is a float type value."
                    v["type"] = mapping[typ]
                if v.get("type") == "object" and "properties" in v:
                    _cast(v["properties"])
                if v.get("type") == "array" and isinstance(v.get("items"), dict) and "type" in v["items"]:
                    v["items"]["type"] = mapping.get(v["items"]["type"], v["items"]["type"])
            return props

        converted = []
        for item in copy.deepcopy(functions):
            item["name"] = _re.sub(r"\.", "_", item["name"])
            params = item.setdefault("parameters", {"type": "object", "properties": {}})
            params["type"] = "object"
            if "properties" in params:
                _cast(params["properties"])
            converted.append(item)
    tools = []
    for fn in converted:
        fn = fn.get("function", fn) if fn.get("type") == "function" else fn
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": fn["name"],
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                },
            }
        )
    return tools



def json_default(o):
    """Make tool-call payloads JSON-serializable (ast.literal_eval can yield sets)."""
    if isinstance(o, set):
        return list(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


_OPENAPI_TYPES = {
    "float": "number",
    "double": "number",
    "dict": "object",
    "tuple": "array",
    "any": "string",
    "int": "integer",
    "integer": "integer",
    "bool": "boolean",
    "boolean": "boolean",
    "number": "number",
    "string": "string",
    "object": "object",
    "array": "array",
    "null": "null",
}


def sanitize_tools_schema(tools: list[dict]) -> list[dict]:
    """Coerce Gorilla/BFCL types (e.g. float) to JSON Schema so native APIs accept them."""

    def _fix(obj, parent_key=None):
        if isinstance(obj, list):
            return [_fix(x) for x in obj]
        if not isinstance(obj, dict):
            return obj
        out = {}
        for k, v in obj.items():
            if k == "type" and isinstance(v, str) and v in _OPENAPI_TYPES:
                out[k] = _OPENAPI_TYPES[v]
            elif k == "type" and isinstance(v, list):
                out[k] = [_OPENAPI_TYPES.get(t, t) if isinstance(t, str) else t for t in v]
            else:
                out[k] = _fix(v, k)
        return out

    return _fix(tools)


def _messages(entry: dict) -> list[dict]:

    q = entry.get("question") or []
    turn = q[0] if q and isinstance(q[0], list) else q
    msgs = []
    for m in turn:
        if isinstance(m, dict) and m.get("content") is not None:
            msgs.append({"role": m.get("role") or "user", "content": m["content"]})
    if not msgs:
        msgs = [{"role": "user", "content": str(q)}]
    return msgs


# ---------------------------------------------------------------------------
# bfcl-eval import (stub optional vendor deps; fake model_config so we do not
# import every API handler / tree-sitter parser).
# ---------------------------------------------------------------------------

def _stub_module(name: str):
    if name in sys.modules:
        return sys.modules[name]
    parts = name.split(".")
    for i in range(1, len(parts)):
        pkg = ".".join(parts[:i])
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []
            sys.modules[pkg] = m
    m = types.ModuleType(name)
    m.__path__ = []

    def _getattr(attr: str):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        val = type(attr, (), {}) if attr[:1].isupper() else (lambda *a, **k: None)
        setattr(m, attr, val)
        return val

    m.__getattr__ = _getattr  # type: ignore[method-assign]
    sys.modules[name] = m
    if "." in name:
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, m)
    return m


def setup_bfcl(project_root: str = "/tmp/bfcl"):
    os.makedirs(project_root, exist_ok=True)
    os.environ.setdefault("BFCL_PROJECT_ROOT", project_root)

    def _load_utils():
        for _ in range(40):
            try:
                from bfcl_eval.utils import (
                    is_empty_output,
                    is_function_calling_format_output,
                    load_dataset_entry,
                    load_ground_truth_entry,
                )

                return (
                    load_dataset_entry,
                    load_ground_truth_entry,
                    is_empty_output,
                    is_function_calling_format_output,
                )
            except ModuleNotFoundError as exc:
                missing = exc.name
                if not missing or str(missing).startswith("bfcl_eval"):
                    raise
                _stub_module(missing)
        raise RuntimeError("could not import bfcl_eval.utils")

    utils = _load_utils()

    import bfcl_eval.constants as constants_pkg

    if "bfcl_eval.constants.model_config" not in sys.modules or not hasattr(
        sys.modules.get("bfcl_eval.constants.model_config"), "MODEL_CONFIG_MAPPING"
    ):
        mc = types.ModuleType("bfcl_eval.constants.model_config")
        mc.MODEL_CONFIG_MAPPING = {}
        sys.modules["bfcl_eval.constants.model_config"] = mc
        constants_pkg.model_config = mc

    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    return utils + (ast_checker, Language)


def _ensure_score_model(name: str) -> str:
    from types import SimpleNamespace

    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING

    key = name.replace("_", "/")
    if key not in MODEL_CONFIG_MAPPING:
        MODEL_CONFIG_MAPPING[key] = SimpleNamespace(underscore_to_dot=True)
    return name


def score_payload(payload: dict, *, utils) -> dict:
    """Mirror eval_tools_modal.score (local, no Modal)."""
    (
        load_dataset_entry,
        load_ground_truth_entry,
        is_empty_output,
        is_function_calling_format_output,
        ast_checker,
        Language,
    ) = utils

    model = payload["model"]
    score_as = _ensure_score_model("gpt-4o-2024-11-20-FC")
    rows = payload["rows"]
    for r in rows:
        r["category"] = category_from_id(str(r["id"]))
    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    categories = {}
    detailed = []
    for cat, cat_rows in by_cat.items():
        prompts = {
            e["id"]: e
            for e in load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
        }
        gts = {}
        if cat != "irrelevance":
            for g in load_ground_truth_entry(cat):
                gts[g["id"]] = g["ground_truth"]
        if "java" in cat and "script" not in cat:
            language = Language.JAVA
        elif "javascript" in cat:
            language = Language.JAVASCRIPT
        else:
            language = Language.PYTHON

        correct = 0
        ntok, trunc, leaked = [], 0, 0
        for r in cat_rows:
            ntok.append(r["tokens"])
            trunc += bool(r["truncated"])
            leaked += bool(r.get("thinking_leaked"))
            err = None
            ok = False
            calls = r.get("calls") or []
            if cat == "irrelevance":
                try:
                    ok = (not is_function_calling_format_output(calls)) or is_empty_output(calls)
                except Exception:
                    ok = not bool(calls)
                if not ok:
                    err = "irrelevance_error:decoder_success"
            else:
                prompt = prompts.get(r["id"])
                gt = gts.get(r["id"])
                if prompt is None or gt is None:
                    err = "missing_entry"
                elif not is_function_calling_format_output(calls):
                    err = "ast_decoder:decoder_wrong_output_format"
                else:
                    try:
                        result = ast_checker(
                            prompt["function"],
                            calls,
                            gt,
                            language,
                            cat,
                            score_as,
                        )
                        ok = bool(result.get("valid"))
                        if not ok:
                            err = result.get("error_type") or str(result.get("error"))
                    except Exception as exc:  # noqa: BLE001
                        err = f"checker_exception: {type(exc).__name__}: {exc}"
            correct += ok
            detailed.append(
                {
                    "id": r["id"],
                    "category": cat,
                    "correct": ok,
                    "error": err,
                    "tokens": r["tokens"],
                    "truncated": r["truncated"],
                    "thinking_leaked": bool(r.get("thinking_leaked")),
                    "calls": calls,
                    "text": r.get("text") or "",
                }
            )
        n = len(cat_rows)
        categories[cat] = {
            "accuracy": correct / n if n else None,
            "correct": correct,
            "n": n,
            "mean_tokens": (sum(ntok) / n) if n else None,
            "tokens_per_correct": (sum(ntok) / correct) if correct else None,
            "truncated_frac": trunc / n if n else None,
            "thinking_leaked_frac": leaked / n if n else None,
        }

    simple_parts = [
        categories[c] for c in ("simple_python", "simple_java", "simple_javascript") if c in categories
    ]
    if simple_parts:
        n = sum(p["n"] for p in simple_parts)
        c = sum(p["correct"] for p in simple_parts)
        tok = sum(p["mean_tokens"] * p["n"] for p in simple_parts)
        categories["simple"] = {
            "accuracy": c / n if n else None,
            "correct": c,
            "n": n,
            "mean_tokens": tok / n if n else None,
            "note": "micro-average of simple_python + simple_java + simple_javascript",
        }

    n_all = len(rows)
    c_all = sum(1 for d in detailed if d["correct"])
    metrics = {
        "model": model,
        "scoring_model_name_for_underscore_to_dot": score_as,
        "bfcl_categories": sorted(by_cat),
        "enable_thinking": payload.get("enable_thinking"),
        "max_new_tokens": payload.get("max_new_tokens"),
        "decoding": payload.get("decoding"),
        "n": n_all,
        "overall_accuracy": c_all / n_all if n_all else None,
        "mean_tokens": (sum(r["tokens"] for r in rows) / n_all) if n_all else None,
        "gen_seconds": payload.get("gen_seconds"),
        "load_seconds": payload.get("load_seconds"),
        "categories": categories,
    }
    extra = payload.get("extra") or {}
    metrics.update(extra)
    return {"metrics": metrics, "detailed": detailed}


# ---------------------------------------------------------------------------
# Prompt format (text tool-call) and response parsing
# ---------------------------------------------------------------------------

TEXT_SYSTEM = """You are a function-calling assistant. You may call one or more of the tools below when they are needed to solve the user's request. If no tool is appropriate, reply in plain language and do not emit a tool call.

When you call a tool, emit one or more calls in this exact XML format and nothing else (no markdown fences, no commentary):

<tool_call>
<function=example_function_name>
<parameter=example_arg_name>example_arg_value</parameter>
</function>
</tool_call>

To call several tools, put multiple <function=...> blocks inside one <tool_call>, or emit several <tool_call> blocks. Write parameter values as raw text. For arrays, objects, numbers, and booleans that the schema declares as those types, use JSON (for example [1, 2] or {"a": 1}). If a parameter is declared as a string — including Java or JavaScript literals such as true, 50, or new ArrayList<>() — write the literal text and do not wrap it in JSON quotes or convert its type.

The available tools are listed as OpenAI-style function schemas:
"""

NATIVE_SYSTEM = (
    "Use a tool when it can solve the user's request. "
    "If no tool is appropriate, reply in plain language and do not call a tool. "
    "You may call several tools in one turn when the user asks for independent things."
)


def text_messages(entry: dict, tools: list[dict]) -> list[dict]:
    system = TEXT_SYSTEM + json.dumps(tools, ensure_ascii=False)
    return [{"role": "system", "content": system}, *_messages(entry)]


def native_messages(entry: dict) -> list[dict]:
    return [{"role": "system", "content": NATIVE_SYSTEM}, *_messages(entry)]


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


def parse_native_tool_calls(tool_calls: list | None) -> list[dict]:
    calls = []
    for tc in tool_calls or []:
        fn = tc.get("function", tc) if isinstance(tc, dict) else getattr(tc, "function", tc)
        if isinstance(fn, dict):
            name = fn.get("name")
            args = fn.get("arguments")
        else:
            name = getattr(fn, "name", None)
            args = getattr(fn, "arguments", None)
        if isinstance(args, str):
            try:
                args = json.loads(args) if args else {}
            except Exception:
                args = _parse_value(args)
        if name:
            calls.append({name: args if isinstance(args, dict) else {}})
    return calls


_TOOL_CALLS_MARK = re.compile(
    r"\[TOOL_CALLS\]\s*(\[.*\])",
    re.DOTALL | re.IGNORECASE,
)
_JSON_CALL = re.compile(
    r"\{[^{}]*\"name\"\s*:\s*\"([^\"]+)\"[^{}]*\"arguments\"\s*:\s*(\{.*?\})[^{}]*\}",
    re.DOTALL,
)


def parse_fallback_tool_calls(text: str) -> list[dict]:
    """Best-effort parse of Mistral [TOOL_CALLS] or JSON tool-call text.

    Used only when the Qwen/XML parser finds nothing, so we do not inflate
    irrelevance scores by missing a real call, and do not miss well-formed
    native-style dumps in text mode.
    """
    if not text:
        return []
    m = _TOOL_CALLS_MARK.search(text)
    blob = m.group(1) if m else None
    if blob:
        try:
            data = json.loads(blob)
            out = []
            for item in data if isinstance(data, list) else [data]:
                if not isinstance(item, dict):
                    continue
                name = item.get("name") or (item.get("function") or {}).get("name")
                args = item.get("arguments") or item.get("parameters") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = _parse_value(args)
                if name:
                    out.append({name: args if isinstance(args, dict) else {}})
            if out:
                return out
        except Exception:
            pass
    out = []
    for m in _JSON_CALL.finditer(text):
        name = m.group(1)
        try:
            args = json.loads(m.group(2))
        except Exception:
            args = _parse_value(m.group(2))
        out.append({name: args if isinstance(args, dict) else {}})
    return out


def parse_text_calls(text: str, tools: list[dict]) -> list[dict]:
    calls = parse_qwen_tool_calls(text, tools)
    if calls:
        return calls
    return parse_fallback_tool_calls(text)


# ---------------------------------------------------------------------------
# API client, prices, rate limits
# ---------------------------------------------------------------------------

API_BASE = "https://api.mistral.ai/v1"
OPENAI_API_BASE = "https://api.openai.com/v1"
PROVIDERS = {
    "mistral": {"base": API_BASE, "key_env": "MISTRAL_API_KEY", "chat_path": "/chat/completions"},
    "openai": {"base": OPENAI_API_BASE, "key_env": "OPENAI_API_KEY", "chat_path": "/chat/completions", "responses_path": "/responses"},
}
# Official list prices, USD / million tokens, as of 2026-12-01.
# Source: https://docs.mistral.ai/inference/pricing
# Input, output, cached input (if advertised).
PRICES: dict[str, tuple[float, float, float]] = {
    # mistral-large-latest -> Mistral Large 4
    "mistral-large-latest": (0.70, 2.10, 0.07),
    "mistral-large-4": (0.70, 2.10, 0.07),
    "mistral-large-4-0": (0.70, 2.10, 0.07),
    "mistral-large-2512": (0.70, 2.10, 0.07),
    # Mistral Small 4
    "mistral-small-latest": (0.15, 0.60, 0.015),
    "mistral-small-2603": (0.15, 0.60, 0.015),
    # Ministral 3 (Tinystral) — on-device class
    "ministral-14b-latest": (0.20, 0.20, 0.02),
    "ministral-14b-2512": (0.20, 0.20, 0.02),
    "ministral-8b-latest": (0.15, 0.15, 0.015),
    "ministral-8b-2512": (0.15, 0.15, 0.015),
    "ministral-3b-latest": (0.10, 0.10, 0.01),
    "ministral-3b-2512": (0.10, 0.10, 0.01),
    # OpenAI GPT-6.2 Sol (https://developers.openai.com/api/docs/pricing, 2026-12-01)
    # tuple is (input, output, cached_input, cache_write_30m)
    "gpt-6.2-sol": (2.00, 10.00, 0.10, 2.50),
    # There is no gpt-6.2-luna / gpt-6.2-terra. Current IDs on the OpenAI key:
    # GPT-6 Luna (https://developers.openai.com/api/docs/models/all) and GPT-6.1 Terra.
    # Prices: https://developers.openai.com/api/docs/changelog (2026-09-22 Luna)
    # and help.openai.com model release notes (2026-10-26 Terra).
    "gpt-6-luna": (0.10, 0.50, 0.01, 0.125),
    "gpt-6.1-terra": (1.00, 5.00, 0.05, 1.25),
}

DEFAULT_MODELS = [
    "mistral-large-latest",
    "mistral-small-latest",
    "ministral-14b-latest",
    "ministral-8b-latest",
    "ministral-3b-latest",
]

# Large 4 always reasons; "low" is the minimum accepted effort.
# Small 4 supports "none". Ministral 3 is not a reasoning model.
REASONING_EFFORT = {
    "mistral-large-latest": "low",
    "mistral-large-4": "low",
    "mistral-large-4-0": "low",
    "mistral-large-2512": "low",
    "mistral-small-latest": "none",
    "mistral-small-2603": "none",
    # GPT-6.2 Sol rejects reasoning_effort=none; "low" is the minimum.
    "gpt-6.2-sol": "low",
    # Luna and Terra accept none (matches our thinking-off eval).
    "gpt-6-luna": "none",
    "gpt-6.1-terra": "none",
}

# GPT-6.2 Sol/Astra reject temperature (only the default 1 is allowed).
# Luna and Terra accept temperature=0.
NO_TEMPERATURE_MODELS = {
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.2-sol-healthcare",
    "gpt-6.2-astra-healthcare",
}


def price_of(model: str) -> tuple[float, ...]:
    if model in PRICES:
        return PRICES[model]
    # Unknown model: conservative Large-4 rates so the cap still binds.
    return (0.70, 2.10, 0.07, 0.0)


def cost_of(model: str, prompt: int, completion: int, cached: int = 0, cache_write: int = 0) -> float:
    prices = price_of(model)
    pin, pout, pcache = prices[0], prices[1], prices[2]
    pwrite = prices[3] if len(prices) > 3 else 0.0
    uncached = max(prompt - cached, 0)
    return (uncached * pin + cached * pcache + cache_write * pwrite + completion * pout) / 1_000_000


class Budget:
    def __init__(self, cap_usd: float):
        self.cap = cap_usd
        self.spent = 0.0
        self.prompt = 0
        self.completion = 0
        self.cached = 0
        self.reasoning = 0
        self.by_model: dict[str, dict[str, float]] = defaultdict(
            lambda: {"usd": 0.0, "prompt": 0, "completion": 0, "cached": 0, "reasoning": 0, "requests": 0}
        )
        self._lock = asyncio.Lock()
        self.stopped = False

    def remaining(self) -> float:
        return self.cap - self.spent

    async def add(self, model: str, usage: dict | None) -> float:
        usage = usage or {}
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        details_p = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        details_c = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        cached = int(details_p.get("cached_tokens") or 0)
        cache_write = int(details_p.get("cache_write_tokens") or 0)
        reasoning = int(details_c.get("reasoning_tokens") or 0)
        usd = cost_of(model, prompt, completion, cached, cache_write)
        async with self._lock:
            self.spent += usd
            self.prompt += prompt
            self.completion += completion
            self.cached += cached
            self.reasoning += reasoning
            row = self.by_model[model]
            row["usd"] += usd
            row["prompt"] += prompt
            row["completion"] += completion
            row["cached"] += cached
            row["reasoning"] += reasoning
            row["cache_write"] = row.get("cache_write", 0) + cache_write
            row["requests"] += 1
            if self.spent >= self.cap:
                self.stopped = True
        return usd

    def snapshot(self) -> dict:
        return {
            "cap_usd": self.cap,
            "spent_usd": round(self.spent, 6),
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "cached_tokens": self.cached,
            "reasoning_tokens": self.reasoning,
            "by_model": {k: {ik: (round(iv, 6) if isinstance(iv, float) else iv) for ik, iv in v.items()} for k, v in self.by_model.items()},
            "prices_usd_per_mtok": {
                k: {
                    "input": v[0],
                    "output": v[1],
                    "cached_input": v[2],
                    **({"cache_write_30m": v[3]} if len(v) > 3 else {}),
                }
                for k, v in PRICES.items()
            },
            "price_source": "https://docs.mistral.ai/inference/pricing (2026-12-01)",
        }


class BudgetExceeded(RuntimeError):
    pass



def flatten_tools_for_responses(tools: list[dict] | None) -> list[dict]:
    """Chat-completions tools -> Responses API function tools."""
    out = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else t
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not name:
            continue
        out.append(
            {
                "type": "function",
                "name": name,
                "description": fn.get("description") or "",
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


def normalize_usage(usage: dict | None) -> dict:
    usage = usage or {}
    details_p = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    details_c = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        "prompt_tokens_details": details_p,
        "completion_tokens_details": details_c,
    }


def normalize_response(data: dict) -> dict:
    """Map OpenAI Responses API payloads onto a chat-completions-shaped object."""
    if data.get("choices"):
        data = dict(data)
        data["usage"] = normalize_usage(data.get("usage"))
        return data
    calls = []
    texts = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        typ = item.get("type")
        if typ == "function_call":
            calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )
        elif typ == "message":
            for c in item.get("content") or []:
                if isinstance(c, str):
                    texts.append(c)
                elif isinstance(c, dict) and c.get("type") in {"output_text", "text"}:
                    texts.append(c.get("text") or "")
        elif typ in {"output_text", "text"}:
            texts.append(item.get("text") or "")
    status = data.get("status") or ""
    if data.get("incomplete_details") or status == "incomplete":
        finish = "length"
    elif calls:
        finish = "tool_calls"
    else:
        finish = "stop"
    return {
        "model": data.get("model"),
        "choices": [
            {
                "finish_reason": finish,
                "message": {
                    "role": "assistant",
                    "content": "\n".join(texts),
                    "tool_calls": calls or None,
                },
            }
        ],
        "usage": normalize_usage(data.get("usage")),
    }


def build_request(
    *,
    provider: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    mode: str,
    max_tokens: int,
    drop_reasoning: bool,
    drop_temperature: bool = False,
) -> tuple[str, dict]:
    """Return (url, json body) for one chat/responses call. Never includes the API key."""
    cfg = PROVIDERS[provider]
    base = cfg["base"].rstrip("/")
    effort = None if drop_reasoning else REASONING_EFFORT.get(model)
    allow_temp = (model not in NO_TEMPERATURE_MODELS) and not drop_temperature
    if provider == "openai" and mode == "native":
        url = base + cfg["responses_path"]
        system = ""
        rest = []
        for m in messages:
            if m.get("role") == "system" and not system:
                system = m.get("content") or ""
            else:
                rest.append(m)
        body: dict[str, Any] = {
            "model": model,
            "input": rest if rest else "",
            "max_output_tokens": max_tokens,
            "tools": flatten_tools_for_responses(tools),
            "tool_choice": "auto",
            "parallel_tool_calls": True,
        }
        if system:
            body["instructions"] = system
        if effort is not None:
            body["reasoning"] = {"effort": effort}
        if allow_temp:
            body["temperature"] = 0
        return url, body

    url = base + cfg["chat_path"]
    body = {"model": model, "messages": messages}
    if provider == "openai":
        body["max_completion_tokens"] = max_tokens
        if allow_temp:
            body["temperature"] = 0
        if effort is not None:
            body["reasoning_effort"] = effort
    else:
        body["temperature"] = 0
        body["max_tokens"] = max_tokens
        if effort is not None:
            body["reasoning_effort"] = effort
        if mode == "native":
            body["tools"] = tools or []
            body["tool_choice"] = "auto"
            body["parallel_tool_calls"] = True
    return url, body


async def chat_completion(
    client: httpx.AsyncClient,
    *,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    mode: str,
    max_tokens: int,
    budget: Budget,
    provider: str = "mistral",
    key_env: str = "MISTRAL_API_KEY",
    timeout: float = 90.0,
) -> dict:
    if budget.stopped or budget.remaining() <= 0:
        raise BudgetExceeded(f"budget cap ${budget.cap:.2f} reached")

    key = os.environ.get(key_env) or ""
    if not key:
        raise RuntimeError(f"{key_env} is not set")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    delay = 1.0
    last_err = None
    drop_reasoning = False
    drop_temperature = False
    for attempt in range(12):
        if budget.stopped:
            raise BudgetExceeded(f"budget cap ${budget.cap:.2f} reached")
        url, send = build_request(
            provider=provider,
            model=model,
            messages=messages,
            tools=tools,
            mode=mode,
            max_tokens=max_tokens,
            drop_reasoning=drop_reasoning,
            drop_temperature=drop_temperature,
        )
        try:
            r = await client.post(url, json=send, headers=headers, timeout=timeout)
        except httpx.HTTPError as exc:
            last_err = f"transport: {type(exc).__name__}"
            await asyncio.sleep(delay)
            delay = min(delay * 2, 45)
            continue

        if r.status_code == 200:
            data = normalize_response(r.json())
            await budget.add(model, data.get("usage") or {})
            return data

        # Never include request headers (they hold the key) in errors.
        try:
            err_body = r.json()
            err_obj = err_body.get("error") if isinstance(err_body, dict) else err_body
            if isinstance(err_obj, dict):
                err_msg = str(err_obj.get("message") or err_obj)[:400]
            else:
                err_msg = str(err_body.get("message") or err_body)[:400]
        except Exception:
            err_msg = (r.text or "")[:400]

        if r.status_code in (400, 422) and "reasoning" in err_msg.lower() and not drop_reasoning:
            drop_reasoning = True
            last_err = f"HTTP {r.status_code}: {err_msg}"
            continue
        if r.status_code in (400, 422) and "temperature" in err_msg.lower() and not drop_temperature:
            drop_temperature = True
            last_err = f"HTTP {r.status_code}: {err_msg}"
            continue

        if r.status_code in (429, 500, 502, 503, 504):
            retry_after = r.headers.get("Retry-After")
            try:
                wait = float(retry_after) if retry_after else delay
            except ValueError:
                wait = delay
            last_err = f"HTTP {r.status_code}: {err_msg}"
            await asyncio.sleep(min(max(wait, delay), 90))
            delay = min(delay * 2, 60)
            continue

        raise RuntimeError(f"API HTTP {r.status_code}: {err_msg}")

    raise RuntimeError(f"API failed after retries: {last_err}")


def row_from_response(
    entry: dict,
    data: dict,
    *,
    tools: list[dict],
    mode: str,
    max_tokens: int,
) -> dict:
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = message_text(msg.get("content"))
    usage = data.get("usage") or {}
    completion = int(usage.get("completion_tokens") or 0)
    reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    finish = ch.get("finish_reason") or ""
    native_calls = parse_native_tool_calls(msg.get("tool_calls"))
    if mode == "native":
        calls = native_calls or parse_text_calls(text, tools)
        parsed_via = "native" if native_calls else ("text_fallback" if calls else "empty")
    else:
        calls = parse_text_calls(text, tools)
        # If the API still returned structured tool_calls in text mode, prefer them
        # only when XML/text parsing found nothing (should be rare).
        if not calls and native_calls:
            calls = native_calls
            parsed_via = "native_unexpected"
        else:
            parsed_via = "xml" if parse_qwen_tool_calls(text, tools) else ("fallback" if calls else "empty")
    return {
        "id": entry["id"],
        "category": category_from_id(str(entry["id"])),
        "calls": calls,
        "text": text,
        "tokens": completion,
        "content_tokens": max(completion - reasoning, 0),
        "reasoning_tokens": reasoning,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "truncated": finish == "length",
        "thinking_leaked": "<think>" in text or reasoning > 0,
        "finish_reason": finish,
        "parsed_via": parsed_via,
        "mode": mode,
        "api_model": data.get("model"),
    }


# ---------------------------------------------------------------------------
# Dataset + runner
# ---------------------------------------------------------------------------

def load_entries(utils, categories: list[str] | None, limit: int) -> list[dict]:
    load_dataset_entry = utils[0]
    cats = list(categories or CATEGORIES)
    entries = []
    for cat in cats:
        # Same default as eval_tools_modal.generate: language-specific type hints
        # are included in the prompt shown to the model.
        data = load_dataset_entry(cat)
        if limit:
            data = data[:limit]
        entries.extend(data)
        print(f"loaded {cat}: {len(data)}", flush=True)
    return entries


def jsonl_path(out_dir: Path, model: str, mode: str) -> Path:
    safe = model.replace("/", "_")
    return out_dir / f"{safe}__{mode}.jsonl"


def load_done_ids(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("id") and "calls" in rec:
                done.add(str(rec["id"]))
    return done


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


async def run_one_mode(
    *,
    client: httpx.AsyncClient,
    model: str,
    mode: str,
    entries: list[dict],
    tools_by_id: dict[str, list[dict]],
    out_dir: Path,
    budget: Budget,
    max_tokens: int,
    concurrency: int,
    provider: str = "mistral",
    key_env: str = "MISTRAL_API_KEY",
) -> list[dict]:
    path = jsonl_path(out_dir, model, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(path)
    pending = [e for e in entries if str(e["id"]) not in done]
    print(
        f"{model} {mode}: {len(done)} already saved, {len(pending)} to run, "
        f"spent=${budget.spent:.4f}",
        flush=True,
    )
    if not pending:
        return read_jsonl(path)

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    t0 = time.time()
    finished = 0

    async def one(entry: dict):
        nonlocal finished
        async with sem:
            tools = tools_by_id[entry["id"]]
            if mode == "text":
                messages = text_messages(entry, tools)
                api_tools = None
            else:
                messages = native_messages(entry)
                api_tools = sanitize_tools_schema(tools)
            data = await chat_completion(
                client,
                model=model,
                messages=messages,
                tools=api_tools,
                mode=mode,
                max_tokens=max_tokens,
                budget=budget,
                provider=provider,
                key_env=key_env,
            )
            row = row_from_response(entry, data, tools=tools, mode=mode, max_tokens=max_tokens)
            async with write_lock:
                with path.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False, default=json_default) + "\n")
            finished += 1
            if finished % 50 == 0 or finished == len(pending):
                print(
                    f"  {model} {mode}: {finished}/{len(pending)} "
                    f"({time.time()-t0:.0f}s) spent=${budget.spent:.4f}",
                    flush=True,
                )
            return row

    results = await asyncio.gather(*[one(e) for e in pending], return_exceptions=True)
    errors = [r for r in results if isinstance(r, Exception)]
    n_budget = sum(1 for e in errors if isinstance(e, BudgetExceeded))
    other = [e for e in errors if not isinstance(e, BudgetExceeded)]
    if other:
        # Show a few error types/messages; no headers, no keys.
        sample = "; ".join(f"{type(e).__name__}: {e}" for e in other[:5])
        print(f"  {model} {mode}: {len(other)} request errors, e.g. {sample}", flush=True)
        if len(other) > len(pending) * 0.2 and not any(not isinstance(r, Exception) for r in results):
            raise RuntimeError(f"too many API errors for {model} {mode}: {sample}")
    if n_budget:
        print(f"  {model} {mode}: stopped early, budget cap, {n_budget} unfinished", flush=True)
    return read_jsonl(path)


def pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100 * x:.2f}"


def tok(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:.1f}"


def format_table(all_metrics: list[dict], reference: list[dict]) -> str:
    cols = [
        "simple_python",
        "simple_java",
        "simple_javascript",
        "multiple",
        "parallel",
        "parallel_multiple",
        "irrelevance",
    ]
    lines = []
    header = (
        "| model | mode | overall | "
        + " | ".join(cols)
        + " | mean tok | mean content tok | n |"
    )
    lines.append(header)
    lines.append("|---|---|---|" + "|".join(["---"] * len(cols)) + "|---|---|---|")
    for m in reference + all_metrics:
        cats = m.get("categories") or {}
        name = m.get("display_name") or m.get("model")
        mode = m.get("mode") or "—"
        overall = pct(m.get("overall_accuracy"))
        cells = []
        for c in cols:
            cat = cats.get(c) or {}
            if not cat:
                cells.append("—")
            else:
                cells.append(f"{pct(cat.get('accuracy'))} ({tok(cat.get('mean_tokens'))})")
        mean_tok = tok(m.get("mean_tokens"))
        mean_content = tok(m.get("mean_content_tokens")) if m.get("mean_content_tokens") is not None else "—"
        n = m.get("n") or "—"
        lines.append(
            f"| {name} | {mode} | {overall} | " + " | ".join(cells) + f" | {mean_tok} | {mean_content} | {n} |"
        )
    return "\n".join(lines)


REFERENCE = [
    {
        "display_name": "Qwen3.5-4B base",
        "mode": "chat-template (vLLM)",
        "overall_accuracy": 0.8475,
        "mean_tokens": 119.7,
        "n": 1390,
        "categories": {
            "simple_python": {"accuracy": 0.890, "mean_tokens": 63},
            "simple_java": {"accuracy": 0.620, "mean_tokens": 62},
            "simple_javascript": {"accuracy": 0.560, "mean_tokens": 70},
            "multiple": {"accuracy": 0.935, "mean_tokens": 58},
            "parallel": {"accuracy": 0.745, "mean_tokens": 190},
            "parallel_multiple": {"accuracy": 0.880, "mean_tokens": 167},
            "irrelevance": {"accuracy": 0.917, "mean_tokens": 202},
        },
    },
    {
        "display_name": "Qwen3.5-4B SFT v1",
        "mode": "chat-template (vLLM)",
        "overall_accuracy": 0.9036,
        "mean_tokens": 79.6,
        "n": 1390,
        "categories": {
            "simple_python": {"accuracy": 0.965, "mean_tokens": 55},
            "simple_java": {"accuracy": 0.660, "mean_tokens": 58},
            "simple_javascript": {"accuracy": 0.780, "mean_tokens": 56},
            "multiple": {"accuracy": 0.965, "mean_tokens": 53},
            "parallel": {"accuracy": 0.930, "mean_tokens": 147},
            "parallel_multiple": {"accuracy": 0.915, "mean_tokens": 161},
            "irrelevance": {"accuracy": 0.846, "mean_tokens": 33},
        },
    },
    {
        "display_name": "Qwen3.5-4B SFT v2",
        "mode": "chat-template (vLLM)",
        "overall_accuracy": 0.9158,
        "mean_tokens": 78.1,
        "n": 1390,
        "categories": {
            "simple_python": {"accuracy": 0.960, "mean_tokens": 55},
            "simple_java": {"accuracy": 0.660, "mean_tokens": 59},
            "simple_javascript": {"accuracy": 0.800, "mean_tokens": 55},
            "multiple": {"accuracy": 0.965, "mean_tokens": 54},
            "parallel": {"accuracy": 0.935, "mean_tokens": 147},
            "parallel_multiple": {"accuracy": 0.920, "mean_tokens": 160},
            "irrelevance": {"accuracy": 0.912, "mean_tokens": 25},
        },
    },
    {
        "display_name": "Qwen3.5-9B",
        "mode": "chat-template (vLLM)",
        "overall_accuracy": 0.8734,
        "mean_tokens": None,
        "n": 1390,
        "categories": {},
    },
    {
        "display_name": "Qwen3.5-27B",
        "mode": "chat-template (vLLM)",
        "overall_accuracy": 0.9065,
        "mean_tokens": 107.3,
        "n": 1390,
        "categories": {},
    },
    {
        "display_name": "Gemma-4-E4B-it",
        "mode": "chat-template (vLLM)",
        "overall_accuracy": 0.8719,
        "mean_tokens": None,
        "n": 1390,
        "categories": {},
    },
]


def enrich_metrics(metrics: dict, rows: list[dict], model: str, mode: str, budget: Budget, gen_s: float) -> dict:
    n = len(rows)
    content = [r.get("content_tokens") for r in rows if r.get("content_tokens") is not None]
    reasoning = [r.get("reasoning_tokens") or 0 for r in rows]
    metrics["mode"] = mode
    metrics["display_name"] = model
    metrics["mean_content_tokens"] = (sum(content) / len(content)) if content else None
    metrics["mean_reasoning_tokens"] = (sum(reasoning) / n) if n else None
    metrics["gen_seconds"] = gen_s
    snap = budget.snapshot()
    metrics["cost"] = snap["by_model"].get(model, {})
    metrics["cost_total_so_far_usd"] = snap["spent_usd"]
    return metrics


async def async_main(args: argparse.Namespace) -> dict:
    provider = args.provider
    if provider not in PROVIDERS:
        raise SystemExit(f"unknown provider {provider}")
    if args.api_base:
        PROVIDERS[provider]["base"] = args.api_base.rstrip("/")
    key_env = args.api_key_env or PROVIDERS[provider]["key_env"]
    if not os.environ.get(key_env):
        raise SystemExit(f"{key_env} is not set")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    utils = setup_bfcl()
    entries = load_entries(utils, args.categories, args.limit)
    tools_by_id = {e["id"]: _tools_openai(e.get("function") or []) for e in entries}

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        if mode not in {"text", "native"}:
            raise SystemExit(f"unknown mode {mode!r}; use text and/or native")

    budget = Budget(args.budget)
    all_metrics = []
    t_all = time.time()

    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(limits=limits) as client:
        for mode in modes:
            for model in models:
                if budget.stopped:
                    print(f"skip {model} {mode}: budget cap", flush=True)
                    continue
                t0 = time.time()
                try:
                    rows = await run_one_mode(
                        client=client,
                        model=model,
                        mode=mode,
                        entries=entries,
                        tools_by_id=tools_by_id,
                        out_dir=out_dir,
                        budget=budget,
                        max_tokens=args.max_tokens,
                        concurrency=args.concurrency,
                        provider=provider,
                        key_env=key_env,
                    )
                except BudgetExceeded:
                    print(f"budget cap during {model} {mode}", flush=True)
                    rows = read_jsonl(jsonl_path(out_dir, model, mode))
                gen_s = time.time() - t0
                # Score only rows we have; flag incomplete runs.
                expected = {str(e["id"]) for e in entries}
                have = [r for r in rows if str(r["id"]) in expected]
                # Keep last record per id in case of reruns.
                by_id = {}
                for r in have:
                    by_id[str(r["id"])] = r
                have = [by_id[str(e["id"])] for e in entries if str(e["id"]) in by_id]
                incomplete = len(have) != len(entries)
                payload = {
                    "model": model,
                    "enable_thinking": False,
                    "max_new_tokens": args.max_tokens,
                    "decoding": "greedy",
                    "n": len(have),
                    "gen_seconds": gen_s,
                    "rows": have,
                    "extra": {
                        "mode": mode,
                        "incomplete": incomplete,
                        "expected_n": len(entries),
                    },
                }
                if not have:
                    print(f"{model} {mode}: no rows to score", flush=True)
                    continue
                scored = score_payload(payload, utils=utils)
                metrics = enrich_metrics(scored["metrics"], have, model, mode, budget, gen_s)
                metrics_path = out_dir / f"{model.replace('/', '_')}__{mode}_metrics.json"
                metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
                # Compact detailed file without full text if huge? Keep text for rescoring.
                detailed_path = out_dir / f"{model.replace('/', '_')}__{mode}_detailed.jsonl"
                with detailed_path.open("w") as f:
                    for row in scored["detailed"]:
                        f.write(json.dumps(row, ensure_ascii=False, default=json_default) + "\n")
                all_metrics.append(metrics)
                print(
                    f"scored {model} {mode}: overall={metrics['overall_accuracy']:.4f} "
                    f"n={metrics['n']} mean_tok={metrics['mean_tokens']:.1f} "
                    f"incomplete={incomplete} spent=${budget.spent:.4f}",
                    flush=True,
                )

    summary = {
        "budget": budget.snapshot(),
        "elapsed_seconds": time.time() - t_all,
        "metrics": all_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"budget": budget.snapshot(), "n_runs": len(all_metrics)}, indent=2), flush=True)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model ids")
    p.add_argument("--modes", default="text,native", help="text, native, or both")
    p.add_argument("--limit", type=int, default=0, help="Per-category cap (0 = all, 1390 items)")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "results" / "bfcl_mistral_runs"))
    p.add_argument("--budget", type=float, default=4.75, help="Hard USD cap (default 4.75, under $5)")
    p.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--score-only", action="store_true", help="Rescore existing jsonl, no API calls")
    p.add_argument("--provider", default="mistral", choices=sorted(PROVIDERS), help="API provider")
    p.add_argument("--api-base", default="", help="Override provider base URL")
    p.add_argument("--api-key-env", default="", help="Env var holding the API key (never printed)")
    return p


def score_only(args: argparse.Namespace) -> dict:
    utils = setup_bfcl()
    out_dir = Path(args.out_dir)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    entries = load_entries(utils, args.categories, args.limit)
    expected = {str(e["id"]) for e in entries}
    all_metrics = []
    dummy = Budget(args.budget)
    for mode in modes:
        for model in models:
            path = jsonl_path(out_dir, model, mode)
            rows = [r for r in read_jsonl(path) if str(r["id"]) in expected]
            by_id = {}
            for r in rows:
                by_id[str(r["id"])] = r
            have = [by_id[str(e["id"])] for e in entries if str(e["id"]) in by_id]
            if not have:
                print(f"no rows for {model} {mode} at {path}", flush=True)
                continue
            payload = {
                "model": model,
                "enable_thinking": False,
                "max_new_tokens": args.max_tokens,
                "decoding": "greedy",
                "n": len(have),
                "rows": have,
                "extra": {"mode": mode, "incomplete": len(have) != len(entries), "expected_n": len(entries)},
            }
            scored = score_payload(payload, utils=utils)
            metrics = enrich_metrics(scored["metrics"], have, model, mode, dummy, 0.0)
            (out_dir / f"{model.replace('/', '_')}__{mode}_metrics.json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False)
            )
            all_metrics.append(metrics)
            print(f"rescored {model} {mode}: overall={metrics['overall_accuracy']:.4f} n={metrics['n']}", flush=True)
    return {"metrics": all_metrics}


def main() -> None:
    args = build_argparser().parse_args()
    if args.score_only:
        score_only(args)
        return
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
