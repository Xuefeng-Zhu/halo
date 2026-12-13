"""BFCL (non-live AST) tool-calling baseline on Modal with vLLM.

Default model: Qwen/Qwen3.5-4B. Thinking is off (`enable_thinking=False`).
Uses the model's native tool-calling chat template (Qwen3.5 / qwen3_coder XML)
and official `bfcl-eval` AST / irrelevance checkers.

Offline categories:
  simple_python, simple_java, simple_javascript, multiple, parallel,
  parallel_multiple, irrelevance
`simple` in the report is the micro-average of the three simple_* subsets.

Run (from a venv with `modal`):
  modal run eval_tools_modal.py --limit 5 --tag tools-smoke-qwen35-4b
  modal run eval_tools_modal.py --tag tools-baseline-qwen35-4b \\
      --out results/tools_baseline_qwen35_4b_metrics.json
  modal run eval_tools_modal.py --model Qwen/Qwen3.5-9B \\
      --tag tools-ceiling-qwen35-9b \\
      --out results/tools_ceiling_qwen35_9b_metrics.json

Outputs go to Volume `halo-runs` at /evals/tools-baseline/<tag>/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import modal

app = modal.App("halo-tools-eval")

# First pip layer matches eval_gsm8k_modal.py so Modal can reuse that image.
gen_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm>=0.17.0", "datasets", "huggingface_hub[hf_transfer]")
    .run_commands("pip install --no-deps bfcl-eval && pip install filelock")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "BFCL_PROJECT_ROOT": "/mnt/halo/bfcl",
        }
    )
)
score_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("bfcl-eval", "soundfile")
    .env({"BFCL_PROJECT_ROOT": "/tmp/bfcl"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
MAX_NEW_TOKENS = 1024
CATEGORIES = [
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
]


def category_from_id(eid: str) -> str:
    """Map a BFCL id such as parallel_multiple_3 to its category.

    Longest-prefix first: otherwise `parallel_multiple_*` matches `parallel`
    and `simple_javascript_*` matches `simple_java`.
    """
    for known in sorted(CATEGORIES, key=len, reverse=True):
        if eid == known or eid.startswith(known + "_"):
            return known
    return eid.rsplit("_", 1)[0]

# qwen3_coder / Qwen3.5 native tool-call markup (HTML-ish tags).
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
        import ast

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


def _param_types(tools: list[dict] | None) -> dict:
    """{function_name: {param: json-schema type}} from OpenAI-style tools."""
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = ((fn.get("parameters") or {}).get("properties") or {})
        out[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items()}
    return out


def _typed_value(raw: str, typ):
    """Convert an XML parameter value the way vLLM's qwen3_coder parser does: by the declared schema type.
    A `string` parameter keeps its text (so Java/JS literals like `true` or `50` stay strings)."""
    if typ == "string":
        return raw.strip()
    return _parse_value(raw)


def parse_qwen_tool_calls(text: str, tools: list[dict] | None = None) -> list[dict]:
    """Parse Qwen native tool calls into BFCL AST format: [{name: args}, ...] (Gemma 4 calls too).
    With `tools`, parameter values are typed by the declared schema (string params stay strings)."""
    if "<|tool_call>" in text:
        return parse_gemma_tool_calls(text)
    types = _param_types(tools)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = _TOOL_BLOCK.findall(text)
    # If the model omitted the wrapper but still emitted <function=...>, treat the whole text.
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
            # Trim a closing </function> if present.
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
        fn = fn.get("function", fn) if fn.get("type") == "function" else fn  # official converter already wraps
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


def _messages(entry: dict) -> list[dict]:
    q = entry.get("question") or []
    # Single-turn: question is a list of turns, each a list of messages.
    turn = q[0] if q and isinstance(q[0], list) else q
    msgs = []
    for m in turn:
        if isinstance(m, dict) and m.get("content") is not None:
            msgs.append({"role": m.get("role") or "user", "content": m["content"]})
    if not msgs:
        msgs = [{"role": "user", "content": str(q)}]
    return msgs


@app.function(
    image=gen_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    timeout=45 * 60,
    memory=65536,
)
def generate(
    model: str = DEFAULT_MODEL,
    limit: int = 0,
    enable_thinking: bool = False,
    categories: list[str] | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_num_seqs: int = 0,
    tp: int = 1,
):
    import os
    import time

    os.makedirs("/mnt/halo/bfcl", exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = "/mnt/halo/bfcl"

    from bfcl_eval.utils import load_dataset_entry
    from vllm import LLM, SamplingParams

    model = model or DEFAULT_MODEL
    cats = list(categories or CATEGORIES)
    entries = []
    for cat in cats:
        data = load_dataset_entry(cat)
        if limit:
            data = data[:limit]
        for e in data:
            entries.append(e)
        print(f"loaded {cat}: {len(data)}", flush=True)

    t0 = time.time()
    llm = LLM(
        model,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        seed=0,
        trust_remote_code=True,
        tensor_parallel_size=tp,
        # Hybrid (GatedDeltaNet) models need one Mamba cache block per running sequence; large models must cap it.
        **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}),
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens,
                        skip_special_tokens="gemma" not in model.lower())

    # vLLM LLM.chat() takes a single shared `tools` list, but every BFCL row has
    # its own schema. Render each prompt with the tokenizer (native Qwen template,
    # tools + enable_thinking) and generate in one batch.
    tokenizer = llm.get_tokenizer()
    prompts = []
    for e in entries:
        tools = _tools_openai(e.get("function") or [])
        try:
            text = tokenizer.apply_chat_template(
                _messages(e),
                tokenize=False,
                add_generation_prompt=True,
                tools=tools or None,
                enable_thinking=bool(enable_thinking),
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                _messages(e),
                tokenize=False,
                add_generation_prompt=True,
                tools=tools or None,
                chat_template_kwargs={"enable_thinking": bool(enable_thinking)},
            )
        prompts.append(text)

    ts = time.time()
    raw_outs = llm.generate(prompts, sp, use_tqdm=False)
    gen_s = time.time() - ts

    rows = []
    for e, o in zip(entries, raw_outs):
        c = o.outputs[0]
        text = c.text or ""
        # If vLLM attached structured tool calls, prefer them.
        structured = []
        for attr in ("tool_calls", "tools"):
            val = getattr(c, attr, None)
            if val:
                try:
                    for tc in val:
                        fn = getattr(tc, "function", tc)
                        name = getattr(fn, "name", None) or (tc.get("name") if isinstance(tc, dict) else None)
                        args = getattr(fn, "arguments", None)
                        if args is None and isinstance(tc, dict):
                            args = tc.get("arguments") or (tc.get("function") or {}).get("arguments")
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = _parse_value(args)
                        if name:
                            structured.append({name: args if isinstance(args, dict) else {}})
                except Exception:
                    structured = []
                if structured:
                    break
        calls = structured or parse_qwen_tool_calls(text, _tools_openai(e.get("function") or []))
        rows.append(
            {
                "id": e["id"],
                "category": category_from_id(str(e["id"])),
                "calls": calls,
                "text": text,
                "tokens": len(c.token_ids),
                "truncated": c.finish_reason == "length",
                "thinking_leaked": "<think>" in text,
            }
        )
    payload = {
        "model": model,
        "enable_thinking": bool(enable_thinking),
        "max_new_tokens": max_new_tokens,
        "decoding": "greedy",
        "n": len(rows),
        "gen_seconds": gen_s,
        "load_seconds": time.time() - t0,
        "rows": rows,
    }
    print(f"generated {len(rows)} in {gen_s:.1f}s gen, {payload['load_seconds']:.1f}s total", flush=True)
    return payload


def _ensure_score_model(name: str) -> str:
    """Register a dummy BFCL model config so convert_func_name can see underscore_to_dot."""
    from types import SimpleNamespace

    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING

    key = name.replace("_", "/")
    if key not in MODEL_CONFIG_MAPPING:
        MODEL_CONFIG_MAPPING[key] = SimpleNamespace(underscore_to_dot=True)
    return name


@app.function(image=score_image, timeout=15 * 60, memory=8192)
def score(payload: dict) -> dict:
    import os

    os.makedirs("/tmp/bfcl", exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = "/tmp/bfcl"

    import sys
    import types

    # model_config imports every vendor handler (qwen-agent, etc.). Stub any
    # missing optional deps so we can reach the official AST checker.
    def _load_checker():
        last = None
        for _ in range(30):
            try:
                from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
                return ast_checker
            except ModuleNotFoundError as exc:
                missing = exc.name
                if not missing or missing.startswith("bfcl_eval"):
                    raise
                sys.modules[missing] = types.ModuleType(missing)
                last = missing
                print(f"stubbed missing module {missing!r} to import ast_checker", flush=True)
        raise RuntimeError(f"could not import ast_checker, last stub {last}")

    from bfcl_eval.constants.enums import Language
    from bfcl_eval.utils import (
        is_empty_output,
        is_function_calling_format_output,
        load_dataset_entry,
        load_ground_truth_entry,
    )
    ast_checker = _load_checker()

    model = payload["model"]
    score_as = _ensure_score_model("gpt-4o-2024-11-20-FC")
    # gpt-4o-*-FC has underscore_to_dot=True, matching OpenAI-style tool names
    # produced by convert_to_tool. Only the flag is used; nothing is called.

    rows = payload["rows"]
    for r in rows:
        r["category"] = category_from_id(str(r["id"]))
    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    categories = {}
    detailed = []
    for cat, cat_rows in by_cat.items():
        # Official evaluate loads docs WITHOUT language-hint type rewrites
        # (Java/JS types stay ArrayList/etc.; hints are only for the model prompt).
        prompts = {e["id"]: e for e in load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)}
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
            leaked += bool(r["thinking_leaked"])
            err = None
            ok = False
            calls = r.get("calls") or []
            if cat == "irrelevance":
                # Official rule: a valid function-call AST means failure; empty /
                # undecodable output is success.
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
                    "thinking_leaked": r["thinking_leaked"],
                    "calls": calls,
                    "text": r["text"],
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
        print(cat, categories[cat], flush=True)

    # Micro-average of the three official "simple" language slices.
    simple_parts = [categories[c] for c in ("simple_python", "simple_java", "simple_javascript") if c in categories]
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
    return {"metrics": metrics, "detailed": detailed}


@app.function(image=gen_image, volumes={"/mnt/halo": volume}, timeout=10 * 60)
def save_results(tag: str, metrics: dict, detailed: list) -> str:
    out_dir = Path("/mnt/halo/evals/tools-baseline") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    by_cat: dict[str, list] = {}
    for row in detailed:
        by_cat.setdefault(row["category"], []).append(row)
    for cat, rows in by_cat.items():
        with open(out_dir / f"{cat}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    volume.commit()
    return str(out_dir)



@app.function(image=gen_image, volumes={"/mnt/halo": volume}, timeout=10 * 60)
def load_payload_from_volume(tag: str, model: str) -> dict:
    """Rebuild a generate() payload from a previous tools-baseline dump (no GPU)."""
    d = Path("/mnt/halo/evals/tools-baseline") / tag
    metrics = {}
    mp = d / "metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text())
    import os

    os.makedirs("/mnt/halo/bfcl", exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = "/mnt/halo/bfcl"
    from bfcl_eval.utils import load_dataset_entry

    fn_docs = {}
    for cat in CATEGORIES:
        for e in load_dataset_entry(cat):
            fn_docs[e["id"]] = e.get("function") or []
    rows = []
    for f in sorted(d.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append(
                {
                    "id": r["id"],
                    "category": r.get("category") or category_from_id(str(r["id"])),
                    # re-parse from the raw text with the schema-aware parser (same as generate())
                    "calls": (parse_qwen_tool_calls(r["text"], _tools_openai(fn_docs.get(r["id"], [])))
                              if r.get("text") else (r.get("calls") or [])),
                    "text": r.get("text") or "",
                    "tokens": r.get("tokens") or 0,
                    "truncated": bool(r.get("truncated")),
                    "thinking_leaked": bool(r.get("thinking_leaked")),
                }
            )
    return {
        "model": model or metrics.get("model") or DEFAULT_MODEL,
        "enable_thinking": metrics.get("enable_thinking", False),
        "max_new_tokens": metrics.get("max_new_tokens", MAX_NEW_TOKENS),
        "decoding": metrics.get("decoding", "greedy"),
        "n": len(rows),
        "gen_seconds": metrics.get("gen_seconds"),
        "load_seconds": metrics.get("load_seconds"),
        "rows": rows,
    }


@app.local_entrypoint()
def main(
    limit: int = 0,
    tag: str = "",
    out: str = "",
    model: str = DEFAULT_MODEL,
    enable_thinking: bool = False,
    categories: str = "",
    rescore_from: str = "",
    max_num_seqs: int = 0,
):
    cats = [c.strip() for c in categories.split(",") if c.strip()] or None
    tag = tag or ("tools-smoke" if limit else "tools-baseline")
    if rescore_from:
        payload = load_payload_from_volume.remote(rescore_from, model)
    else:
        payload = generate.remote(
            model=model,
            limit=limit,
            enable_thinking=enable_thinking,
            categories=cats,
            max_num_seqs=max_num_seqs,
        )
    scored = score.remote(payload)
    metrics = scored["metrics"]
    path = save_results.remote(tag, metrics, scored["detailed"])
    out_path = Path(out or f"results/{tag}_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("volume ->", path)
    print("saved ->", out_path)
