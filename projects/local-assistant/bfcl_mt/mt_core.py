"""BFCL v4 multi-turn: model-agnostic conversation loop + official scoring.

Mirrors `bfcl_eval.model_handler.base_handler.BaseHandler.inference_multi_turn_FC` (bfcl-eval 2026.3.23):
  * per turn: append the user message(s); in miss_func holdout turns add the held-out function docs and BFCL's
    DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC;
  * per step: query the model; if it returns no decodable tool call the turn ends; otherwise execute the calls
    with `execute_multi_turn_func_call` (official stateful backends), append tool results, step again;
  * more than MAXIMUM_STEP_LIMIT (20) steps in one turn -> force quit (entry fails).
Scoring calls the official `multi_turn_checker` after the same pre-checks as
`eval_runner._evaluate_single_multi_turn_entry` (force-terminated -> fail; empty / undecodable steps skipped).

One deliberate difference: a tool name that is not a Python identifier is never passed to BFCL's `eval`
(it gets an execution-error string during inference and is dropped at scoring). Valid BFCL names are identifiers.
"""
from __future__ import annotations

import copy
import json
import random
import re

SAFE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
CATEGORIES = ["multi_turn_base", "multi_turn_miss_param", "multi_turn_miss_func", "multi_turn_long_context"]
SHORT = {"multi_turn_base": "base", "multi_turn_miss_param": "miss_param",
         "multi_turn_miss_func": "miss_func", "multi_turn_long_context": "long_context"}


# ---------------- Qwen <tool_call> parser (copied verbatim from ../ft-hf-efficient/eval_tools_modal.py) -------------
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


def _param_types(tools):
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = ((fn.get("parameters") or {}).get("properties") or {})
        out[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items()}
    return out


def _typed_value(raw: str, typ):
    if typ == "string":
        return raw.strip()
    return _parse_value(raw)


def parse_qwen_tool_calls(text: str, tools=None) -> list[dict]:
    types = _param_types(tools)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = _TOOL_BLOCK.findall(text)
    if not blocks and "<function=" in text:
        blocks = [text]
    calls = []
    for block in blocks:
        starts = list(_FUNC_OPEN.finditer(block))
        if not starts:
            continue
        for i, m in enumerate(starts):
            name = m.group(1).strip()
            end = starts[i + 1].start() if i + 1 < len(starts) else len(block)
            body = block[m.end():end]
            body = re.sub(r"</function>\s*$", "", body, flags=re.IGNORECASE)
            ptypes = types.get(name, {})
            args = {k: _typed_value(v, ptypes.get(k)) for k, v in _PARAM.findall(body)}
            calls.append({name: args})
    return calls


def visible_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    text = _TOOL_BLOCK.sub("", text)
    if "<function=" in text:
        text = text.split("<function=")[0]
    return text.strip()



# ---------------- bfcl_eval import bootstrap ----------------
def _stub_module(name: str):
    import sys
    import types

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
        val = type(attr, (), {"__init__": lambda self, *a, **k: None, "__call__": lambda self, *a, **k: None,
                              "__getattr__": lambda self, n: (lambda *a, **k: None)}) \
            if attr[:1].isupper() else (lambda *a, **k: None)
        setattr(m, attr, val)
        return val

    m.__getattr__ = _getattr
    sys.modules[name] = m
    if "." in name:
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, m)
    return m


_BOOTED = False


def bootstrap():
    """Import the bfcl_eval pieces we use; stub optional third-party deps (tree_sitter, SDKs) that a
    `--no-deps` install lacks. Only the Java/JS parsers and API SDK handlers touch the stubs; we use neither."""
    global _BOOTED
    if _BOOTED:
        return
    import os

    os.environ.setdefault("BFCL_PROJECT_ROOT", "/tmp/bfcl")
    os.makedirs(os.environ["BFCL_PROJECT_ROOT"], exist_ok=True)
    for _ in range(60):
        try:
            import bfcl_eval.utils  # noqa: F401
            import bfcl_eval.model_handler.utils  # noqa: F401
            import bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker  # noqa: F401
            import bfcl_eval.constants.default_prompts  # noqa: F401
            _BOOTED = True
            return
        except ModuleNotFoundError as exc:
            if not exc.name or exc.name.startswith("bfcl_eval"):
                raise
            _stub_module(exc.name)
    raise RuntimeError("could not import bfcl_eval")


# ---------------- data ----------------
def load_entries(categories=None, per_cat: int = 0, seed: int = 0) -> list[dict]:
    bootstrap()
    from bfcl_eval.utils import load_dataset_entry

    out = []
    for cat in categories or CATEGORIES:
        rows = load_dataset_entry(cat)
        if per_cat and per_cat < len(rows):
            idx = sorted(random.Random(seed).sample(range(len(rows)), per_cat))
            rows = [rows[i] for i in idx]
        out.extend(copy.deepcopy(rows))
    return out


def load_ground_truth(categories=None) -> dict:
    bootstrap()
    from bfcl_eval.utils import load_ground_truth_entry

    gt = {}
    for cat in categories or CATEGORIES:
        for r in load_ground_truth_entry(cat):
            gt[r["id"]] = r["ground_truth"]
    return gt


def tools_for(functions: list[dict]) -> list[dict]:
    bootstrap()
    from bfcl_eval.constants.enums import ModelStyle
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    from bfcl_eval.model_handler.utils import convert_to_tool

    conv = convert_to_tool(copy.deepcopy(functions), GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
    tools = []
    for fn in conv:
        fn = fn.get("function", fn) if fn.get("type") == "function" else fn
        tools.append({"type": "function", "function": {
            "name": fn["name"], "description": fn.get("description") or "",
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}}}})
    return tools


def category_of(eid: str) -> str:
    return eid.rsplit("_", 1)[0]


def to_exec_strings(calls: list[dict]) -> list[str]:
    """[{name: args}] -> BFCL execution strings (same as bfcl convert_to_function_call), unsafe names -> None."""
    out = []
    for c in calls:
        for name, args in c.items():
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            if not SAFE_NAME.match(str(name)):
                out.append(None)
                continue
            out.append(f"{name}({','.join(f'{k}={repr(v)}' for k, v in args.items())})")
    return out


# ---------------- conversation state machine ----------------
class Conv:
    MAX_STEPS = 20  # bfcl_eval.constants.default_prompts.MAXIMUM_STEP_LIMIT

    def __init__(self, entry: dict, exec_model_name: str):
        bootstrap()
        from bfcl_eval.constants.default_prompts import (
            DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
            MAXIMUM_STEP_LIMIT,
        )
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call

        self.MAX_STEPS = MAXIMUM_STEP_LIMIT
        self._extra_prompt = DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC
        self._exec = execute_multi_turn_func_call
        self.entry = entry
        self.id = entry["id"]
        self.category = category_of(self.id)
        self.long_context = "long_context" in self.category
        self.exec_name = re.sub(r"[^A-Za-z0-9_]", "_", exec_model_name)
        self.functions = copy.deepcopy(entry["function"])
        self.tools = tools_for(self.functions)
        self.holdout = entry.get("missed_function", {}) or {}
        self.msgs: list[dict] = []  # neutral: user / assistant{content, calls:[{id,name,args}]} / tool{id,name,content}
        self.result: list[list] = []  # per turn, per step: [{name: json_args}, ...] or text string
        self.out_tokens: list[int] = []
        self.in_tokens: list[int] = []
        self.raw: list[str] = []  # raw model text per step (debugging)
        self.n_calls = 0
        self.truncated_steps = 0
        self.force_quit = False
        self.overflow = False
        self.error = ""
        self.done = False
        self.turn = -1
        self.step = 0
        self._exec([], entry["initial_config"], entry["involved_classes"], self.exec_name, self.id,
                   long_context=self.long_context, is_evaL_run=False)
        self._next_turn()

    def _next_turn(self):
        self.turn += 1
        if self.turn >= len(self.entry["question"]):
            self.done = True
            return
        msgs = list(self.entry["question"][self.turn])
        if str(self.turn) in self.holdout:
            self.functions.extend(self.holdout[str(self.turn)])
            self.tools = tools_for(self.functions)
            assert len(msgs) == 0
            msgs = [{"role": "user", "content": self._extra_prompt}]
        for m in msgs:
            self.msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})
        self.result.append([])
        self.step = 0

    def abort(self, reason: str, overflow: bool = False):
        self.error = reason
        self.overflow = self.overflow or overflow
        self.force_quit = True
        self.done = True

    def feed(self, calls: list[dict], text: str, out_tokens: int = 0, in_tokens: int = 0,
             truncated: bool = False, call_ids: list[str] | None = None, raw: str | None = None):
        """calls: [{name: args_dict}]; call_ids aligned with calls (API models)."""
        self.raw.append(raw if raw is not None else (text or ""))
        self.out_tokens.append(int(out_tokens or 0))
        self.in_tokens.append(int(in_tokens or 0))
        self.truncated_steps += int(bool(truncated))
        if not calls:
            self.result[-1].append(text or "")
            self.msgs.append({"role": "assistant", "content": text or "", "calls": []})
            self._next_turn()
            return
        ids = list(call_ids or [])
        ids += [f"call{self.turn}x{self.step}x{i}" for i in range(len(ids), len(calls))]
        flat = []
        for c, cid in zip(calls, ids):
            (name, args), = c.items()
            flat.append({"id": cid, "name": name, "args": args if isinstance(args, dict) else {}})
        self.result[-1].append([{f["name"]: json.dumps(f["args"], ensure_ascii=False)} for f in flat])
        self.msgs.append({"role": "assistant", "content": text or "", "calls": flat})
        strs = to_exec_strings([{f["name"]: f["args"]} for f in flat])
        safe = [s for s in strs if s is not None]
        res, _ = self._exec(safe, self.entry["initial_config"], self.entry["involved_classes"], self.exec_name,
                            self.id, long_context=self.long_context, is_evaL_run=False)
        it = iter(res)
        for f, s in zip(flat, strs):
            out = next(it) if s is not None else "Error during execution: invalid function name"
            self.msgs.append({"role": "tool", "id": f["id"], "name": f["name"], "content": str(out)})
        self.n_calls += len(flat)
        self.step += 1
        if self.step > self.MAX_STEPS:
            self.force_quit = True
            self.error = "max_steps"
            self.done = True

    def row(self) -> dict:
        return {"id": self.id, "category": self.category, "result": self.result, "force_quit": self.force_quit,
                "overflow": self.overflow, "error": self.error, "n_turns": len(self.entry["question"]),
                "turns_done": len(self.result), "steps": len(self.out_tokens), "n_calls": self.n_calls,
                "out_tokens": self.out_tokens, "in_tokens": self.in_tokens, "truncated_steps": self.truncated_steps, "raw": self.raw}

    # ---- renderers ----
    def qwen_messages(self) -> list[dict]:
        out = []
        for m in self.msgs:
            if m["role"] == "assistant":
                d = {"role": "assistant", "content": m["content"]}
                if m["calls"]:
                    d["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                                       for c in m["calls"]]
                out.append(d)
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def mistral_messages(self) -> list[dict]:
        out = []
        for m in self.msgs:
            if m["role"] == "assistant":
                d = {"role": "assistant", "content": m["content"] or ""}
                if m["calls"]:
                    d["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                        "name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}} for c in m["calls"]]
                out.append(d)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["id"], "name": m["name"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def responses_input(self) -> list[dict]:
        out = []
        for m in self.msgs:
            if m["role"] == "assistant":
                if m["content"]:
                    out.append({"role": "assistant", "content": m["content"]})
                for c in m["calls"]:
                    out.append({"type": "function_call", "call_id": c["id"], "name": c["name"],
                                "arguments": json.dumps(c["args"], ensure_ascii=False)})
            elif m["role"] == "tool":
                out.append({"type": "function_call_output", "call_id": m["id"], "output": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out


# ---------------- scoring (official checker) ----------------
def _decode_step(step) -> list[str]:
    from bfcl_eval.model_handler.utils import convert_to_function_call

    if not isinstance(step, list):
        raise ValueError("text step")
    safe = []
    for c in step:
        (name, _), = c.items()
        if SAFE_NAME.match(str(name)):
            safe.append(c)
    return convert_to_function_call(safe)


def score_rows(rows: list[dict], score_model_name: str) -> list[dict]:
    bootstrap()
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import is_empty_execute_response

    cats = sorted({r["category"] for r in rows})
    entries = {e["id"]: e for e in load_entries(cats)}
    gt = load_ground_truth(cats)
    out = []
    for r in rows:
        g = gt[r["id"]]
        e = copy.deepcopy(entries[r["id"]])
        res = r["result"]
        if r.get("force_quit") or len(res) != len(g):
            out.append({"id": r["id"], "valid": False, "error_type": "multi_turn:force_terminated"
                        + (":overflow" if r.get("overflow") else "")})
            continue
        decoded = []
        for turn in res:
            dt = []
            for step in turn:
                try:
                    d = _decode_step(step)
                    if is_empty_execute_response(d):
                        continue
                    dt.append(d)
                except Exception:
                    continue
            decoded.append(dt)
        chk = multi_turn_checker(decoded, g, e, r["category"], re.sub(r"[^A-Za-z0-9_]", "_", score_model_name))
        out.append({"id": r["id"], "valid": bool(chk.get("valid")), "error_type": chk.get("error_type", "")})
    return out


def summarize(rows: list[dict], scores: list[dict]) -> dict:
    sc = {s["id"]: s for s in scores}
    per = {}
    for cat in CATEGORIES:
        rr = [r for r in rows if r["category"] == cat]
        if not rr:
            continue
        steps = sum(r["steps"] for r in rr)
        per[SHORT[cat]] = {
            "n": len(rr),
            "correct": sum(sc[r["id"]]["valid"] for r in rr),
            "accuracy": sum(sc[r["id"]]["valid"] for r in rr) / len(rr),
            "mean_out_tokens_per_step": sum(sum(r["out_tokens"]) for r in rr) / max(steps, 1),
            "mean_out_tokens_per_entry": sum(sum(r["out_tokens"]) for r in rr) / len(rr),
            "mean_steps_per_entry": steps / len(rr),
            "mean_steps_per_turn": steps / max(sum(r["turns_done"] for r in rr), 1),
            "mean_calls_per_entry": sum(r["n_calls"] for r in rr) / len(rr),
            "force_quit": sum(r["force_quit"] for r in rr),
            "overflow": sum(r["overflow"] for r in rr),
            "truncated_steps": sum(r["truncated_steps"] for r in rr),
            "errors": dict(sorted(__import__("collections").Counter(
                sc[r["id"]]["error_type"] for r in rr if not sc[r["id"]]["valid"]).items())),
        }
    n = sum(v["n"] for v in per.values())
    steps = sum(r["steps"] for r in rows)
    per["overall"] = {
        "n": n, "correct": sum(v["correct"] for v in per.values()),
        "accuracy": sum(v["correct"] for v in per.values()) / max(n, 1),
        "mean_out_tokens_per_step": sum(sum(r["out_tokens"]) for r in rows) / max(steps, 1),
        "mean_out_tokens_per_entry": sum(sum(r["out_tokens"]) for r in rows) / max(len(rows), 1),
        "mean_steps_per_entry": steps / max(len(rows), 1),
        "mean_steps_per_turn": steps / max(sum(r["turns_done"] for r in rows), 1),
        "truncated_steps": sum(r["truncated_steps"] for r in rows),
        "overflow": sum(r["overflow"] for r in rows),
        "force_quit": sum(r["force_quit"] for r in rows),
    }
    return per
