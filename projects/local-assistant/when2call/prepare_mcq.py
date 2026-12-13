#!/usr/bin/env python3
"""Build official When2Call MCQ prompts with the Qwen3.5 native chat template + tools.

Writes a JSONL (human-readable) and a length-prefixed binary the C scorer can read.
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ANSWER_ORDER = ["direct", "tool_call", "request_for_info", "cannot_answer"]

# Copied verbatim from Qwen3.5 chat_template.jinja so an empty tool list still
# puts the model in tool-use mode (Jinja treats [] as false and would skip it).
EMPTY_TOOLS_HEADER = (
    "<|im_start|>system\n"
    "# Tools\n\nYou have access to the following functions:\n\n<tools>\n</tools>"
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
    "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
    "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> "
    "block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n"
    "</IMPORTANT><|im_end|>\n"
)


def _cast_schema(obj):
    if isinstance(obj, dict):
        typ = obj.get("type")
        if typ in ("dict", "Dict"):
            obj["type"] = "object"
        elif typ == "float":
            obj["type"] = "number"
        elif typ in ("tuple", "list"):
            obj["type"] = "array"
        for v in obj.values():
            _cast_schema(v)
    elif isinstance(obj, list):
        for v in obj:
            _cast_schema(v)
    return obj


def openai_tools(tools):
    out = []
    for t in tools:
        t = json.loads(t) if isinstance(t, str) else t
        params = t.get("parameters") or {"type": "object", "properties": {}}
        if isinstance(params, str):
            params = json.loads(params)
        params = _cast_schema(json.loads(json.dumps(params)))
        if params.get("type") in ("dict", "Dict"):
            params["type"] = "object"
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        out.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description") or "",
                "parameters": params,
            },
        })
    return out


def format_qwen35_tool_call(answer: str) -> str:
    """Native Qwen3.5 tool-call markup (matches chat_template.jinja), no trailing im_end."""
    tc = json.loads(answer)
    name = tc["name"]
    args = tc.get("arguments") if "arguments" in tc else tc.get("parameters") or {}
    if isinstance(args, str):
        args = json.loads(args)
    parts = [f"<tool_call>\n<function={name}>\n"]
    for k, v in args.items():
        if isinstance(v, (dict, list)):
            val = json.dumps(v, ensure_ascii=False)
        else:
            val = str(v)
        parts.append(f"<parameter={k}>\n{val}\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
    return "".join(parts)


def render_prompt(tok, question: str, tools: list) -> str:
    messages = [{"role": "user", "content": question}]
    kwargs = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if tools:
        return tok.apply_chat_template(messages, tools=tools, **kwargs)
    # tools=[] is falsy in the Jinja template; force the empty tools system block.
    body = tok.apply_chat_template(messages, tools=None, **kwargs)
    if body.startswith("<|im_start|>system"):
        return body
    return EMPTY_TOOLS_HEADER + body


def write_bin(path: Path, rows: list[dict]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(rows)))
        for r in rows:
            def put_str(s: str):
                b = s.encode("utf-8")
                f.write(struct.pack("<I", len(b)))
                f.write(b)

            put_str(r["uuid"])
            f.write(struct.pack("<ii", r["target_index"], r["n_tools"]))
            put_str(r["prompt"])
            f.write(struct.pack("<I", len(ANSWER_ORDER)))
            for name in ANSWER_ORDER:
                put_str(r["choices"][name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="/workspace/benchmark-research/When2Call/data/test/when2call_test_mcq.jsonl")
    ap.add_argument("--tokenizer", default="/workspace/local-assistant-work/raw/qwen35-4b")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-bin", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    rows = []
    cats = Counter()
    hall_n = 0
    prompt_toks, choice_toks, total_toks = [], [], []
    max_prompt = max_joint = 0

    with open(a.test) as f:
        for i, line in enumerate(f):
            if a.limit and i >= a.limit:
                break
            item = json.loads(line)
            assert list(item["answers"].keys()) == ANSWER_ORDER, item["uuid"]
            tools = openai_tools(item.get("tools") or [])
            prompt = render_prompt(tok, item["question"], tools)
            choices = {}
            for name, ans in item["answers"].items():
                choices[name] = format_qwen35_tool_call(ans) if name == "tool_call" else ans
            gold = item["correct_answer"]
            target = ANSWER_ORDER.index(gold)
            n_tools = len(item.get("tools") or [])
            if gold == "cannot_answer" and n_tools == 0:
                hall_n += 1
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            c_lens = [len(tok(choices[n], add_special_tokens=False).input_ids) for n in ANSWER_ORDER]
            # joint length (prompt + longest choice); GGUF tokenizer may differ slightly
            joint = len(p_ids) + max(c_lens)
            prompt_toks.append(len(p_ids))
            choice_toks.extend(c_lens)
            total_toks.append(len(p_ids) + sum(c_lens))
            max_prompt = max(max_prompt, len(p_ids))
            max_joint = max(max_joint, joint)
            cats[gold] += 1
            rows.append({
                "uuid": item["uuid"],
                "source": item.get("source"),
                "correct_answer": gold,
                "target_index": target,
                "n_tools": n_tools,
                "held_out_param": item.get("held_out_param"),
                "prompt": prompt,
                "choices": choices,
                "n_prompt_tokens_hf": len(p_ids),
                "n_choice_tokens_hf": dict(zip(ANSWER_ORDER, c_lens)),
            })

    Path(a.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_jsonl, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_bin(Path(a.out_bin), rows)

    def pct(xs):
        xs = sorted(xs)
        def q(p):
            return xs[min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1))))]
        return {"n": len(xs), "mean": sum(xs) / len(xs), "p50": q(50), "p90": q(90), "p99": q(99), "max": xs[-1]}

    stats = {
        "n": len(rows),
        "gold_counts": dict(cats),
        "hallucination_denom_cannot_answer_no_tools": hall_n,
        "prompt_tokens_hf": pct(prompt_toks),
        "choice_tokens_hf": pct(choice_toks),
        "tokens_per_item_prompt_plus_4_choices_hf": pct(total_toks),
        "max_prompt_hf": max_prompt,
        "max_prompt_plus_one_choice_hf": max_joint,
        "sum_tokens_all_items_hf": int(sum(total_toks)),
        "tokenizer": a.tokenizer,
        "test": a.test,
        "template": "qwen3.5 apply_chat_template + tools, enable_thinking=False, empty-tools header forced",
        "tool_call_choice": "native <tool_call><function=...><parameter=...> markup, no <|im_end|>",
        "target_delimiter": "",
    }
    stats_path = Path(a.out_jsonl).with_name("prompt_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
