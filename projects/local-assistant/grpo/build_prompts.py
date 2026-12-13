"""Build the GRPO prompt set from already decontaminated v4/v5/v6 training rows.

Every prompt keeps its gold final assistant action, converted to the ``gold``
JSON used by ``rewards.py``. No text is generated here, and no OpenAI,
Mistral-own or Codex output enters the set. Selected rows pass the four v6
decontamination gates again (test tool names, embedding cosine >= 0.85, exact or
>= 50% 8-gram overlap, near-duplicates) before they are written.

Usage:
  python build_prompts.py [--dry-run] [--total 1600]
Writes /workspace/local-assistant-work/grpo/data/{grpo_prompts.jsonl,prompt_stats.json}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rewards  # noqa: E402

WORK = Path("/workspace/local-assistant-work")
OUT = WORK / "grpo/data"
TOKENIZER = WORK / "raw/v4-merged"
V4_MIX = WORK / "v4/sft_mix_v4.jsonl"
V5_DECON = WORK / "v5/decon.jsonl"
V6_DECON = WORK / "v6/decon.jsonl"
SEED = 20261207
MAX_PROMPT_TOKENS = 2048
MAX_GOLD_TOKENS = 200
ALLOWED_GENERATORS = {None, "programmatic", "deepseek-v4-1-flash-1017", "zai-glm-5-3-flash",
                      "deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.3-Flash", "v5_reuse"}

TEXT_KIND = {
    "ask": "ask", "missing": "ask", "w2c_ask": "ask", "v3_ask": "ask",
    "invalid": "invalid", "error_param": "invalid",
    "refuse": "refuse", "w2c_decline": "refuse", "nearmiss_drop": "refuse", "nearmiss_swap": "refuse",
    "nearmiss_local_zh": "refuse", "no_tool": "refuse", "v3_no_tool": "refuse",
    "confirm": "confirm", "v3_confirm": "confirm",
}

# (name, pool, predicate, quota). Text channel = ACEBench-style bracket contract.
def _q(source=None, bucket=None, cats=(), channel=None, calls=None):
    def predicate(row):
        if source and row["source"] != source:
            return False
        if bucket and row.get("bucket") != bucket:
            return False
        if cats and row["category"] not in cats:
            return False
        if channel and row["_channel"] != channel:
            return False
        if calls == "multi" and len(row["_gold"].get("calls") or []) < 2:
            return False
        return True
    return predicate


QUOTAS = [
    # --- text contract (ACEBench-style) ~50%
    ("text_preference_fill", _q("v6", "B5", ("fill", "override"), "text"), 200),
    ("text_preference_missing", _q("v6", "B5", ("missing",), "text"), 60),
    ("text_parallel", _q("v5", "B4", ("2_calls", "3_calls"), "text"), 100),
    ("text_single", _q("v5", "B4", ("1_calls",), "text"), 40),
    ("text_multiturn", _q("v5", "B2", ("first", "adjust", "switch"), "text"), 200),
    ("text_call", _q("v5", "B3", ("call",), "text"), 60),
    ("text_ask", _q("v5", "B3", ("ask",), "text"), 70),
    ("text_invalid", _q("v5", "B3", ("invalid",), "text"), 80),
    # --- native tool calls ~50%
    ("native_preference_fill", _q("v6", "B5", ("fill", "override"), "native"), 120),
    ("native_preference_missing", _q("v6", "B5", ("missing",), "native"), 60),
    ("native_ask", _q("v5", "B1", ("ask",), "native"), 50),
    ("native_refuse", _q("v5", "B1", ("refuse",), "native"), 50),
    ("native_call", _q("v5", "B1", ("call",), "native"), 30),
    ("native_invalid", _q("v5", "B3", ("invalid",), "native"), 50),
    ("native_ask_b3", _q("v5", "B3", ("ask",), "native"), 30),
    ("native_parallel_v5", _q("v5", "B4", ("2_calls", "3_calls"), "native"), 50),
    ("native_parallel_v4", _q("v4prog", None, ("parallel_clean",), "native"), 50),
    ("native_parallel_xlam", _q("xlam", None, ("xlam_parallel", "xlam_parallel_multiple"), "native"), 50),
    ("native_error_param", _q("v4prog", None, ("error_param",), "native"), 40),
    ("native_w2c_decline", _q("when2call", None, ("w2c_decline",), "native"), 50),
    ("native_w2c_ask", _q("when2call", None, ("w2c_ask",), "native"), 50),
    ("native_nearmiss", _q("nearmiss", None, ("nearmiss_drop", "nearmiss_swap", "nearmiss_local_zh"), "native"), 40),
    ("native_escalate", _q(None, None, ("escalate", "v3_escalate"), "native"), 30),
    ("native_confirm", _q(None, None, ("confirm", "v3_confirm"), "native"), 40),
    ("native_local_ask", _q("local", None, ("ask",), "native"), 20),
    ("native_multiturn", _q("v4mt", None, ("user_adjust", "user_switch"), "native"), 50),
]

CJK = re.compile(r"[\u3400-\u9fff]")
WORD = re.compile(r"[A-Za-z]{3,}")
QUOTED = re.compile(r"“([^”]{1,80})”|\"([^\"]{1,80})\"|'([^']{1,80})'|「([^」]{1,80})」|‘([^’]{1,80})’|=(\S{1,40})")
TEXT_PARAM = re.compile(r"(\w+) \((?:\w+), (?:optional|required)\) = ([^|\n]{1,80})")
STOP = {"the", "and", "for", "you", "your", "with", "that", "this", "please", "send", "want", "should", "would"}


def jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _tools(row):
    tools = row.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    return tools or []


def _args(raw):
    return json.loads(raw) if isinstance(raw, str) else (raw or {})


def lang_of(row) -> str:
    users = " ".join(m["content"] for m in row["messages"] if m["role"] == "user" and isinstance(m.get("content"), str))
    cjk = len(CJK.findall(users))
    words = len(WORD.findall(users))
    if cjk >= 4 and words >= 4:
        return "mixed"
    return "zh" if cjk >= 4 else "en"


def params_of(row) -> list[tuple[str, str]]:
    params = []
    for tool in _tools(row):
        fn = tool.get("function", tool)
        for name, spec in ((fn.get("parameters") or {}).get("properties") or {}).items():
            params.append((name, (spec or {}).get("description") or ""))
    system = row["messages"][0]["content"] if row["messages"][0]["role"] == "system" else ""
    params += _catalogue_params(system) + [(a, b.strip()) for a, b in TEXT_PARAM.findall(system)]
    return params


def _catalogue_params(text: str) -> list[tuple[str, str]]:
    """Parameters of any JSON tool catalogue embedded in a system prompt."""
    decoder, params, start = json.JSONDecoder(), [], 0
    while (start := text.find("[{", start)) != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            start += 2
            continue
        start = end
        for tool in value if isinstance(value, list) else []:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            props = (fn.get("parameters") or {}).get("properties") or {}
            params += [(name, (spec or {}).get("description") or "") for name, spec in props.items()
                       if isinstance(spec, dict)]
    return params


def tool_names_of(row) -> list[str]:
    names = [t.get("function", t).get("name") for t in _tools(row)]
    names += row.get("tool_names") or []
    return sorted({n for n in names if n})


def _fields(gold_text: str, params) -> list[str]:
    lowered = gold_text.casefold()
    hits = set()
    for name, desc in params:
        name_hit = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", gold_text) is not None
        desc_hit = len(desc) >= 3 and desc.casefold() in lowered
        if name_hit or desc_hit:
            hits.add(name)
            if len(desc) >= 3:
                hits.add(desc)
    return sorted(hits, key=len, reverse=True)[:8]


def _literals(gold_text: str, user_text: str, kind: str) -> list[str]:
    spans = [next(g for g in m.groups() if g) for m in QUOTED.finditer(gold_text)]
    spans = [s.strip(" .,，。") for s in spans]
    spans = [s for s in spans if s and s in user_text]
    if not spans and kind == "invalid":
        spans = [n for n in re.findall(r"-?\d[\d.:/-]*", gold_text) if n in user_text]
    if not spans and kind == "confirm":
        words = [w for w in re.findall(r"[A-Z][\w'-]{2,}|\d[\d:.-]+", gold_text) if w.casefold() not in STOP]
        spans = [w for w in dict.fromkeys(words) if w in user_text]
    return spans[:4]


def gold_of(row) -> dict | None:
    final = row["messages"][-1]
    if final["role"] != "assistant":
        return None
    names = tool_names_of(row)
    content = (final.get("content") or "").strip()
    users = "\n".join(m["content"] for m in row["messages"][:-1] if m["role"] == "user" and isinstance(m.get("content"), str))
    if final.get("tool_calls"):
        calls = [{"name": c["function"]["name"], "arguments": _args(c["function"].get("arguments"))}
                 for c in final["tool_calls"]]
        kind = "escalate" if all(c["name"] == rewards.ESCALATE for c in calls) else "call"
        return {"channel": "native", "kind": kind, "calls": calls, "tool_names": names}
    if content.startswith("["):
        parsed = rewards.parse_bracket(content, ())
        if parsed is None or not parsed.valid:
            return None
        if parsed.calls:
            kind = "escalate" if parsed.kind == "escalate" else "call"
            return {"channel": "text", "kind": kind, "calls": parsed.calls, "tool_names": names}
        kind = TEXT_KIND.get(row["category"])
        if kind is None:
            return None
        text = parsed.text
        return {"channel": "text", "kind": kind, "bracket_text": True, "text": text, "tool_names": names,
                "fields": _fields(text, params_of(row)) if kind in {"ask", "invalid"} else [],
                "literals": _literals(text, users, kind)}
    kind = TEXT_KIND.get(row["category"])
    if kind is None or not content:
        return None
    if kind == "confirm" and not rewards.ASK_CUES.search(content):
        return None                   # a "no, cancel" acknowledgement, not a confirmation request
    return {"channel": "native", "kind": kind, "text": content, "tool_names": names,
            "fields": _fields(content, params_of(row)) if kind in {"ask", "invalid"} else [],
            "literals": _literals(content, users, kind)}


def render_messages(row) -> list[dict]:
    out = []
    for message in row["messages"][:-1]:
        message = {k: v for k, v in message.items() if v is not None}
        if message.get("tool_calls"):
            message["tool_calls"] = [
                {**call, "function": {**call["function"], "arguments": _args(call["function"].get("arguments"))}}
                for call in message["tool_calls"]
            ]
        out.append(message)
    return out


def load_pool():
    pool = []
    for row in jsonl(V5_DECON):
        pool.append(row)
    for row in jsonl(V6_DECON):
        if row["source"] == "v6":
            pool.append(row)
    for row in jsonl(V4_MIX):
        if row["source"] not in {"v5", "v6"}:
            pool.append(row)
    kept = []
    for row in pool:
        if row.get("generator") not in ALLOWED_GENERATORS:
            continue
        gold = gold_of(row)
        if gold is None:
            continue
        row["_gold"], row["_channel"] = gold, gold["channel"]
        row["_lang"] = lang_of(row)
        kept.append(row)
    return kept


def _key(row) -> str:
    users = [m["content"] for m in row["messages"] if m["role"] == "user"]
    return hashlib.sha256(json.dumps([users, row["_gold"]], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def select(pool, total_scale: float, rng: random.Random):
    chosen, stats, used = [], {}, set()
    for name, predicate, quota in QUOTAS:
        quota = max(1, round(quota * total_scale))
        candidates = [r for r in pool if predicate(r) and _key(r) not in used]
        by_lang = defaultdict(list)
        for row in candidates:
            by_lang[row["_lang"]].append(row)
        for rows in by_lang.values():
            rng.shuffle(rows)
        picked = []
        # round-robin across languages so zh / en / mixed stay balanced where available
        while len(picked) < quota and any(by_lang.values()):
            for lang in ("zh", "en", "mixed"):
                if by_lang.get(lang) and len(picked) < quota:
                    picked.append(by_lang[lang].pop())
        for row in picked:
            used.add(_key(row))
            row["_bucket"] = name
        chosen += picked
        stats[name] = {"quota": quota, "available": len(candidates), "picked": len(picked),
                       "lang": dict(Counter(r["_lang"] for r in picked))}
    return chosen, stats


def render(rows, tokenizer):
    out, dropped = [], Counter()
    for row in rows:
        tools = _tools(row)
        kwargs = {"tools": tools} if tools else {}
        try:
            prompt = tokenizer.apply_chat_template(render_messages(row), tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False, **kwargs)
        except Exception:  # noqa: BLE001 - template rejects a row shape
            dropped["template_error"] += 1
            continue
        n_prompt = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if n_prompt > MAX_PROMPT_TOKENS:
            dropped["prompt_too_long"] += 1
            continue
        final = row["messages"][-1]
        gold_render = json.dumps(final.get("tool_calls"), ensure_ascii=False) if final.get("tool_calls") else final.get("content") or ""
        if len(tokenizer(gold_render, add_special_tokens=False)["input_ids"]) > MAX_GOLD_TOKENS:
            dropped["gold_too_long"] += 1
            continue
        out.append({
            "id": row.get("id") or _key(row)[:16], "bucket": row["_bucket"], "source": row["source"],
            "category": row["category"], "lang": row["_lang"], "prompt": prompt, "prompt_tokens": n_prompt,
            "gold": json.dumps(row["_gold"], ensure_ascii=False),
        })
    return out, dropped


def decontaminate(rows):
    """Re-apply the v6 four-gate decontamination; candidate embeddings cache under OUT."""
    sys.path.insert(0, str(HERE.parent / "v4"))
    sys.path.insert(0, str(HERE.parent / "v6"))
    import paths as v4_paths  # noqa: PLC0415
    v4_paths.WORK = OUT
    import quality  # noqa: PLC0415
    views = []
    for row in rows:
        view = {k: v for k, v in row.items() if not k.startswith("_")}
        view.setdefault("tool_names", sorted(rewards_names(row)))
        views.append(view)
    kept = quality.run_decon(views, OUT)
    ids = {id(v) for v in kept}
    return [row for row, view in zip(rows, views) if id(view) in ids]


def rewards_names(row):
    return {n for n in tool_names_of(row) if n != rewards.ESCALATE}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="select and render only; skip decon and writes")
    parser.add_argument("--total-scale", type=float, default=1.0)
    parser.add_argument("--no-decon", action="store_true")
    args = parser.parse_args()
    from transformers import AutoTokenizer  # noqa: PLC0415
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    rng = random.Random(SEED)
    pool = load_pool()
    # oversample, then render / filter / decon, then trim back to quota order
    chosen, stats = select(pool, args.total_scale * 1.25, rng)
    if not args.dry_run and not args.no_decon:
        before = len(chosen)
        chosen = decontaminate(chosen)
        stats["_decon"] = {"in": before, "kept": len(chosen)}
    rendered, dropped = render(chosen, tokenizer)
    per_bucket = defaultdict(list)
    for row in rendered:
        per_bucket[row["bucket"]].append(row)
    final = []
    for name, _, quota in QUOTAS:
        final += per_bucket[name][:max(1, round(quota * args.total_scale))]
    rng.shuffle(final)
    summary = {
        "n": len(final), "dropped_render": dict(dropped), "buckets": stats,
        "by_lang": dict(Counter(r["lang"] for r in final)),
        "by_kind": dict(Counter(json.loads(r["gold"])["kind"] for r in final)),
        "by_channel": dict(Counter(json.loads(r["gold"])["channel"] for r in final)),
        "by_bucket_final": dict(Counter(r["bucket"] for r in final)),
        "prompt_tokens_mean": sum(r["prompt_tokens"] for r in final) / max(1, len(final)),
        "prompt_tokens_max": max((r["prompt_tokens"] for r in final), default=0),
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "buckets"}, indent=1, ensure_ascii=False))
    if args.dry_run:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "grpo_prompts.jsonl").open("w", encoding="utf-8") as handle:
        for row in final:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "prompt_stats.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
