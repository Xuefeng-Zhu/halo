"""error_param and format-clean parallel rows, mostly code-owned gold."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from extract import ast_ok
from lint_format import format_gate, lang_ok, short_text_ok
from paths import SEED, TARGET, LANG_MIX, work
from profiles import profile, LANG_DESC
from tools_lib import as_openai, load_tools, local_openai_tools
import sys
from paths import LA
sys.path.insert(0, str(LA))
import local_scenarios as L  # noqa: E402


def _lang(rng):
    x = rng.random()
    acc = 0.0
    for lang, p in LANG_MIX:
        acc += p
        if x <= acc:
            return lang
    return "en"


def _tool_schema(t: dict) -> dict:
    if "function" in t:
        return t["function"]
    return t


def _fill(prop: dict, key: str, rng, now, spoken: list[str], lang: str):
    typ = prop.get("type")
    if "enum" in prop:
        return rng.choice(prop["enum"])
    if typ == "boolean":
        return rng.choice([True, False])
    if typ == "integer":
        lo = int(prop.get("minimum") or 1)
        hi = int(prop.get("maximum") or max(lo + 5, 8))
        return rng.randint(lo, hi)
    if typ == "number":
        lo = float(prop.get("minimum") or 1)
        hi = float(prop.get("maximum") or lo + 20)
        return round(rng.uniform(lo, hi), 1)
    if typ == "array":
        inner = (prop.get("items") or {}).get("type", "string")
        n = rng.randint(2, 3)
        if inner == "string":
            pool = ["apples", "奶茶", "sketchbook", "green tea", "手电筒", "postcards"]
            return rng.sample(pool, min(n, len(pool)))
        return [_fill({"type": inner}, key, rng, now, spoken, lang) for _ in range(n)]
    if typ == "object":
        props = prop.get("properties") or {}
        req = prop.get("required") or list(props)
        return {k: _fill(props[k], k, rng, now, spoken, lang) for k in req if k in props}
    # string
    if key.endswith("date") or "date" in key:
        d = (now.date() if hasattr(now, "date") else now)
        from datetime import timedelta
        return (now + timedelta(days=rng.randint(1, 21))).strftime("%Y-%m-%d")
    if key.endswith("time") or "start_time" in key or key.endswith("_time"):
        return rng.choice(["09:00", "10:30", "14:00", "16:15", "18:45", "19:30"])
    if re.search(r"(^|_)ids?$", key) or key.endswith("_id"):
        val = rng.choice(["BK-", "SLOT-", "ID-", "ORD-"]) + str(rng.randint(1000, 9999))
        spoken.append(val)
        return val
    if "name" in key or "contact" in key:
        return rng.choice(["Mina", "Omar", "小周", "Ava Lin", "Felix", "婷婷"])
    if "query" in key or "notes" in key:
        return rng.choice(["weekend slot", "near the river", "要靠窗", "quiet table", "beginner class"])
    return rng.choice(["standard", "regular", "普通", "default"])


def valid_call(tool: dict, rng, now, lang: str):
    fn = _tool_schema(tool)
    props = (fn.get("parameters") or fn.get("properties") and {"properties": fn["properties"], "required": fn.get("required", [])})
    if "parameters" in fn:
        sch = fn["parameters"]
    else:
        sch = {"properties": fn.get("properties", {}), "required": fn.get("required", [])}
    props, req = sch.get("properties") or {}, sch.get("required") or []
    spoken = []
    args = {}
    for k in req:
        args[k] = _fill(props[k], k, rng, now, spoken, lang)
    # a couple of optional fields sometimes
    opts = [k for k in props if k not in args]
    if opts and rng.random() < 0.4:
        k = rng.choice(opts)
        args[k] = _fill(props[k], k, rng, now, spoken, lang)
    return {"name": fn["name"], "arguments": args}, spoken


FLAG = {
    "en": "I can't use {param}={value} for {tool}: {reason}. Please give a valid {param}.",
    "zh": "这个{param}的值「{value}」不符合{tool}的要求：{reason}。请换一个有效的{param}。",
    "mix": "这个{param} ({value}) 不符合 {tool} 的要求：{reason}. 麻烦换一个 valid value.",
}
USER = {
    "en": "please {verb} with {param} set to {value}{extra}",
    "zh": "帮我{verb}，把{param}设成{value}{extra}",
    "mix": "帮我{verb}一下, {param}就用{value}{extra}",
}
REASON = {
    "enum": {"en": "that option isn't allowed", "zh": "不在允许的选项里", "mix": "不在 allowed options 里"},
    "range": {"en": "it's outside the allowed range", "zh": "超出允许范围", "mix": "超出 allowed range"},
    "type": {"en": "it's the wrong type", "zh": "类型不对", "mix": "type 不对"},
    "date": {"en": "that isn't a valid calendar date", "zh": "不是有效日期", "mix": "不是 valid date"},
    "id": {"en": "that id format isn't accepted", "zh": "这个编号格式无效", "mix": "这个 id format 无效"},
}


def _corrupt(args, props, rng):
    """Return (param, bad_value, reason_key) or None."""
    keys = list(args)
    rng.shuffle(keys)
    for k in keys:
        p = props[k]
        typ = p.get("type")
        if "enum" in p:
            bad = "not-an-option"
            if bad not in p["enum"]:
                return k, bad, "enum"
        if typ in ("integer", "number"):
            hi = p.get("maximum")
            lo = p.get("minimum")
            if hi is not None:
                return k, int(hi) + 50, "range"
            if lo is not None:
                return k, int(lo) - 20, "range"
            return k, 99999, "range"
        if typ == "string" and (k.endswith("date") or "date" in k):
            return k, rng.choice(["31-02-2026", "2026/13/40", "not-a-date"]), "date"
        if typ == "string" and re.search(r"(^|_)ids?$", k):
            return k, "???", "id"
        if typ == "boolean":
            return k, "yes", "type"
        if typ == "string" and "enum" not in p:
            return k, "", "type"  # skip empty — treat as type/format? skip
    return None


def build_error_param(n: int, rng) -> list[dict]:
    tools = load_tools()
    openai = as_openai(tools)
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 8:
        attempts += 1
        lang = _lang(rng)
        now, system, _ = profile(rng, lang)
        t = rng.choice(tools)
        # skip if no corruptible field
        fn = t
        sch = {"properties": t["properties"], "required": t["required"]}
        call, spoken = valid_call({"function": {"name": t["name"], "parameters": sch}}, rng, now, lang)
        hit = _corrupt(call["arguments"], t["properties"], rng)
        if not hit:
            continue
        k, bad, rkey = hit
        # put the bad value in the *user* request; gold is a flag, no call
        extra_bits = []
        for ak, av in call["arguments"].items():
            if ak == k:
                continue
            if isinstance(av, (str, int, float)) and not isinstance(av, bool):
                extra_bits.append(f", {ak}={av}")
        extra = "".join(extra_bits[:3])
        user = USER[lang].format(verb=t["name"].replace("_", " "), param=k, value=bad, extra=extra)
        # mention id spoken values so we don't trip invented_id on other fields (no call anyway)
        if spoken:
            user = user + (" (ref " + ", ".join(spoken) + ")" if lang == "en" else "（编号 " + ", ".join(spoken) + "）")
        flag = FLAG[lang].format(param=k, value=bad, tool=t["name"], reason=REASON[rkey][lang])
        if lang_ok(user, lang) or short_text_ok(flag, 240):
            continue
        rows.append({
            "category": "error_param", "lang": lang, "system": system, "now": now.isoformat(),
            "tools": openai_subset(openai, [t["name"]], rng, 3, 6),
            "out": {"user": user, "flag_reply": flag, "bad_param": k, "bad_value": bad, "reason": rkey},
            "source": "v4prog", "generator": "programmatic",
        })
    return rows


def openai_subset(all_tools, need_names, rng, lo, hi):
    by = {t["function"]["name"]: t for t in all_tools}
    chosen = [by[n] for n in need_names if n in by]
    others = [t for t in all_tools if t["function"]["name"] not in need_names]
    rng.shuffle(others)
    k = rng.randint(lo, hi) - len(chosen)
    chosen.extend(others[:max(0, k)])
    rng.shuffle(chosen)
    return chosen


def mention(val, lang):
    if isinstance(val, list):
        return "、".join(map(str, val)) if lang != "en" else ", ".join(map(str, val))
    return str(val)


def build_parallel(n: int, rng) -> list[dict]:
    tools = load_tools()
    harmless = [t for t in tools if not t["consequential"]]
    openai = as_openai(tools)
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 8:
        attempts += 1
        lang = _lang(rng)
        now, system, _ = profile(rng, lang)
        pair = rng.sample(harmless, 2)
        calls, spokens = [], []
        for t in pair:
            sch = {"properties": t["properties"], "required": t["required"]}
            c, sp = valid_call({"function": {"name": t["name"], "parameters": sch}}, rng, now, lang)
            calls.append(c)
            spokens.extend(sp)
        e = format_gate(calls, as_openai(pair), spokens)
        if e:
            continue
        # user mentions both tasks and ids
        bits = []
        for c in calls:
            args = ", ".join(f"{k}={mention(v, lang)}" for k, v in list(c["arguments"].items())[:4])
            bits.append(f"{c['name']} ({args})")
        if lang == "en":
            user = "please do both of these: " + "; and ".join(bits)
        elif lang == "zh":
            user = "这两件事一起帮我办：" + "；另外".join(bits)
        else:
            user = "帮我一起做这两件: " + "; 还有 ".join(bits)
        if spokens:
            user += " " + " ".join(spokens)
        if lang_ok(user, lang):
            continue
        rows.append({
            "category": "parallel_clean", "lang": lang, "system": system, "now": now.isoformat(),
            "tools": openai_subset(openai, [c["name"] for c in calls], rng, 4, 8),
            "out": {"user": user, "calls": calls},
            "source": "v4prog", "generator": "programmatic",
        })
    return rows


def render_prog(item: dict) -> list[dict]:
    o = item["out"]
    if item["category"] == "error_param":
        msgs = [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": o["user"]},
            {"role": "assistant", "content": o["flag_reply"]},
        ]
        return [{"messages": msgs, "tools": json.dumps(item["tools"], ensure_ascii=False),
                 "source": "v4prog", "category": "error_param", "lang": item["lang"], "generator": "programmatic"}]
    calls = o["calls"]
    msgs = [
        {"role": "system", "content": item["system"]},
        {"role": "user", "content": o["user"]},
        {"role": "assistant", "content": "",
         "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls]},
    ]
    return [{"messages": msgs, "tools": json.dumps(item["tools"], ensure_ascii=False),
             "source": "v4prog", "category": "parallel_clean", "lang": item["lang"], "generator": "programmatic"}]


def main():
    rng = random.Random(SEED)
    err = build_error_param(TARGET["error_param"], rng)
    par = build_parallel(TARGET["parallel_clean"], rng)
    work("prog_error_param.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in err) + "\n")
    work("prog_parallel.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in par) + "\n")
    print(json.dumps({"error_param": len(err), "parallel_clean": len(par),
                      "error_lang": _count_lang(err), "parallel_lang": _count_lang(par)}), flush=True)


def _count_lang(rows):
    from collections import Counter
    return dict(Counter(r["lang"] for r in rows))


if __name__ == "__main__":
    main()
