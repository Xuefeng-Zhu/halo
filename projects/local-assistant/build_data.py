"""Build the SFT mix (Qwen3.5 native tool format, Halo SFT JSONL) + local-assistant test set.

Sources (raw files under --raw, downloaded with huggingface_hub):
  xLAM-60k (cc-by-4.0), ToolACE (apache-2.0), When2Call SFT (cc-by-4.0), local synthetic (local_scenarios.py).
NEVER trains on BFCL: every training user turn is checked against all BFCL v4 prompts
(exact normalized match, or >=50% of its word 8-grams shared with one BFCL prompt) and dropped on a hit.

Row format (one JSON per line):
  {"messages": [{"role","content","tool_calls"}...], "tools": "<JSON list of OpenAI tool schemas>", "source", "category"}
Tool-call `arguments` are JSON text; Halo parses them into the mapping the Qwen3.5 template needs.
Assistant turns carry no preamble before calls (concise targets, fewer output tokens).
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import local_scenarios as L  # noqa: E402

TYPE_MAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number",
            "number": "number", "bool": "boolean", "boolean": "boolean", "dict": "object", "object": "object",
            "list": "array", "array": "array", "tuple": "array", "any": "string", "set": "array", "none": "null"}
NAME_RE = re.compile(r"[^A-Za-z0-9_.\-]")


def py_type_to_schema(t: str) -> dict:
    t = (t or "string").strip()
    t = re.sub(r",\s*optional$", "", t, flags=re.I).strip()
    m = re.match(r"^(List|list|Set|set|Tuple|tuple)\[(.*)\]$", t)
    if m:
        inner = m.group(2).split(",")[0].strip()
        return {"type": "array", "items": py_type_to_schema(inner)}
    if re.match(r"^(Dict|dict)\[", t):
        return {"type": "object"}
    if t.startswith("Union") or t.startswith("Optional"):
        inner = re.findall(r"\[(.*)\]", t)
        return py_type_to_schema(inner[0].split(",")[0]) if inner else {"type": "string"}
    return {"type": TYPE_MAP.get(t.lower(), "string")}


def fix_schema(s):
    """Recursively map python-ish type names ('dict', 'float', 'List[str]') to JSON schema."""
    if isinstance(s, dict):
        out = {}
        for k, v in s.items():
            if k == "type" and isinstance(v, str):
                conv = py_type_to_schema(v)
                out.update(conv)
                if "items" in conv and "items" in s:
                    out["items"] = fix_schema(s["items"])
            elif k in ("properties",) and isinstance(v, dict):
                out[k] = {pk: fix_schema(pv) for pk, pv in v.items()}
            elif k == "items":
                out.setdefault("items", fix_schema(v))
            elif k == "required" and v is None:
                continue
            else:
                out[k] = fix_schema(v) if isinstance(v, (dict, list)) else v
        return out
    if isinstance(s, list):
        return [fix_schema(x) for x in s]
    return s


def clean_name(n: str) -> str:
    return NAME_RE.sub("_", n.strip())


def openai_tool(name, desc, params):
    params = fix_schema(params or {"type": "object", "properties": {}})
    params["type"] = "object"
    params.setdefault("properties", {})
    return {"type": "function", "function": {"name": clean_name(name), "description": desc or "", "parameters": params}}


def tc(calls):
    return [{"type": "function", "function": {"name": clean_name(c["name"]), "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls]


def m(role, content="", calls=None):
    return {"role": role, "content": content or "", "tool_calls": tc(calls) if calls else None}


# ---------------- sources ----------------
def load_xlam(path):
    rows = []
    for r in json.load(open(path)):
        tools_raw = json.loads(r["tools"])
        tools = []
        for t in tools_raw:
            props, req = {}, []
            for pn, pv in (t.get("parameters") or {}).items():
                typ = pv.get("type", "str")
                sch = py_type_to_schema(typ)
                sch["description"] = pv.get("description", "")
                if pv.get("default") not in (None, ""):
                    sch["default"] = pv["default"]
                props[pn] = sch
                if "optional" not in typ.lower():
                    req.append(pn)
            tools.append(openai_tool(t["name"], t.get("description", ""), {"type": "object", "properties": props, "required": req}))
        answers = json.loads(r["answers"])
        if not answers:
            continue
        n = len(answers)
        cat = "xlam_single" if n == 1 else ("xlam_parallel" if len({a["name"] for a in answers}) == 1 else "xlam_parallel_multiple")
        rows.append({"source": "xlam", "category": cat, "tools": tools,
                     "messages": [m("user", r["query"]), m("assistant", "", answers)]})
    return rows


def split_top(s: str):
    parts, depth, cur, q = [], 0, "", None
    for ch in s:
        if q:
            cur += ch
            if ch == q and not cur.endswith("\\" + q):
                q = None
            continue
        if ch in "\"'":
            q = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return [p.strip() for p in parts]


def parse_pycalls(s: str):
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]") and "(" in s):
        return None
    calls = []
    for piece in split_top(s[1:-1]):
        i = piece.find("(")
        if i <= 0 or not piece.endswith(")"):
            return None
        name = piece[:i].strip()
        try:
            node = ast.parse("f" + piece[i:], mode="eval").body
            args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
            if node.args:
                return None
        except Exception:
            return None
        calls.append({"name": name, "arguments": args})
    return calls


def load_toolace(path):
    rows, bad = [], 0
    for r in json.load(open(path)):
        sysm = r["system"]
        j = sysm.find("[", sysm.find("invoke:"))
        try:
            tools_raw = json.JSONDecoder().raw_decode(sysm[j:])[0]
        except Exception:
            bad += 1; continue
        tools = [openai_tool(t["name"], t.get("description", ""), t.get("parameters")) for t in tools_raw]
        msgs, ok, ncalls = [], True, 0
        for turn in r["conversations"]:
            role, val = turn["from"], turn["value"]
            if role == "assistant":
                calls = parse_pycalls(val)
                if calls is not None:
                    msgs.append(m("assistant", "", calls)); ncalls = max(ncalls, len(calls))
                else:
                    if val.strip().startswith("[") and "(" in val[:80]:
                        ok = False; break
                    if len(val) > 1500:  # very long chatty answers -> skip (concise targets)
                        ok = False; break
                    msgs.append(m("assistant", val.strip()))
            elif role == "tool":
                msgs.append(m("tool", val))
            elif role == "user":
                msgs.append(m("user", val))
            else:
                ok = False; break
        if not ok or not msgs or msgs[-1]["role"] != "assistant":
            bad += 1; continue
        cat = "toolace_multiturn" if len(msgs) > 2 else ("toolace_text" if not ncalls else ("toolace_single" if ncalls == 1 else "toolace_parallel"))
        rows.append({"source": "toolace", "category": cat, "tools": tools, "messages": msgs})
    print("toolace dropped", bad, file=sys.stderr)
    return rows


def load_when2call(path):
    rows = []
    for line in open(path):
        r = json.loads(line)
        tools = []
        for t in r["tools"]:
            t = json.loads(t) if isinstance(t, str) else t
            tools.append(openai_tool(t["name"], t.get("description", ""), t.get("parameters")))
        msgs = [m(x["role"], x["content"]) for x in r["messages"]]
        a = msgs[-1]["content"].lower()
        cat = "w2c_ask" if "?" in a else "w2c_decline"
        rows.append({"source": "when2call", "category": cat, "tools": tools, "messages": msgs})
    return rows


# ---------------- BFCL decontamination ----------------
def norm_words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def bfcl_prompts(bfcl_dir):
    out = []
    for f in glob.glob(os.path.join(bfcl_dir, "BFCL_v4_*.json")):
        txt = open(f).read()
        try:
            entries = [json.loads(x) for x in txt.splitlines() if x.strip()]
        except json.JSONDecodeError:
            entries = json.loads(txt)
            entries = entries if isinstance(entries, list) else []
        for e in entries:
            if not isinstance(e, dict):
                continue
            for turn in e.get("question") or []:
                for msg in (turn if isinstance(turn, list) else [turn]):
                    if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                        out.append(msg["content"])
    return out


class Decon:
    N = 8

    def __init__(self, prompts):
        self.exact = {" ".join(norm_words(p)) for p in prompts}
        self.raw = {p.strip() for p in prompts}
        self.index = collections.defaultdict(set)
        for i, p in enumerate(prompts):
            w = norm_words(p)
            for k in range(len(w) - self.N + 1):
                self.index[" ".join(w[k:k + self.N])].add(i)

    def hit(self, text):
        w = norm_words(text)
        if text.strip() in self.raw:
            return True
        if len(w) >= 4 and " ".join(w) in self.exact:  # short / non-Latin prompts normalise to ~nothing
            return True
        grams = [" ".join(w[k:k + self.N]) for k in range(len(w) - self.N + 1)]
        if not grams:
            return False
        cnt = collections.Counter(i for g in grams for i in self.index.get(g, ()))
        return bool(cnt) and max(cnt.values()) / len(grams) >= 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/workspace/local-assistant-work/raw")
    ap.add_argument("--out", default="/workspace/local-assistant-work/data")
    ap.add_argument("--bfcl", default="")
    ap.add_argument("--n-xlam", type=int, default=24000)
    ap.add_argument("--n-w2c", type=int, default=3500)
    ap.add_argument("--n-local", type=int, default=8000)
    ap.add_argument("--n-test", type=int, default=180)
    a = ap.parse_args()
    rng = random.Random(0)
    os.makedirs(a.out, exist_ok=True)
    if not a.bfcl:
        import bfcl_eval
        a.bfcl = os.path.join(os.path.dirname(bfcl_eval.__file__), "data")
    decon = Decon(bfcl_prompts(a.bfcl))
    print("bfcl prompts indexed", len(decon.exact), file=sys.stderr)

    src = {
        "xlam": load_xlam(f"{a.raw}/xlam-function-calling-60k/xlam_function_calling_60k.json"),
        "toolace": load_toolace(f"{a.raw}/ToolACE/data.json"),
        "when2call": load_when2call(f"{a.raw}/When2Call/train/when2call_train_sft.jsonl"),
        "local": [{**r, "tools": r["tools"]} for r in L.generate(a.n_local, "train", seed=1234)],
    }
    stats = {}
    clean = {}
    for name, rows in src.items():
        seen, kept, contam, dup = set(), [], 0, 0
        for r in rows:
            users = [x["content"] for x in r["messages"] if x["role"] == "user"]
            if any(decon.hit(u) for u in users):
                contam += 1; continue
            key = (" ".join(norm_words(" | ".join(users))), json.dumps(sorted(t["function"]["name"] for t in r["tools"])))
            if key in seen:
                dup += 1; continue
            seen.add(key); kept.append(r)
        clean[name] = kept
        stats[name] = {"raw": len(rows), "bfcl_contaminated_dropped": contam, "duplicates_dropped": dup, "clean": len(kept),
                       "categories_clean": dict(collections.Counter(r["category"] for r in kept))}

    # mix: xLAM keeps every multi-call row first (parallel is the 4B's weak spot), then singles
    xl = clean["xlam"]; rng.shuffle(xl)
    multi = [r for r in xl if r["category"] != "xlam_single"]
    single = [r for r in xl if r["category"] == "xlam_single"]
    n_multi = min(len(multi), int(a.n_xlam * 0.55))
    xlam_pick = multi[:n_multi] + single[: a.n_xlam - n_multi]
    w2c = clean["when2call"]; rng.shuffle(w2c)
    mix = xlam_pick + clean["toolace"] + w2c[: a.n_w2c] + clean["local"]
    rng.shuffle(mix)
    stats["mix"] = dict(collections.Counter(r["source"] for r in mix))
    stats["mix_categories"] = dict(collections.Counter(r["category"] for r in mix))
    stats["mix_total"] = len(mix)

    def dump(rows, path):
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"], "tools": json.dumps(r["tools"], ensure_ascii=False),
                                    "source": r["source"], "category": r["category"]}, ensure_ascii=False) + "\n")

    dump(mix, f"{a.out}/sft_mix.jsonl")
    test = L.generate(a.n_test, "test", seed=98765)
    with open(f"{a.out}/local_assistant_test.jsonl", "w") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["local_test"] = {"n": len(test), "categories": dict(collections.Counter(r["category"] for r in test)),
                          "languages": dict(collections.Counter(r["lang"] for r in test))}
    stats["local_train_languages"] = dict(collections.Counter(r.get("lang", "en") for r in clean["local"]))
    json.dump(stats, open(f"{a.out}/data_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
