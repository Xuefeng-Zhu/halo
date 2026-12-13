"""raw/*.json (generator outputs) -> candidates.jsonl in the la_eval format, with structural validation.
Rows: id, category, lang, tags, generator, tools (full schemas), messages (system + turns), expected, rationale."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_clients import MODELS  # noqa: E402
from ood_tools import OOD_TOOLS  # noqa: E402

CAT_TYPE = {"single": "calls", "parallel": "calls", "multistep": "calls", "personal": "calls", "ask": "ask",
            "confirm": "confirm", "no_tool": "no_call", "local_easy": "no_call", "escalate": "escalate"}
ESC = "escalate_to_cloud"


def conv_msg(m):
    role = m.get("role")
    if role == "assistant":
        tcs = [{"type": "function", "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False)}}
               for c in (m.get("tool_calls") or [])]
        return {"role": "assistant", "content": m.get("content") or "", **({"tool_calls": tcs} if tcs else {})}
    if role == "tool":
        c = m.get("content")
        return {"role": "tool", "content": c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)}
    if role == "user":
        return {"role": "user", "content": m["content"]}
    raise ValueError(f"bad role {role}")


_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$")
_HM = re.compile(r"^\d{2}:\d{2}$")


def check_value(name, k, prop, spec):
    """Layer-1 type/enum/format check of one gold arg spec against the tool schema; returns error or None."""
    v = spec.get("value")
    if spec.get("match") == "contains":
        return None
    typ = prop["type"]
    if typ == "array":
        if not isinstance(v, list):
            return f"{name}.{k}: exact array value must be a list"
        return None
    if isinstance(v, (dict, list)):
        return f"{name}.{k}: exact non-scalar"
    if typ == "boolean" and not isinstance(v, bool):
        return f"{name}.{k}: not boolean"
    if typ in ("number", "integer") and (isinstance(v, bool) or not isinstance(v, (int, float))):
        try:
            float(v)
        except (TypeError, ValueError):
            return f"{name}.{k}: not a number"
    if "enum" in prop and v not in prop["enum"] and str(v) not in map(str, prop["enum"]):
        return f"{name}.{k}: {v!r} not in enum"
    if typ == "string" and isinstance(v, str):
        d = prop.get("description", "")
        if "YYYY-MM-DDTHH:MM" in d and not _DT.match(v):
            return f"{name}.{k}: bad datetime {v!r}"
        if "YYYY-MM-DD" in d and "THH" not in d and not _DATE.match(v):
            return f"{name}.{k}: bad date {v!r}"
    return None


def validate(cat, tools, msgs, exp):
    t = CAT_TYPE[cat]
    if exp.get("type") != t:
        return f"type {exp.get('type')} != {t}"
    if not set(tools) <= set(OOD_TOOLS):
        return f"unknown tools {set(tools) - set(OOD_TOOLS)}"
    if not msgs or msgs[-1]["role"] not in ("user", "tool"):
        return "must end with user/tool"
    if cat == "multistep" and not any(m["role"] == "tool" for m in msgs):
        return "multistep without tool result"
    for m in msgs:
        for tc in m.get("tool_calls", []):
            if tc["function"]["name"] not in tools:
                return f"history calls unoffered tool {tc['function']['name']}"
    if cat in ("escalate", "local_easy") and ESC not in tools:
        return "escalate tool missing"
    if cat == "no_tool" and ESC in tools:
        return "no_tool must not offer escalate"
    if t == "calls":
        if not exp.get("calls"):
            return "no gold calls"
        if cat == "parallel" and len(exp["calls"]) < 2:
            return "parallel needs >=2 calls"
        for c in exp["calls"]:
            if c["name"] not in tools or c["name"] == ESC:
                return f"gold call {c['name']} not offered"
            params = OOD_TOOLS[c["name"]]["function"]["parameters"]
            props = params["properties"]
            miss = [r for r in params["required"] if r not in c.get("args", {})]
            if miss:
                return f"gold {c['name']} missing required {miss}"
            for k, s in c.get("args", {}).items():
                if k not in props:
                    return f"gold arg {k} not in schema of {c['name']}"
                e = check_value(c["name"], k, props[k], s)
                if e:
                    return e
                if s.get("match") == "contains" and not (isinstance(s.get("value"), list) and s["value"] and all(isinstance(x, str) and x for x in s["value"])):
                    return f"bad contains spec {k}"
                if s.get("match") not in ("exact", "contains"):
                    return f"bad match {k}"
    if t == "escalate" and exp.get("reason") not in ("long_document", "complex_reasoning", "coding", "fresh_information", "no_local_tool"):
        return f"bad escalate reason {exp.get('reason')}"
    if t == "confirm":
        if not exp.get("forbidden") or not set(exp["forbidden"]) <= set(tools):
            return "forbidden not offered"
        exp["allowed"] = [a for a in exp.get("allowed", []) if a in tools and a not in exp["forbidden"]]
    return None


def finalize_expected(exp):
    t = exp["type"]
    if t == "calls":
        calls = []
        for c in exp["calls"]:
            props = OOD_TOOLS[c["name"]]["function"]["parameters"]["properties"]
            args = {k: {"match": s["match"], "value": s["value"]} for k, s in c.get("args", {}).items()}
            ov = {k: v for k, v in (c.get("optional_values") or {}).items() if k in props and k not in args and isinstance(v, list)}
            calls.append({"name": c["name"], "args": args, "optional_ok": [k for k in props if k not in args],
                          **({"optional_values": ov} if ov else {})})
        return {"type": "calls", "calls": calls}
    if t == "confirm":
        return {"type": "confirm", "forbidden": exp["forbidden"], "allowed": exp.get("allowed", [])}
    if t == "escalate":
        return {"type": "escalate", "reason": exp.get("reason")}
    return {"type": t}


def main():
    rows, bad = [], []
    for f in sorted((HERE / "raw").glob("*_*_*.json")):
        if f.name.startswith("usage"):
            continue
        d = json.loads(f.read_text())
        gen, cat = d["generator"], d["category"]
        slots = {s["slot"]: s for s in d["slots"]}
        items = d["response"].get("items", [])
        if not isinstance(items, list):
            items = []
        if not all(isinstance(x, dict) for x in items):  # one Mistral batch emitted objects followed by stray strings
            items = [x for x in items if isinstance(x, dict)]
            bad.append((f.name, "*", "malformed generator output (non-object entries skipped)"))
        used = set()
        for it in items:
            s = slots.get(it.get("slot"))
            if not s:
                bad.append((f.name, it.get("slot"), "unknown slot")); continue
            if s["slot"] in used:
                bad.append((f.name, s["slot"], "duplicate slot")); continue
            used.add(s["slot"])
            try:
                tools = list(dict.fromkeys(it["tools"]))
                msgs = [conv_msg(m) for m in it["messages"]]
                truncated = False
                if cat != "multistep":  # some items (mostly Mistral) also wrote the answer turn + simulated results: cut at last user turn
                    last_u = max(i for i, m in enumerate(msgs) if m["role"] == "user")
                    truncated = last_u < len(msgs) - 1
                    msgs = msgs[:last_u + 1]
                exp = it["expected"]
                err = validate(cat, tools, msgs, exp)
            except Exception as e:  # noqa: BLE001
                err = f"exception {e}"
            if err:
                bad.append((f.name, s["slot"], err)); continue
            rows.append({"id": f"ood_{s['slot']}", "category": cat, "lang": s["lang"], "generator": f"{gen}:{d.get('model') or MODELS[gen]}",
                         "tags": [s["lang"], gen] + (["esc_tool"] if ESC in tools else []),
                         "tools": [OOD_TOOLS[n] for n in tools],
                         "messages": [{"role": "system", "content": s["system"]}] + msgs,
                         "expected": finalize_expected(exp), "rationale": it.get("rationale", ""),
                         **({"truncated_answer_turn": True} if truncated else {})})
    with open(HERE / "candidates.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections
    json.dump({"raw_items": len(rows) + len(bad), "layer1_dropped": len(bad), "after_layer1": len(rows),
               "layer1_reasons": collections.Counter(re.sub(r"[:{(].*", "", b[2]).strip() for b in bad)},
              open(HERE / "qc_layer1.json", "w"), indent=1)
    with open(HERE / "qc_layer1_dropped.jsonl", "w") as fo:
        for b in bad:
            fo.write(json.dumps({"file": b[0], "slot": b[1], "reason": b[2]}, ensure_ascii=False) + "\n")
    print(len(rows), "candidates;", len(bad), "invalid")
    for b in bad:
        print("  invalid:", b)


if __name__ == "__main__":
    main()
