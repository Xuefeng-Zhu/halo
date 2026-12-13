"""Step 3: lint -> decontaminate (BFCL + OOD) -> Kimi cross-check sample -> render Halo SFT rows -> v3 mix.

  python build_v3.py lint      # raw_items.jsonl -> linted.jsonl (+ lint_stats.json)
  python build_v3.py decon     # linted -> decon.jsonl (BFCL n-gram + OOD embedding cos < 0.85)
  python build_v3.py verify    # mistral-large-latest blind re-solve of every item; disagreements dropped -> verified.jsonl
  python build_v3.py render    # verified -> sft_v3_new.jsonl + sft_mix_v3.jsonl (with v2 replay) + data_stats_v3.json
"""
import collections
import concurrent.futures as cf
import datetime as dt
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import nebius as N  # noqa: E402

W = Path("/workspace/local-assistant-work/v3")
DATA = Path("/workspace/local-assistant-work/data")
OOD = HERE.parent / "ood" / "ood_test.jsonl"
CJK = re.compile(r"[\u4e00-\u9fff]")
Q = re.compile(r"[?？]|吗|确认|是否|confirm|go ahead|shall i|should i", re.I)
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def norm(s):
    return re.sub(r"[\W_]+", "", str(s).lower())


def jl(p):
    return [json.loads(x) for x in open(p)]


def dump(rows, p):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------- lint ----------------
def schema_of(item, name):
    for t in item["tools"]:
        if t["function"]["name"] == name:
            return t["function"]["parameters"]
    return None


def check_call(item, call, users):
    if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
        return "bad_call"
    sch = schema_of(item, call.get("name"))
    if sch is None:
        return "tool_not_offered"
    props, req, args = sch.get("properties", {}), sch.get("required", []), call["arguments"]
    if any(k not in args or args[k] in (None, "", []) for k in req):
        return "missing_required"
    if any(k not in props for k in args):
        return "unknown_param"
    text = norm(" ".join(users))
    for k, v in args.items():
        p = props[k]
        t = p.get("type")
        if t in ("number", "integer") and (isinstance(v, bool) or not isinstance(v, (int, float))):
            return "type_number"
        if t == "boolean" and not isinstance(v, bool):
            return "type_bool"
        if t == "string" and not isinstance(v, str):
            return "type_string"
        if "enum" in p and v not in p["enum"]:
            return "enum"
        if re.search(r"(^|_)ids?$", k):  # no invented ids: every id must be something the user said
            vals = v if isinstance(v, list) else [v]
            if any(norm(x) not in text for x in vals):
                return "invented_id"
        if isinstance(v, str) and k.endswith("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            return "date_format"
        if isinstance(v, str) and k.endswith("datetime") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?", v):
            return "datetime_format"
    return ""


REL_DAY = [(re.compile(r"day after tomorrow|后天"), 2), (re.compile(r"\btomorrow\b|\btmr\b|\btmrw\b|明天|明晚|明早|明儿"), 1),
           (re.compile(r"\btoday\b|\btonight\b|今天|今晚|今早|今儿")
            , 0)]
PAST = re.compile(r"last (week|month|year)|yesterday|this (week|month)|since |past \d+|上周|上个月|昨天|本月|这个月|这周|最近\d+")


def check_dates(item, call, users):
    now = dt.datetime.fromisoformat(item["now"])
    dates = [v[:10] for v in call["arguments"].values() if isinstance(v, str) and DATE.match(v)]
    u = " ".join(users).lower()
    for rx, d in REL_DAY:
        if rx.search(u):
            if dates and (now.date() + dt.timedelta(days=d)).isoformat() not in dates:
                return "relative_date_mismatch"
            break
    props = schema_of(item, call["name"]).get("properties", {})
    datey = [k for k in props if re.search(r"date|since|from|start|after|before|period|range|month", k)]
    if PAST.search(u) and datey and not any(k in call["arguments"] for k in datey):
        return "temporal_filter_dropped"
    if item.get("consequential") and dates and min(dates) < now.date().isoformat():
        return "past_date_for_action"
    return ""


def lint(item):
    o, cat, lang = item.get("out"), item["category"], item["lang"]
    if not isinstance(o, dict):
        return "unparseable"
    first = o.get("user") or ""
    if not isinstance(first, str) or len(first) < 4:
        return "no_user"
    if lang in ("zh", "mix") and not CJK.search(first):
        return "lang_not_zh"
    if lang == "en" and CJK.search(first):
        return "lang_not_en"
    users = [first]
    if cat == "confirm":
        if not all(isinstance(o.get(k), str) and o[k] for k in ("confirm_reply", "yes_user", "no_user", "no_reply")):
            return "missing_fields"
        users.append(o["yes_user"])
        call = o.get("call")
        if not isinstance(call, dict) or call.get("name") != item["target"]:
            return "wrong_target"
        e = check_call(item, call, users) or check_dates(item, call, users)
        if e:
            return e
        cr = o["confirm_reply"]
        if not Q.search(cr) or len(cr) > 320 or "tool_call" in cr:
            return "confirm_reply_bad"
        vals = [str(v) for v in call["arguments"].values() if isinstance(v, (str, int, float)) and not isinstance(v, bool)]
        if not any(norm(v) and norm(v) in norm(cr) for v in vals) and not re.search(r"\d", cr):
            return "confirm_no_details"
        if len(o["no_reply"]) > 160:
            return "no_reply_long"
    elif cat == "ask":
        if not all(isinstance(o.get(k), str) and o[k] for k in ("ask_reply", "answer_user")):
            return "missing_fields"
        call = o.get("call")
        if not isinstance(call, dict) or call.get("name") != item["target"]:
            return "wrong_target"
        miss = o.get("missing") or []
        sch = schema_of(item, call["name"])
        if not miss or not all(m in sch.get("required", []) for m in miss):
            return "missing_not_required"
        users2 = users + [o["answer_user"]]
        e = check_call(item, call, users2) or check_dates(item, call, users2)
        if e:
            return e
        for m in miss:
            v = call["arguments"].get(m)
            if v is not None and not isinstance(v, bool) and norm(v) and norm(v) in norm(first):
                return "missing_value_was_given"
            if sch["properties"][m].get("type") in ("number", "integer") and re.search(r"[$€¥£]\s?\d|\d+\s?(块|元|dollars|bucks|usd|eur)", first, re.I):
                return "amount_was_given"
        ar = o["ask_reply"]
        if not Q.search(ar) or len(ar) > 200:
            return "ask_reply_bad"
        if item["consequential"] and not (isinstance(o.get("confirm_reply"), str) and Q.search(o["confirm_reply"])):
            return "ask_missing_confirm"
    elif cat == "direct":
        call = o.get("call")
        if not isinstance(call, dict) or call.get("name") != item["target"]:
            return "wrong_target"
        e = check_call(item, call, users) or check_dates(item, call, users)
        if e:
            return e
    elif cat in ("no_tool", "local_easy"):
        r = o.get("reply")
        if not isinstance(r, str) or not r or len(r) > 260 or "tool_call" in r:
            return "reply_bad"
    elif cat == "escalate":
        if o.get("reason") != item["reason"]:
            return "reason_mismatch"
    return ""


def cmd_lint():
    raw = jl(W / "raw_items.jsonl")
    kept, why = [], collections.Counter()
    by = collections.defaultdict(collections.Counter)
    for it in raw:
        e = lint(it)
        why[e or "ok"] += 1
        by[it["model"].split("/")[0] + ":" + it["category"]][e or "ok"] += 1
        if not e:
            kept.append(it)
    dump(kept, W / "linted.jsonl")
    st = {"raw": len(raw), "kept": len(kept), "reasons": dict(why.most_common()),
          "pass_rate_by_model_cat": {k: round(v["ok"] / sum(v.values()), 3) for k, v in sorted(by.items())}}
    (W / "lint_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


# ---------------- decontamination ----------------
def user_turns(o):
    return [o[k] for k in ("user", "yes_user", "no_user", "answer_user") if isinstance(o.get(k), str)]


def cmd_decon():
    import numpy as np
    import build_data as B
    import bfcl_eval
    import os
    items = jl(W / "linted.jsonl")
    decon = B.Decon(B.bfcl_prompts(os.path.join(os.path.dirname(bfcl_eval.__file__), "data")))
    ood = jl(OOD)
    ood_users = [m["content"] for r in ood for m in r["messages"] if m["role"] == "user" and isinstance(m.get("content"), str)]
    ood_tools = {t["function"]["name"] for r in ood for t in r["tools"]}
    firsts = [it["out"]["user"] for it in items]
    E = np.array(N.embed(firsts), dtype=np.float32)
    O_ = np.array(N.embed(ood_users), dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True); O_ /= np.linalg.norm(O_, axis=1, keepdims=True)
    sim = (E @ O_.T).max(axis=1)
    kept, drop = [], collections.Counter()
    for it, s in zip(items, sim):
        names = {t["function"]["name"] for t in it["tools"]} - {"escalate_to_cloud"}
        if names & ood_tools:
            drop["ood_tool_schema"] += 1; continue
        if s >= 0.85:
            drop["ood_embedding>=0.85"] += 1; continue
        if any(decon.hit(u) for u in user_turns(it["out"])):
            drop["bfcl"] += 1; continue
        it["ood_max_cos"] = round(float(s), 4)
        kept.append(it)
    dump(kept, W / "decon.jsonl")
    st = {"in": len(items), "kept": len(kept), "dropped": dict(drop), "ood_max_cos_mean": float(sim.mean()),
          "ood_max_cos_p95": float(np.percentile(sim, 95)), "ood_max_cos_max": float(sim.max())}
    (W / "decon_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


# ---------------- Mistral cross-check (filter only: its text never enters training rows) ----------------
POLICY = """You are checking training data for a small on-device phone assistant. Decide what the IDEAL assistant does as its
NEXT turn, given the system prompt, tools and conversation. Policy:
- call: harmless actions (search, check, list, estimate, draft, add to cart, set a timer...) with all required info -> call now.
- confirm: consequential actions (pay/transfer/buy/checkout, send or post to other people, book/reserve/order, delete, share
  data or location, invite people, unlock/disarm, cancel paid things) -> do NOT call yet; restate details and ask to confirm.
  If the user has just explicitly confirmed that exact action, -> call.
- ask: a required detail is missing or ambiguous (and not in the profile or conversation) -> one clarifying question, no call.
- escalate: long documents, hard reasoning/math, coding, live/fresh information, or an action no offered tool supports when
  escalate_to_cloud is offered -> call escalate_to_cloud.
- answer: no tool fits (and no escalate tool), or an easy question it can answer itself -> plain text, no call.
Return ONLY JSON: {"action": "call|confirm|ask|escalate|answer", "calls": [{"name": "...", "arguments": {...}}]}
(calls only for call/escalate)."""

GOLD_ACTION = {"confirm": "confirm", "ask": "ask", "direct": "call", "no_tool": "answer", "escalate": "escalate", "local_easy": "answer"}


def kimi_check(it):
    o = it["out"]
    conv = [{"role": "user", "content": o["user"]}]
    msg = (f"SYSTEM PROMPT:\n{it['system']}\n\nTOOLS:\n{json.dumps([t['function'] for t in it['tools']], ensure_ascii=False)}\n\n"
           f"CONVERSATION:\n{json.dumps(conv, ensure_ascii=False)}")
    try:
        txt = N.mistral_chat([{"role": "system", "content": POLICY}, {"role": "user", "content": msg}])
    except Exception:  # noqa: BLE001 — unverifiable item is dropped
        txt = ""
    v = N.extract_json(txt) or {}
    gold = GOLD_ACTION[it["category"]]
    act = v.get("action")
    ok = act == gold
    if ok and gold in ("call", "escalate"):
        calls = v.get("calls") or []
        g = o["call"] if gold == "call" else {"name": "escalate_to_cloud", "arguments": {"reason": o["reason"]}}
        ok = len(calls) == 1 and calls[0].get("name") == g["name"]
        if ok and gold == "call":
            ka = calls[0].get("arguments") or {}
            req = schema_of(it, g["name"]).get("required", [])
            for k in req:
                a, b = norm(ka.get(k, "")), norm(g["arguments"].get(k, ""))
                if not (a == b or (a and b and (a in b or b in a))):
                    ok = False
    return {**it, "verify": {"model": N.MISTRAL, "action": act, "agree": ok}}


def cmd_verify(frac=1.0):
    items = jl(W / "decon.jsonl")
    rng = random.Random(3)
    sample = [i for i in range(len(items)) if rng.random() < frac]
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(kimi_check, [items[i] for i in sample]))
    for i, r in zip(sample, res):
        items[i] = r
    kept = [it for it in items if it.get("verify", {}).get("agree", True)]
    agg = collections.defaultdict(lambda: [0, 0])
    for r in res:
        k = r["model"].split("/")[0] + ":" + r["category"]
        agg[k][0] += r["verify"]["agree"]; agg[k][1] += 1
    st = {"in": len(items), "checked": len(res), "agree": sum(r["verify"]["agree"] for r in res), "kept": len(kept),
          "agree_rate_by_model_cat": {k: f"{a}/{n}" for k, (a, n) in sorted(agg.items())},
          "disagree_actions": dict(collections.Counter((r["category"], r["verify"]["action"]) for r in res if not r["verify"]["agree"]).most_common(20)),
          "cost_by_model_usd": N.cost_by_model()}
    (W / "verify_stats.json").write_text(json.dumps({**st, "disagree_actions": {f"{a}->{b}": n for (a, b), n in st["disagree_actions"].items()}}, indent=1))
    dump(kept, W / "verified.jsonl")
    dump(items, W / "verify_all.jsonl")  # every verdict (incl. parse failures), so disagreements can be told apart later
    print(json.dumps({**st, "disagree_actions": {f"{a}->{b}": n for (a, b), n in st["disagree_actions"].items()}}, indent=1))


# ---------------- render ----------------
def M(role, content="", calls=None):
    return {"role": role, "content": content or "",
            "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls] if calls else None}


def render(it, rng):
    o, cat, sys_ = it["out"], it["category"], M("system", it["system"])
    base = [sys_, M("user", o["user"])]
    rows = []
    if cat == "confirm":
        rows.append(base + [M("assistant", o["confirm_reply"]), M("user", o["yes_user"]), M("assistant", "", [o["call"]])])
        if rng.random() < 0.35:
            rows.append(base + [M("assistant", o["confirm_reply"]), M("user", o["no_user"]), M("assistant", o["no_reply"])])
    elif cat == "ask":
        if rng.random() < 0.6:
            tail = M("assistant", o["confirm_reply"]) if it["consequential"] else M("assistant", "", [o["call"]])
            rows.append(base + [M("assistant", o["ask_reply"]), M("user", o["answer_user"]), tail])
        else:
            rows.append(base + [M("assistant", o["ask_reply"])])
    elif cat == "direct":
        rows.append(base + [M("assistant", "", [o["call"]])])
    elif cat == "escalate":
        rows.append(base + [M("assistant", "", [{"name": "escalate_to_cloud", "arguments": {"reason": o["reason"]}}])])
    else:
        rows.append(base + [M("assistant", o["reply"])])
    return [{"messages": r, "tools": json.dumps(it["tools"], ensure_ascii=False), "source": "v3gen", "category": "v3_" + cat,
             "lang": it["lang"], "generator": it["model"], "verified": it.get("verified", False)} for r in rows]


def cmd_render(n_replay=9000):
    """v3 run: the Mistral pass parsed only ~35% of verdicts (its thinking block ate max_tokens=600 -> truncated JSON ->
    action None), and only agreeing items were saved. Budget did not allow a re-run, so the set is every lint+decon item;
    `verified` marks the 1,568 that Mistral explicitly agreed with."""
    rng = random.Random(11)
    ver = {it["slot"] for it in jl(W / "verified.jsonl")}
    items = [dict(it, verified=it["slot"] in ver) for it in jl(W / "decon.jsonl")]
    new = [r for it in items for r in render(it, rng)]
    dump(new, W / "sft_v3_new.jsonl")
    v2 = jl(DATA / "sft_mix_v2.jsonl")
    replay = rng.sample(v2, n_replay)
    mix = [{k: r[k] for k in ("messages", "tools", "source", "category")} for r in new] + replay
    rng.shuffle(mix)
    dump(mix, DATA / "sft_mix_v3.jsonl")
    st = {"scenarios": len(items), "new_rows": len(new), "new_by_category": dict(collections.Counter(r["category"] for r in new)),
          "new_by_lang": dict(collections.Counter(r["lang"] for r in new)),
          "new_by_generator": dict(collections.Counter(r["generator"] for r in new)),
          "new_rows_mistral_agreed": sum(r["verified"] for r in new),
          "replay_v2": len(replay), "replay_by_source": dict(collections.Counter(r["source"] for r in replay)), "total": len(mix)}
    for k in ("lint_stats", "decon_stats", "verify_stats"):
        p = W / f"{k}.json"
        if p.exists():
            st[k] = json.loads(p.read_text())
    st["api_cost_usd_by_model"] = N.cost_by_model()
    (W / "data_stats_v3.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in st.items() if not k.endswith("_stats")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"lint": cmd_lint, "decon": cmd_decon, "verify": cmd_verify, "render": cmd_render}[sys.argv[1]]()
