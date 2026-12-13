"""v2 data: near-miss negatives + more When2Call declines + replay of the v1 mix (continued LoRA from v1-merged).

Near-miss negative = a real user request paired with tools that look related but cannot do it -> short plain-text
reply, no call (what BFCL 'irrelevance' and real phones need). Three kinds:
  drop     : xLAM/ToolACE single-call row with the called tool (and same-named siblings) removed; other tools in the
             row are usually from the same API family, i.e. near misses.
  swap     : the request paired with the tool set of a different row whose tool text is most similar (word overlap
             in a band, so related-looking but different), names checked against the needed function.
  local_zh : Chinese / zh-en local rows with the needed tool family removed (no escalate tool present).
All requests come from rows that already passed BFCL decontamination in build_data.py; re-checked here anyway.

  python build_v2.py   -> /workspace/local-assistant-work/data/sft_mix_v2.jsonl + data_stats_v2.json
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_data as B  # noqa: E402

RAW = "/workspace/local-assistant-work/raw"
OUT = "/workspace/local-assistant-work/data"
STOP = set("a an the of to for and or in on by with from get set is are be this that given specified provided "
           "retrieve retrieves returns return fetch fetches information data details specific api list using based "
           "id name type value default which".split())
CJK = re.compile(r"[\u4e00-\u9fff]")
FAMILIES = [{"set_alarm", "set_timer", "create_reminder", "create_calendar_event"},
            {"send_message", "send_email", "draft_email", "make_phone_call"},
            {"set_device_state", "set_thermostat"}, {"get_current_location", "share_location", "navigate_to"},
            {"create_note", "search_files"}]

EN = ["None of the available tools can do that, so I can't make a call for it.",
      "I can't do that with the tools I have: {names} don't cover this request.",
      "That's outside what the available functions do ({names}), so no call here.",
      "The provided functions ({names}) can't answer this. I'd need a different tool.",
      "Sorry, I don't have a tool for that. {names} handle something else."]
ZH = ["抱歉，现有的工具做不到这件事。", "我没有能完成这个请求的工具（{names} 都不适用）。",
      "这个超出了可用工具的范围，{names} 帮不上忙。", "抱歉，目前没有合适的工具来处理这个请求。"]


def words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 2 and w not in STOP}


def tool_words(tools):
    out = set()
    for t in tools:
        f = t["function"]
        out |= words(f["name"].replace("_", " ")) | words(f.get("description", ""))
    return out


def name_words(n):
    return set(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", n).lower().replace("_", " "))) - STOP


def close_name(a, b):
    x, y = name_words(a), name_words(b)
    return bool(x and y) and len(x & y) / len(x | y) >= 0.5


def reply(rng, tools, zh=False):
    names = ", ".join(t["function"]["name"] for t in tools[:3]) or "they"
    return rng.choice(ZH if zh else EN).format(names=names)


def main():
    rng = random.Random(7)
    decon = B.Decon(B.bfcl_prompts(__import__("os").path.join(__import__("os").path.dirname(__import__("bfcl_eval").__file__), "data")))
    src = B.load_xlam(f"{RAW}/xlam-function-calling-60k/xlam_function_calling_60k.json") + B.load_toolace(f"{RAW}/ToolACE/data.json")
    pool = []
    for r in src:
        us = [x for x in r["messages"] if x["role"] == "user"]
        calls = [c for x in r["messages"] if x["role"] == "assistant" for c in (x.get("tool_calls") or [])]
        if len(us) != 1 or len(r["messages"]) != 2 or len(calls) != 1 or decon.hit(us[0]["content"]):
            continue
        pool.append((us[0]["content"], calls[0]["function"]["name"], r["tools"]))
    rng.shuffle(pool)
    print("single-call pool", len(pool), file=sys.stderr)

    rows, kinds = [], collections.Counter()
    seen = set()

    def add(q, tools, kind, zh=False, sys_msg=None):
        key = q.strip().lower()
        if key in seen or not tools:
            return
        seen.add(key)
        msgs = ([B.m("system", sys_msg)] if sys_msg else []) + [B.m("user", q), B.m("assistant", reply(rng, tools, zh))]
        rows.append({"source": "nearmiss", "category": f"nearmiss_{kind}", "tools": tools, "messages": msgs})
        kinds[kind] += 1

    # drop: remove the needed tool (+ near-same names) from its own multi-tool row
    for q, fn, tools in pool:
        if kinds["drop"] >= 1700:
            break
        rest = [t for t in tools if t["function"]["name"] != fn and not close_name(t["function"]["name"], fn)]
        if len(tools) >= 2 and len(rest) >= 1 and len(rest) < len(tools):
            add(q, rest, "drop")

    # swap: most similar foreign tool set (band 0.12..0.5 Jaccard on content words)
    tw = [tool_words(t) for _, _, t in pool]
    for i, (q, fn, tools) in enumerate(pool[3000:], start=3000):
        if kinds["swap"] >= 1700:
            break
        best, bj = None, 0
        for j in rng.sample(range(len(pool)), 250):
            if j == i:
                continue
            ot = pool[j][2]
            if any(t["function"]["name"] == fn or close_name(t["function"]["name"], fn) for t in ot):
                continue
            a, b = tw[i], tw[j]
            jac = len(a & b) / max(1, len(a | b))
            if 0.12 <= jac <= 0.5 and jac > bj:
                best, bj = ot, jac
        if best:
            add(q, best, "swap")

    # local zh / mix: drop the needed tool family; skip rows offering escalate_to_cloud
    v1 = [json.loads(x) for x in open(f"{OUT}/sft_mix.jsonl")]
    nz = 0
    for r in v1:
        if r["source"] != "local" or r["category"] not in ("single", "home", "personal") or nz >= 900:
            continue
        tools = json.loads(r["tools"])
        if any(t["function"]["name"] == "escalate_to_cloud" for t in tools):
            continue
        u = [x for x in r["messages"] if x["role"] == "user"]
        a = [x for x in r["messages"] if x["role"] == "assistant" and x.get("tool_calls")]
        if len(u) != 1 or len(a) != 1 or not CJK.search(u[0]["content"]):
            continue
        need = {c["function"]["name"] for c in a[0]["tool_calls"]}
        fam = set(need)
        for f in FAMILIES:
            if need & f:
                fam |= f
        rest = [t for t in tools if t["function"]["name"] not in fam]
        sysm = next((x["content"] for x in r["messages"] if x["role"] == "system"), None)
        before = len(rows)
        add(u[0]["content"], rest, "local_zh", zh=True, sys_msg=sysm)
        nz += len(rows) > before

    # more When2Call declines not used in v1
    used = {" ".join(B.norm_words(" | ".join(x["content"] for x in r["messages"] if x["role"] == "user"))) for r in v1 if r["source"] == "when2call"}
    w2c = [r for r in B.load_when2call(f"{RAW}/When2Call/train/when2call_train_sft.jsonl") if r["category"] == "w2c_decline"]
    w2c = [r for r in w2c if " ".join(B.norm_words(" | ".join(x["content"] for x in r["messages"] if x["role"] == "user"))) not in used
           and not any(decon.hit(x["content"]) for x in r["messages"] if x["role"] == "user")]
    rng.shuffle(w2c)
    w2c = w2c[:2500]

    # replay of v1 (stratified by source) so the continued run keeps calling skills
    by = collections.defaultdict(list)
    for r in v1:
        by[r["source"]].append(r)
    replay = []
    for s, n in {"xlam": 7000, "toolace": 3000, "local": 3000, "when2call": 1000}.items():
        replay += rng.sample(by[s], n)

    def enc(r):
        return {"messages": r["messages"], "tools": json.dumps(r["tools"], ensure_ascii=False), "source": r["source"], "category": r["category"]}

    mix = [enc(r) for r in rows + w2c] + replay
    rng.shuffle(mix)
    with open(f"{OUT}/sft_mix_v2.jsonl", "w") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"nearmiss": dict(kinds), "w2c_decline_extra": len(w2c), "replay": dict(collections.Counter(r["source"] for r in replay)),
             "total": len(mix), "categories": dict(collections.Counter(r["category"] for r in mix))}
    json.dump(stats, open(f"{OUT}/data_stats_v2.json", "w"), indent=2)
    print(json.dumps(stats, indent=1))
    for r in rows[:2] + rows[1700:1702] + [x for x in rows if x["category"] == "nearmiss_local_zh"][:2]:
        print("---", r["category"], r["messages"][-2]["content"][:150], "| tools:", [t["function"]["name"] for t in r["tools"]][:5], "|", r["messages"][-1]["content"])


if __name__ == "__main__":
    main()
