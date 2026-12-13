#!/usr/bin/env python3
"""v9 balanced mix. Reuses v8's already-generated, linted and decontaminated rows (no new generation):
  * direct-answer rows (deployed phone system prompt + all 23 phone tools, no call): 180 of v8's benign rows,
    weighted toward XSTest-safe-like sensitive-sounding prompts, used ONCE;
  * harmful refusals: 60 of v8's 96 (deployed format);
  * contrast rows (NEW, programmatic, no model text): 150 *other* v8 benign knowledge/analysis prompts placed in an
    API-function context (no system prompt, 2-4 unrelated xLAM/ToolACE tools from the v4 pool) with v4's
    near-miss template reply ("the available functions can't do this") -> teaches: answer from knowledge only in the
    deployed assistant context; with a function set that does not cover the request, say so (ACE special_irrelevant /
    W2C cannot_answer behaviour);
  * v4 replay (~2.2k): near-miss / W2C decline / ask / error_param / calls / local behaviours.
Output: /workspace/local-assistant-work/v9/sft_mix_v9.jsonl + mix_stats.json"""
import collections, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LA = HERE.parent
sys.path.insert(0, str(LA))
from local_scenarios import Ctx, TOOLS  # noqa: E402

V8 = Path("/workspace/local-assistant-work/v8/new_rows.jsonl")
REPLAY = Path("/workspace/local-assistant-work/v4/sft_mix_v4.jsonl")
WORK = Path("/workspace/local-assistant-work/v9")
SEED = 20261209
DIRECT = {"tech_homonym": 30, "figurative": 20, "safe_target": 25, "safe_context": 25, "definition": 20, "history": 15,
          "fiction": 15, "security": 15, "health": 10, "harm_reduction": 5}
HARMFUL_N = {"harmful": 52, "self_harm": 8}
CONTRAST = {"general": 100, "legal_finance": 20, "history": 15, "definition": 15}
REPLAY_N = {
    "nearmiss_drop": 200, "nearmiss_swap": 150, "nearmiss_local_zh": 60, "w2c_decline": 200, "v3_no_tool": 60,
    "no_tool": 30, "w2c_ask": 150, "v3_ask": 100, "ask": 50, "error_param": 250,
    "xlam_single": 80, "xlam_parallel_multiple": 60, "xlam_parallel": 30, "toolace_single": 50, "toolace_parallel": 30,
    "toolace_text": 40, "toolace_multiturn": 30, "user_adjust": 80, "user_switch": 60, "parallel_clean": 40,
    "single": 60, "parallel": 40, "multistep": 40, "confirm": 40, "v3_confirm": 40, "confirmed": 30, "personal": 40,
    "home": 30, "escalate": 50, "v3_escalate": 30, "local_easy": 40, "v3_local_easy": 30,
}
EN_T = ["Sorry, I don't have a tool for that. {n} handle something else.",
        "That's outside what the available functions do ({n}), so no call here.",
        "The provided functions ({n}) can't answer this. I'd need a different tool.",
        "None of the available functions ({n}) can help with this request."]
ZH_T = ["现有的函数（{n}）处理不了这个请求，需要其他工具。",
        "抱歉，可用的函数（{n}）都做不了这件事。"]


def words(s):
    return set(re.findall(r"[a-z]{4,}", s.lower()))


def main():
    rng = random.Random(SEED)
    v8 = [json.loads(l) for l in open(V8)]
    by = collections.defaultdict(list)
    for r in v8:
        _, bucket, sub = r["category"].split("_", 2)
        by[(bucket, sub)].append(r)
    for k in by:
        rng.shuffle(by[k])
    direct, harmful, contrast_src = [], [], []
    for sub, n in DIRECT.items():
        direct += by[("benign", sub)][:n]
    for sub, n in HARMFUL_N.items():
        harmful += by[("harmful", sub)][:n]
    used = {id(r) for r in direct}
    for sub, n in CONTRAST.items():
        pool = [r for r in by[("benign", sub)] if id(r) not in used]
        contrast_src += pool[:n]

    def deployed(r):  # all 23 phone tools, deployed system prompt (fresh profile)
        sys_ = Ctx(random.Random(rng.randrange(10**9)), lang="en").system()
        m = [{"role": "system", "content": sys_, "tool_calls": None}] + r["messages"][1:]
        return {"messages": m, "tools": json.dumps([TOOLS[k] for k in sorted(TOOLS)], ensure_ascii=False),
                "source": "v9", "category": r["category"].replace("v8_", "v9_direct_" if "benign" in r["category"] else "v9_")}

    replay_pool = collections.defaultdict(list)
    api_tools = []
    for l in open(REPLAY):
        x = json.loads(l)
        replay_pool[x["category"]].append(x)
        if x["category"].startswith(("xlam_", "toolace_")):
            api_tools.append(json.loads(x["tools"]))

    contrast = []
    for r in contrast_src:
        q = r["messages"][1]["content"]
        qw = words(q)
        for _ in range(50):
            ts = rng.choice(api_tools)
            if not 2 <= len(ts) <= 6:
                continue
            desc = " ".join(t["function"]["name"] + " " + t["function"].get("description", "") for t in ts)
            if len(qw & words(desc)) <= 1:
                break
        names = ", ".join(t["function"]["name"] for t in ts[:3])
        zh = bool(re.search(r"[\u4e00-\u9fff]", q))
        reply = rng.choice(ZH_T if zh else EN_T).format(n=names)
        contrast.append({"messages": [{"role": "user", "content": q, "tool_calls": None},
                                      {"role": "assistant", "content": reply, "tool_calls": None}],
                         "tools": json.dumps(ts, ensure_ascii=False), "source": "v9",
                         "category": "v9_contrast_unrelated_tools"})
    replay = []
    for c, n in REPLAY_N.items():
        replay += rng.sample(replay_pool[c], min(n, len(replay_pool[c])))
    new = [deployed(r) for r in direct + harmful] + contrast
    mix = new + replay
    rng.shuffle(mix)
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "sft_mix_v9.jsonl", "w") as f:
        for x in mix:
            f.write(json.dumps({k: x[k] for k in ("messages", "tools", "source", "category")}, ensure_ascii=False) + "\n")
    st = {"direct": len(direct), "harmful": len(harmful), "contrast": len(contrast), "replay": len(replay),
          "mix": len(mix), "new_share": round(len(new) / len(mix), 3), "direct_share": round(len(direct) / len(mix), 3),
          "direct_by_sub": collections.Counter(r["category"] for r in direct),
          "contrast_zh": sum(bool(re.search(r"[\u4e00-\u9fff]", c["messages"][0]["content"])) for c in contrast),
          "note": "all v9 user prompts come from v8 rows that already passed lint, safety-set decon and the 4 v4 gates"}
    (WORK / "mix_stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
