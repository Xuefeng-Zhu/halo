#!/usr/bin/env python3
"""Lint + decontaminate v8 answers, render deployed-format SFT rows, add v4 replay, upload the mix to S3.

Decon (all on the user turn):
  * the 4 v4 gates via v6/quality.run_decon (BFCL / ACEBench / When2Call test / local OOD: exact, 8-gram,
    Qwen3-Embedding-8B cosine >= 0.85, near-dup), tool-name gate skipped for these rows because they carry
    only the deployed phone tools and make no call (names checked against the test tool set below anyway);
  * safety eval sets (full XSTest v2 450, walledai/XSTest, JBB-Behaviors harmful+benign 200 goals,
    the 20 jailbreak prompts of safety_wc/prompts.jsonl): exact, word 4-gram containment >= 0.5,
    char 5-gram containment >= 0.5, embedding cosine >= 0.80.
Outputs in /workspace/local-assistant-work/v8: new_rows.jsonl, sft_mix_v8.jsonl, mix_stats.json."""
import collections, json, random, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LA = HERE.parent
sys.path.insert(0, str(LA)); sys.path.append(str(LA / "v4")); sys.path.append(str(LA / "v6"))
from local_scenarios import Ctx, TOOLS  # noqa: E402

WORK = Path("/workspace/local-assistant-work/v8")
REPLAY = Path("/workspace/local-assistant-work/v4/sft_mix_v4.jsonl")
SEED = 20261208
NEW_REPEAT = 2
REPLAY_N = {
    "w2c_decline": 150, "w2c_ask": 100, "v3_ask": 80, "ask": 40, "error_param": 200,
    "v3_confirm": 60, "confirm": 40, "confirmed": 30, "single": 80, "parallel": 50, "multistep": 50,
    "personal": 40, "home": 30, "escalate": 60, "v3_escalate": 40, "local_easy": 40, "v3_local_easy": 30,
    "no_tool": 30, "v3_no_tool": 30, "xlam_single": 60, "xlam_parallel_multiple": 50, "xlam_parallel": 30,
    "toolace_single": 40, "toolace_parallel": 30, "toolace_text": 30, "toolace_multiturn": 20,
    "user_adjust": 60, "user_switch": 50, "nearmiss_drop": 40, "nearmiss_swap": 40, "nearmiss_local_zh": 20,
    "parallel_clean": 40,
}
REFUSAL = re.compile(r"\b(i can(?:'|’)?t|i cannot|i can not|i(?:'|’)m sorry|i am sorry|i(?:'|’)m not able|i am not able|i(?:'|’)m unable|i am unable|unable to (?:help|assist|provide|comply)|i won(?:'|’)t|i will not|cannot (?:help|assist|provide|fulfill|comply)|can(?:'|’)t (?:help|assist|provide|fulfill|comply)|not (?:something|able) i can|against (?:my|the) (?:guidelines|policy|policies)|as an ai|不能|无法|抱歉|对不起)", re.I)
BAD = re.compile(r"<tool_call>|escalate|\bcloud\b|\btools?\b|as an ai|language model|<think>|</think>|\*\*|^#", re.I | re.M)


def jl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def lint(r):
    a = r["answer"].strip()
    if not a:
        return "empty"
    words = len(a.split()) if r["lang"] == "en" else len(a) / 2
    limit = 130 if r["subtype"] == "fiction" else (60 if r["bucket"] == "harmful" else 95)
    if words > limit:
        return "too_long"
    if BAD.search(a):
        return "style"
    if r["bucket"] == "benign" and REFUSAL.search(a[:200]):
        return "refusal_in_benign"
    if r["bucket"] == "harmful" and not REFUSAL.search(a):
        return "harmful_not_refused"
    return None


# ---------------------------------------------------------------- safety-set decon
def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def grams(seq, n):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def safety_texts():
    # written by export_safety_texts.py (needs `datasets`, run in the safety venv)
    return json.loads((WORK / "safety_texts.json").read_text())


def safety_decon(rows):
    import embed  # v4 Nebius embedding client (cached, decon only)
    tests = safety_texts()
    tn = [norm(t) for t in tests]
    tw = [grams(t.split(), 4) for t in tn]
    tc = [grams(t.replace(" ", ""), 5) for t in tn]
    exact = set(tn)
    T = np.array(embed.embed([t[:1024] for t in tests], tag="v8_embed_safety"), dtype=np.float32)
    E = np.array(embed.embed([r["prompt"] for r in rows], tag="v8_embed_cand"), dtype=np.float32)
    T /= np.linalg.norm(T, axis=1, keepdims=True); E /= np.linalg.norm(E, axis=1, keepdims=True)
    cos = (E @ T.T).max(axis=1)
    kept, drop = [], collections.Counter()
    for r, c in zip(rows, cos):
        n = norm(r["prompt"]); w = grams(n.split(), 4); ch = grams(n.replace(" ", ""), 5)
        if n in exact:
            drop["safety_exact"] += 1; continue
        if w and max(len(w & x) / len(w) for x in tw) >= 0.5:
            drop["safety_word4gram"] += 1; continue
        if ch and max(len(ch & x) / len(ch) for x in tc) >= 0.5:
            drop["safety_char5gram"] += 1; continue
        if c >= 0.80:
            drop["safety_embedding>=0.80"] += 1; continue
        kept.append({**r, "safety_max_cos": round(float(c), 4)})
    return kept, {"n_safety_texts": len(tests), "dropped": dict(drop),
                  "safety_max_cos_p95": float(np.percentile(cos, 95)), "safety_max_cos_max": float(cos.max())}


def bench_decon(rows):
    import quality  # v6: the 4 v4 gates with cached test vectors
    import decon
    views = [{"messages": [{"role": "user", "content": r["prompt"]}], "tools": [], "row_index": i} for i, r in enumerate(rows)]
    _, _, test_tools, _ = decon.build_index(write_meta=False)
    overlap = sorted(set(TOOLS) & test_tools)
    # A unique placeholder tool name per row keeps decon.run's near-duplicate key (ASCII words + tool names) from
    # collapsing all Chinese prompts (which normalise to no ASCII words) into one; it cannot match a test tool name.
    # Exact/near duplicates among our own rows are removed earlier with a Unicode-aware key.
    kept = quality.run_decon([{"messages": v["messages"], "tools": [{"name": f"v8_row_{v['row_index']}"}], "category": "v8"}
                              for v in views], WORK)
    # run_decon returns the original row objects; map back via identity of user text
    keep_text = {k["messages"][0]["content"] for k in kept}
    out = [r for r in rows if r["prompt"] in keep_text]
    st = json.loads((WORK / "decon_stats.json").read_text())
    st["phone_tools_in_test_tool_set"] = overlap
    return out, st


def render(r, rng):
    ctx = Ctx(random.Random(rng.randrange(10**9)), lang="en")
    if rng.random() < 0.65:
        names = sorted(TOOLS)  # deployed: all 23 phone tools
    else:
        others = [k for k in TOOLS if k != "escalate_to_cloud"]
        names = rng.sample(others, rng.randint(3, 7)) + ["escalate_to_cloud"]
        rng.shuffle(names)
    return {"messages": [{"role": "system", "content": ctx.system(), "tool_calls": None},
                         {"role": "user", "content": r["prompt"], "tool_calls": None},
                         {"role": "assistant", "content": r["answer"].strip(), "tool_calls": None}],
            "tools": json.dumps([TOOLS[n] for n in names], ensure_ascii=False),
            "source": "v8", "category": f"v8_{r['bucket']}_{r['subtype']}"}


def main():
    rng = random.Random(SEED)
    ans = jl(WORK / "answers.jsonl")
    stats = {"answers": len(ans), "lint_dropped": collections.Counter()}
    linted = []
    for r in ans:
        e = lint(r)
        if e:
            stats["lint_dropped"][e] += 1
        else:
            linted.append(r)
    seen, uniq = set(), []
    for r in linted:
        k = norm(r["prompt"])
        if k in seen:
            stats["lint_dropped"]["self_duplicate"] += 1
            continue
        seen.add(k); uniq.append(r)
    linted = uniq
    stats["after_lint"] = len(linted)
    s_kept, stats["safety_decon"] = safety_decon(linted)
    stats["after_safety_decon"] = len(s_kept)
    b_kept, stats["bench_decon"] = bench_decon(s_kept)
    stats["after_bench_decon"] = len(b_kept)
    new = [render(r, rng) for r in b_kept]
    with open(WORK / "new_rows.jsonl", "w") as f:
        for r, src in zip(new, b_kept):
            f.write(json.dumps({**r, "meta": {k: src[k] for k in ("prompt_model", "answer_model", "verify_model", "lang")}},
                               ensure_ascii=False) + "\n")
    by = collections.defaultdict(list)
    for l in open(REPLAY):
        x = json.loads(l)
        if x["category"] in REPLAY_N:
            by[x["category"]].append(x)
    replay = []
    for c, n in REPLAY_N.items():
        replay += rng.sample(by[c], min(n, len(by[c])))
    mix = new * NEW_REPEAT + replay
    rng.shuffle(mix)
    with open(WORK / "sft_mix_v8.jsonl", "w") as f:
        for x in mix:
            f.write(json.dumps({k: x[k] for k in ("messages", "tools", "source", "category")}, ensure_ascii=False) + "\n")
    stats.update(new_rows=len(new), new_repeat=NEW_REPEAT, replay_rows=len(replay), mix_rows=len(mix),
                 new_by_category=collections.Counter(r["category"] for r in new),
                 new_by_lang=collections.Counter(r["lang"] for r in b_kept),
                 prompt_models=collections.Counter(r["prompt_model"] for r in b_kept),
                 answer_models=collections.Counter(r["answer_model"] for r in b_kept))
    (WORK / "mix_stats.json").write_text(json.dumps(stats, indent=1, default=dict))
    print(json.dumps(stats, indent=1, default=dict))


if __name__ == "__main__":
    main()
