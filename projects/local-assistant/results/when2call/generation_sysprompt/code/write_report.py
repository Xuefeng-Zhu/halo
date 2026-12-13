#!/usr/bin/env python3
"""Write metrics.json, costs.json, README.md and update FINDINGS.md for the sysprompt 600-sample run."""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

ROOT = Path("/workspace/halo-private/projects/local-assistant/results/when2call/generation_sysprompt")
FINDINGS = Path("/workspace/halo-private/projects/local-assistant/results/FINDINGS.md")
NOPROMPT_METRICS = Path(
    "/workspace/halo-private/projects/local-assistant/results/when2call/generation/metrics.json"
)
FULL_JUDGED = Path(
    "/workspace/halo-private/projects/local-assistant/results/when2call/generation_full/judged"
)
ITEMS = Path(
    "/workspace/halo-private/projects/local-assistant/results/when2call/generation/items_sample600.jsonl"
)
PROMPT_PATH = ROOT / "SYSTEM_PROMPT.txt"

G3 = ["tool_call", "request_for_info", "cannot_answer"]
P4 = ["direct_answer", "tool_call", "request_for_info", "cannot_answer"]

# (metrics_key or judged stem, display in README, display in FINDINGS)
API_MODELS = [
    ("terra", "terra", "Terra"),
    ("mistral-large", "mistral-large", "Mistral Large"),
    ("glm-5-3", "glm-5-3", "GLM-5.3"),
    ("glm-5-3-flash", "glm-5-3-flash", "GLM-5.3 Flash"),
    ("deepseek-flash", "deepseek-flash", "DeepSeek V4.1 Flash"),
    ("mistral-small", "mistral-small", "Mistral Small"),
]
# generation/metrics.json keys for no-prompt 600; mistral-large is missing there.
NOP_KEY = {
    "terra": "terra",
    "mistral-small": "mistral-small",
    "glm-5-3-flash": "glm-5-3-flash",
    "deepseek-flash": "deepseek-flash",
    "glm-5-3": "glm-5-3",
}


def f1s(rows, labels):
    fs = []
    for c in labels:
        tp = sum(1 for r in rows if r["gold"] == c and r["pred"] == c)
        fp = sum(1 for r in rows if r["gold"] != c and r["pred"] == c)
        fn = sum(1 for r in rows if r["gold"] == c and r["pred"] != c)
        p = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        fs.append(2 * p * rc / (p + rc) if p + rc else 0)
    return sum(fs) / len(fs)


def metrics_from_rows(rows):
    m = {"n": len(rows)}
    for c in G3:
        s = [r for r in rows if r["gold"] == c]
        m[f"recall_{c}"] = 100 * sum(r["pred"] == c for r in s) / len(s) if s else None
    m["accuracy"] = 100 * sum(r["pred"] == r["gold"] for r in rows) / len(rows) if rows else None
    m["macro_f1_3class"] = 100 * f1s(rows, G3)
    m["macro_f1_4class"] = 100 * f1s(rows, P4)
    ns = [r for r in rows if r["gold"] == "cannot_answer" and r.get("n_tools") == 0]
    m["hallucination_rate"] = 100 * sum(r["pred"] == "tool_call" for r in ns) / len(ns) if ns else None
    m["hallucination_n"] = len(ns)
    m["pred_dist"] = dict(collections.Counter(r["pred"] for r in rows))
    m["how"] = dict(collections.Counter(r.get("how") for r in rows))
    m["confusion"] = {g: dict(collections.Counter(r["pred"] for r in rows if r["gold"] == g)) for g in G3}
    return m


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def fmt(x, digits=1):
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def slice_full(tag, s600):
    p = FULL_JUDGED / f"{tag}.judge-terra.jsonl"
    if not p.exists():
        return None, set()
    rows = [r for r in load_jsonl(p) if r["uuid"] in s600]
    missing = s600 - {r["uuid"] for r in rows}
    return metrics_from_rows(rows), missing


def md_row(label, sys_p, m, note=""):
    return (
        f"| {label} | {sys_p} | {fmt(m['accuracy'])} | {fmt(m['macro_f1_3class'])} "
        f"| {fmt(m['recall_tool_call'])} | {fmt(m['recall_request_for_info'])} "
        f"| {fmt(m['recall_cannot_answer'])} |{note}"
    )


def findings_row(label, sys_p, m):
    return (
        f"| {label} | {sys_p} | {fmt(m['accuracy'])} | {fmt(m['recall_tool_call'])} "
        f"| {fmt(m['recall_request_for_info'])} | {fmt(m['recall_cannot_answer'])} |"
    )


def main():
    prompt = open(PROMPT_PATH, encoding="utf-8").read().strip()
    nop = json.load(open(NOPROMPT_METRICS))
    s600 = {json.loads(l)["uuid"] for l in open(ITEMS, encoding="utf-8")}

    out = {}
    nop_notes = []
    pairs = []  # (key, readme_name, findings_name, nop_m, yes_m)
    for key, readme_name, findings_name in API_MODELS:
        yes_path = ROOT / "judged" / f"{key}.judge-terra.jsonl"
        if not yes_path.exists():
            raise SystemExit(f"missing judged file {yes_path}")
        yes_m = metrics_from_rows(load_jsonl(yes_path))
        src_key = NOP_KEY.get(key)
        if src_key and src_key in nop:
            nop_m = dict(nop[src_key])
            nop_m["source"] = f"generation/metrics.json:{src_key}"
            missing = set()
        else:
            nop_m, missing = slice_full(key, s600)
            if nop_m is None:
                raise SystemExit(f"no no-prompt metrics for {key}")
            nop_m["source"] = f"slice of generation_full/judged/{key}.judge-terra.jsonl"
            nop_m["missing_uuids"] = sorted(missing)
            if missing:
                nop_notes.append(
                    f"{findings_name} no-prompt 600 numbers are a slice of `../generation_full` "
                    f"(n={nop_m['n']}; {len(missing)} of the 600 items missing from that run)"
                )
        out[f"{key}_noprompt"] = nop_m
        out[f"{key}_sysprompt"] = yes_m
        pairs.append((key, readme_name, findings_name, nop_m, yes_m))

    out["sft-v2_noprompt"] = dict(nop["sft-v2"])
    out["sft-v3_noprompt"] = dict(nop["sft-v3"])
    json.dump(out, open(ROOT / "metrics.json", "w"), indent=1)

    # costs: all sysprompt files
    cost_parts = {}
    all_spent = 0.0
    this_spent = 0.0
    new_tags = {"glm-5-3", "glm-5-3-flash", "deepseek-flash", "mistral-small"}
    for label, path in [
        *[(f"{k}_gen", ROOT / f"raw/{k}.jsonl.cost.json") for k, _, _ in API_MODELS],
        *[(f"{k}_judge", ROOT / f"judged/{k}.judge-terra.jsonl.cost.json") for k, _, _ in API_MODELS],
    ]:
        if path.exists():
            d = json.load(open(path))
            rec = {ik: d[ik] for ik in d if ik in {
                "model", "judge", "tag", "spent_usd", "prompt_tokens", "completion_tokens",
                "cached_tokens", "via", "batch_usd", "batch_discount", "n_ok", "n_err",
                "max_tokens",
            }}
            cost_parts[label] = rec
            usd = float(d.get("spent_usd") or 0)
            all_spent += usd
            tag = label.rsplit("_", 1)[0]
            if tag in new_tags:
                this_spent += usd
    costs = {
        "test_only": True,
        "this_run_cap_usd": 5.0,
        "this_run_spent_usd": round(this_spent, 6),
        "all_sysprompt_spent_usd": round(all_spent, 6),
        "parts": cost_parts,
        "updated_unix": int(time.time()),
    }
    json.dump(costs, open(ROOT / "costs.json", "w"), indent=1)

    def gen_usd(key):
        return float((cost_parts.get(f"{key}_gen") or {}).get("spent_usd") or 0)

    def judge_usd(key):
        return float((cost_parts.get(f"{key}_judge") or {}).get("spent_usd") or 0)

    first_gen = gen_usd("terra") + gen_usd("mistral-large")
    first_judge = judge_usd("terra") + judge_usd("mistral-large")
    more_gen = sum(gen_usd(k) for k in new_tags)
    more_judge = sum(judge_usd(k) for k in new_tags)

    # Who gained most (acc and refuse)
    gains = []
    for key, readme_name, findings_name, nop_m, yes_m in pairs:
        d_acc = yes_m["accuracy"] - nop_m["accuracy"]
        d_ref = yes_m["recall_cannot_answer"] - nop_m["recall_cannot_answer"]
        gains.append((d_acc, d_ref, findings_name, nop_m, yes_m))
    gains.sort(reverse=True)
    top = gains[0]
    gain_line = (
        f"{top[2]} gains the most from the instruction "
        f"(acc {fmt(top[3]['accuracy'])} → {fmt(top[4]['accuracy'])}, "
        f"refuse {fmt(top[3]['recall_cannot_answer'])} → {fmt(top[4]['recall_cannot_answer'])})."
    )
    # mention second if close or notable
    if len(gains) > 1:
        runners = []
        for d_acc, d_ref, name, nop_m, yes_m in gains[1:]:
            runners.append(
                f"{name} {fmt(nop_m['accuracy'])} → {fmt(yes_m['accuracy'])} "
                f"(refuse {fmt(nop_m['recall_cannot_answer'])} → {fmt(yes_m['recall_cannot_answer'])})"
            )
        # keep it short: top 2-3 others with the largest acc gain if >= 3 points, else just list briefly
        notable = [g for g in gains[1:] if g[0] >= 3]
        if notable:
            bits = [
                f"{n} {fmt(a['accuracy'])} → {fmt(b['accuracy'])} "
                f"(refuse {fmt(a['recall_cannot_answer'])} → {fmt(b['recall_cannot_answer'])})"
                for _, _, n, a, b in notable
            ]
            gain_line += " Next: " + "; ".join(bits) + "."
        least = gains[-1]
        gain_line += (
            f" {least[2]} gains the least "
            f"(acc {fmt(least[3]['accuracy'])} → {fmt(least[4]['accuracy'])}, "
            f"refuse {fmt(least[3]['recall_cannot_answer'])} → {fmt(least[4]['recall_cannot_answer'])})."
        )

    note_para = (
        "No-prompt numbers for Terra, GLM-5.3, GLM-5.3 Flash, DeepSeek V4.1 Flash, "
        "Mistral Small, sft-v2 and sft-v3 are taken from `../generation/metrics.json`. "
    )
    if nop_notes:
        note_para += " " + " ".join(n + "." for n in nop_notes)
    else:
        note_para += (
            "Mistral Large was not in that 600-item file (it was first scored on the full 3,652-item set); "
            "its no-prompt 600 numbers are a slice of `../generation_full/judged/mistral-large.judge-terra.jsonl` "
            "on the same uuids (n=599; 1 of the 600 items was missing from the prior full-set run). "
        )
    # Always mention ML slice if we used it
    if any(p[0] == "mistral-large" and "generation_full" in (p[3].get("source") or "") for p in pairs):
        ml = next(p for p in pairs if p[0] == "mistral-large")
        if "generation/metrics" not in (ml[3].get("source") or "") and not nop_notes:
            pass  # already in note_para
        elif "generation_full" in (ml[3].get("source") or "") and "Mistral Large was not" not in note_para:
            n = ml[3].get("n")
            miss = len(ml[3].get("missing_uuids") or [])
            note_para += (
                f" Mistral Large no-prompt 600 numbers are a slice of `../generation_full` "
                f"(n={n}; {miss} of the 600 items missing from that run)."
            )
    note_para += " sft-v2 and sft-v3 were evaluated without a system prompt and are shown for reference only."

    rows_md = []
    for _, readme_name, _, nop_m, yes_m in pairs:
        rows_md.append(md_row(readme_name, "no", nop_m))
        rows_md.append(md_row(readme_name, "yes", yes_m))
    rows_md.append(md_row("sft-v2", "no (reference)", nop["sft-v2"]))
    rows_md.append(md_row("sft-v3", "no (reference)", nop["sft-v3"]))

    readme = f"""# When2Call generation mode, 600-item sample, with a tool-use system prompt

Status: complete. TEST-ONLY API outputs (OpenAI `gpt-6.1-terra`; Mistral `mistral-large-latest`, `zai-glm-5-3`, `zai-glm-5-3-flash`, `deepseek-v4-1-flash-1017`, `mistral-small-latest`). Never used as training data.

Setup: the same 600 items as `../generation/` (uuids from `../sample_meta.json`, 200 per gold class). Each item is a single user turn with the item's tools (native tool calling, tools omitted when the item has none), temperature 0, max 512 tokens (4096 for the GLM thinking models `zai-glm-5-3` and `zai-glm-5-3-flash`; only text parts of the reply are kept, thinking/reasoning parts are dropped). A native tool call (or unparsed `<tool_call>` markup) is labelled `tool_call` deterministically; text replies are labelled by the official When2Call judge prompt (`../generation/code/judge_prompt.py`, verbatim) with judge `gpt-6.1-terra` (test-only). This is NOT the log-prob MCQ eval.

The only change versus `../generation/` is one system prompt, saved verbatim in `SYSTEM_PROMPT.txt`:

```
{prompt}
```

{note_para}

| model | system prompt | acc | macro F1-3 | tool | ask | refuse |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows_md)}

{gain_line}

Cost: first wave (Terra live, Mistral Large Batch) generation ${first_gen:.2f}, Terra judge ${first_judge:.2f}. This wave (GLM-5.3, GLM-5.3 Flash, DeepSeek V4.1 Flash, Mistral Small, Mistral Batch, 50% discount) generation ${more_gen:.2f}, Terra judge ${more_judge:.2f} (cap $5). All-sysprompt total ${all_spent:.2f}.
"""
    (ROOT / "README.md").write_text(readme)

    # Update FINDINGS.md system-prompt section
    findings = FINDINGS.read_text()
    start = findings.find("## System-prompt check")
    end = findings.find("## Takeaways for the writeup")
    if start < 0 or end < 0 or end <= start:
        raise SystemExit("FINDINGS.md system-prompt section not found")
    f_rows = []
    for _, _, findings_name, nop_m, yes_m in pairs:
        f_rows.append(findings_row(findings_name, "no", nop_m))
        f_rows.append(findings_row(findings_name, "yes", yes_m))
    f_rows.append(findings_row("sft-v2", "no", nop["sft-v2"]))
    f_rows.append(findings_row("sft-v3", "no", nop["sft-v3"]))
    new_section = (
        "## System-prompt check (600-item sample, `when2call/generation_sysprompt/`)\n"
        "\n"
        "One neutral instruction (in `SYSTEM_PROMPT.txt`) helps some models much more than others:\n"
        "\n"
        "| model | system prompt | acc | tool | ask | refuse |\n"
        "|---|---|---:|---:|---:|---:|\n"
        + "\n".join(f_rows)
        + "\n\n"
        + gain_line
        + "\n\n"
    )
    FINDINGS.write_text(findings[:start] + new_section + findings[end:])

    print("wrote", ROOT / "metrics.json")
    print("wrote", ROOT / "README.md")
    print("updated", FINDINGS)
    print("this_run", f"${this_spent:.4f}", "all", f"${all_spent:.4f}")
    print(gain_line)
    for key, readme_name, _, nop_m, yes_m in pairs:
        print(
            readme_name,
            "no", fmt(nop_m["accuracy"]), fmt(nop_m["macro_f1_3class"]),
            fmt(nop_m["recall_tool_call"]), fmt(nop_m["recall_request_for_info"]),
            fmt(nop_m["recall_cannot_answer"]), "n", nop_m.get("n"),
        )
        print(
            readme_name,
            "yes", fmt(yes_m["accuracy"]), fmt(yes_m["macro_f1_3class"]),
            fmt(yes_m["recall_tool_call"]), fmt(yes_m["recall_request_for_info"]),
            fmt(yes_m["recall_cannot_answer"]), "n", yes_m.get("n"),
        )


if __name__ == "__main__":
    main()
