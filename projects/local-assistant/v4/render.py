"""Render kept items + v2 replay into sft_mix_v4.jsonl and stats."""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from paths import DATA, SEED, TARGET, V2_MIX, work
from programmatic import render_prog


def M(role, content="", calls=None, tool_id=None):
    msg = {"role": role, "content": content or ""}
    if calls:
        msg["tool_calls"] = [
            {"id": f"c{i}", "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
            for i, c in enumerate(calls)
        ]
    if tool_id is not None:
        msg["tool_call_id"] = tool_id
    return msg


def render_mt(it: dict) -> dict:
    c1, c2 = it["call_1"], it["call_2"]
    msgs = [
        M("system", it["system"]),
        M("user", it["out"]["user_1"]),
        M("assistant", "", [c1]),
        {**M("tool", it["out"]["tool_result"]), "tool_call_id": "c0", "name": c1["name"]},
        M("user", it["out"]["user_2"]),
        M("assistant", "", [c2]),
    ]
    return {"messages": msgs, "tools": json.dumps(it["tools"], ensure_ascii=False),
            "source": "v4mt", "category": it["category"], "lang": it["lang"], "generator": it["generator"]}


def load_jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.open() if l.strip()]


def build_mix(v3_rows, prog_items, mt_items) -> tuple[list, dict]:
    rng = random.Random(SEED + 7)
    new = []
    new.extend(v3_rows)
    for it in prog_items:
        new.extend(render_prog(it))
    new.extend(render_mt(it) for it in mt_items)
    v2 = load_jsonl(V2_MIX)
    if len(v2) != TARGET["v2_replay"]:
        # still use all available
        pass
    replay = [{k: r[k] for k in r if k in ("messages", "tools", "source", "category")} for r in v2]
    mix = list(new) + replay
    rng.shuffle(mix)
    # strip training rows to the Halo fields
    clean = []
    for r in mix:
        row = {k: r[k] for k in ("messages", "tools", "source", "category") if k in r}
        if "lang" in r:
            row["lang"] = r["lang"]
        if "generator" in r:
            row["generator"] = r["generator"]
        clean.append(row)
    outp = work("sft_mix_v4.jsonl")
    with outp.open("w") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # also copy into the usual data dir
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "sft_mix_v4.jsonl").write_text(outp.read_text())
    st = {
        "total": len(clean),
        "v2_replay": len(replay),
        "new_rows": len(new),
        "new_by_source": dict(collections.Counter(r.get("source") for r in new)),
        "new_by_category": dict(collections.Counter(r.get("category") for r in new)),
        "new_by_lang": dict(collections.Counter(r.get("lang") for r in new)),
        "new_by_generator": dict(collections.Counter(r.get("generator") for r in new)),
    }
    work("data_stats_v4.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    (DATA / "data_stats_v4.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(json.dumps(st, indent=1, ensure_ascii=False), flush=True)
    return clean, st
