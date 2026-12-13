"""Four-set decontamination, deterministic replay, and SFT mix output."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REUSE_QUOTAS = {
    ("B1", "refuse", True): 300, ("B1", "call", True): 200, ("B1", "ask", True): 100,
    ("B2", "first", False): 150, ("B2", "adjust", False): 120, ("B2", "switch", False): 130,
    ("B3", "invalid", True): 100, ("B3", "invalid", False): 100,
    ("B3", "call", None): 120, ("B3", "ask", None): 80,
    ("B4", "1_calls", True): 80, ("B4", "2_calls", True): 60, ("B4", "3_calls", True): 30,
    ("B4", "1_calls", False): 40, ("B4", "2_calls", False): 28, ("B4", "3_calls", False): 12,
}
SEED = 20261207
MAX_SHORTFALL = 0.15


def _allowed_count(available: int, quota: int, label: str) -> int:
    if available >= quota:
        return quota
    if quota <= 0:
        return 0
    shortfall = (quota - available) / quota
    if shortfall > MAX_SHORTFALL:
        raise RuntimeError(
            f"{label} has {available}, requires {quota} "
            f"(shortfall {shortfall:.1%} exceeds {MAX_SHORTFALL:.0%})"
        )
    logging.warning("%s has %s, requires %s; taking the available rows", label, available, quota)
    return available

V4_WORK = Path("/workspace/local-assistant-work/v4")
REPLAY_QUOTAS = {
    "w2c_decline": 300,
    "nearmiss": 300,
    "v3_behaviors": 400,
    "xlam_toolace": 1300,
    "local": 350,
    "native_multiturn": 200,
    "error_param": 100,
    "parallel_clean": 300,
}
BEHAVIORS = {"confirm", "confirmed", "ask", "escalate", "no_tool"}
LOCAL = {"single", "parallel", "multistep", "personal", "home", "local_easy"}
REPLAY_GROUPS = {
    **dict.fromkeys(("nearmiss_drop", "nearmiss_swap"), "nearmiss"),
    **dict.fromkeys(
        ("v3_confirm", "v3_ask", "v3_escalate", "v3_local_easy", "v3_no_tool"),
        "v3_behaviors",
    ),
    **dict.fromkeys(("user_adjust", "user_switch"), "native_multiturn"),
    **{key: key for key in ("w2c_decline", "error_param", "parallel_clean")},
}
USER_LINE = re.compile(r"^\s*(?:user|用户|使用者)\s*[:：]\s*(.*)", re.IGNORECASE)
ROLE_LINE = re.compile(
    r"^\s*(?:user|assistant|system|tool|用户|使用者|助手|系统|工具)\s*[:：]",
    re.IGNORECASE,
)
CJK = re.compile(r"[\u3400-\u9fff]")
ENGLISH_WORD = re.compile(r"[A-Za-z]{3,}")
TRAINER_FIELDS = ("messages", "tools", "source", "category")


def _save_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _user_turns(transcript: str) -> list[str]:
    turns = []
    collecting_user = False
    for line in transcript.splitlines():
        match = USER_LINE.match(line)
        if match:
            turns.append(match[1])
            collecting_user = True
        elif ROLE_LINE.match(line):
            collecting_user = False
        elif collecting_user and line.strip():
            turns[-1] += "\n" + line.strip()
    return [turn.strip() for turn in turns if turn.strip()]


def _ace_variants(ace_dir: Path, load_items) -> tuple[list[str], dict]:
    """Index published English and Chinese multi-turn files and their user-only forms."""
    variants = set()
    dialogue_counts = {}
    for lang in ("en", "zh"):
        for task in ("user_adjust", "user_switch"):
            path = ace_dir / f"data_{lang}" / f"data_normal_multi_turn_{task}.json"
            count = 0
            for row in load_items(path):
                turns = _user_turns(row["question"])
                if turns:
                    count += 1
                    variants.update(turns)
                    variants.add("\n".join(turns))
                    variants.add("\n".join(f"user: {turn}" for turn in turns))
            if not count:
                raise RuntimeError(f"missing ACEBench multi-turn user turns for {lang}/{task}")
            dialogue_counts[f"{lang}_{task}"] = count
    return sorted(variants), dialogue_counts


def _cached_test_vectors(test_texts: list[str], max_chars: int):
    import numpy as np  # noqa: PLC0415 — live decontamination dependency

    hashes = json.loads((V4_WORK / "embed_cache_index.json").read_text(encoding="utf-8"))
    index = {key: i for i, key in enumerate(hashes)}
    wanted = [hashlib.sha256(text[:max_chars].encode("utf-8")).hexdigest() for text in test_texts]
    missing = sum(key not in index for key in wanted)
    if missing:
        raise RuntimeError(f"v4 test embedding cache is missing {missing} entries")
    with np.load(V4_WORK / "embed_cache.npz", allow_pickle=False) as cache:
        vectors = cache["vecs"]
        if vectors.ndim != 2 or len(vectors) != len(hashes):
            raise RuntimeError("v4 embedding cache and index have different lengths")
        return vectors[[index[key] for key in wanted]]


def _decon_view(row: dict, index: int) -> dict:
    users = [m["content"] for m in row["messages"] if m["role"] == "user"]
    turns = row.get("user_turns") or _user_turns(users[0])
    texts = list(dict.fromkeys([*users, *turns]))
    if row.get("profile_values"):
        texts.extend(f"{user}\n{row['profile_values']}" for user in turns or users)
    return {
        "row_index": index,
        "messages": [{"role": "user", "content": user} for user in texts],
        "tools": [{"name": name} for name in row["tool_names"]] if "tool_names" in row else row["tools"],
    }


def run_decon(rows: list[dict], work: Path) -> list[dict]:
    """Apply the v4 gates using cached test vectors and all candidate user turns."""
    import decon  # noqa: PLC0415 — live decontamination dependencies
    import embed  # noqa: PLC0415 — live decontamination dependencies

    if not rows:
        raise RuntimeError("no candidates to decontaminate")
    extra, dialogue_counts = _ace_variants(decon.ACE_DIR, decon._json_or_jsonl)
    lexical, test_texts, names, meta = decon.build_index(extra_users=extra, write_meta=False)
    if not all(meta[key] for key in ("n_bfcl", "n_ace", "n_w2c", "n_ood")) or meta["n_ace"] < 2040:
        raise RuntimeError("decontamination requires all four complete v4 exclusion sets")
    vectors = _cached_test_vectors(test_texts, embed.MAX_CHARS)
    meta.update(
        n_ace_flattened_variants=len(extra),
        ace_multiturn_with_user_lines=dialogue_counts,
        n_test_embeddings_cached=len(vectors),
    )
    _save_json(work / "decon_index_meta.json", meta)
    views = [_decon_view(row, i) for i, row in enumerate(rows)]
    kept, _ = decon.run(
        views,
        index=(lexical, test_texts, names, meta),
        embed_test=lambda _texts: vectors,
        all_candidate_turns=True,
        stats_path=work / "decon_stats.json",
    )
    return [rows[view["row_index"]] for view in kept]


def _replay_group(row: dict) -> str | None:
    category = row["category"]
    if category.startswith(("xlam_", "toolace_")):
        return "xlam_toolace"
    if row["source"] == "local":
        if category in BEHAVIORS:
            return "v3_behaviors"
        if category in LOCAL:
            return "local"
    return REPLAY_GROUPS.get(category)


def _sample_replay(path: Path, rng: random.Random, *, small: bool) -> list[dict]:
    buckets = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            group = _replay_group(row)
            if group is not None:
                buckets[group][(row["source"], row["category"])].append(row)
    replay = []
    for group, quota in REPLAY_QUOTAS.items():
        strata = buckets[group]
        selected = []
        if group == "local":
            for key in (("local", "personal"), ("local", "home")):
                pool = strata.pop(key)
                selected.extend(rng.sample(pool, 1) if small else pool)
        quota = max(0, (len(strata) + len(selected) if small else quota) - len(selected))
        total = sum(map(len, strata.values()))
        quota = _allowed_count(total, quota, f"v4 replay stratum {group}")
        if quota == total:
            for key in sorted(strata):
                selected.extend(strata[key])
        elif quota:
            shares = {key: quota * len(pool) / total for key, pool in strata.items()}
            counts = {key: 1 if small else math.floor(share) for key, share in shares.items()}
            ranked = sorted(strata, key=lambda key: (counts[key] - shares[key], key))
            for key in ranked[: quota - sum(counts.values())]:
                counts[key] += 1
            for key in sorted(strata):
                selected.extend(rng.sample(strata[key], counts[key]))
        replay.extend({**row, "bucket": f"replay:{group}", "generator": "v4_replay"} for row in selected)
    return replay


def reuse_key(row):
    bucket, category = row["bucket"], row["category"]
    mode = None if bucket == "B3" and category in {"call", "ask"} else bool(row["tools"])
    return bucket, category, mode


def reuse_candidates(rows):
    return [{**row, "generator": "v5_reuse"} for row in rows if reuse_key(row) in REUSE_QUOTAS]


def _sample_reuse(rows, rng, *, small):
    pools = defaultdict(list)
    for row in rows:
        pools[reuse_key(row)].append(row)
    selected = []
    for key, target in REUSE_QUOTAS.items():
        quota = _allowed_count(len(pools[key]), 1 if small else target, f"v5 reuse stratum {key}")
        if quota:
            selected.extend(rng.sample(pools[key], quota))
    return selected


def _sample_profiles(rows, count, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    complete = [group for group in groups.values() if sorted(row["category"] for row in group) ==
                ["fill", "missing", "override"]]
    if count % 3:
        raise RuntimeError(f"B5 target {count} is not a multiple of 3")
    size = _allowed_count(len(complete), count // 3, "B5 complete triplets")
    rng.shuffle(complete)
    # Prefer the requested language and format mix when enough complete groups survive.
    by_format = {native: [group for group in complete if bool(group[0]["tools"]) == native]
                 for native in (True, False)}
    picked = []
    for native in (True, False):
        target = round(size * 0.7) if native else size - round(size * 0.7)
        pool = by_format[native]
        selected = []
        limits = {"en": round(target * 0.5), "zh": round(target * 0.4)}
        limits["mix"] = target - sum(limits.values())
        for lang, limit in limits.items():
            selected.extend([group for group in pool if group[0]["lang"] == lang][:limit])
        selection = {group[0]["group"] for group in selected}
        selected.extend([group for group in pool if group[0]["group"] not in selection][:target - len(selected)])
        picked.extend(selected)
    selection = {group[0]["group"] for group in picked}
    picked.extend([group for group in complete if group[0]["group"] not in selection][:size - len(picked)])
    return [row for group in picked for row in group]


def _row_lang(row: dict) -> str:
    if row.get("lang"):
        return row["lang"]
    words = " ".join(m["content"] for m in row["messages"] if m["role"] == "user")
    if CJK.search(words):
        return "mix" if len(ENGLISH_WORD.findall(words)) >= 3 else "zh"
    return "en"


def mix(
    rows: list[dict],
    work: Path,
    replay_path: Path,
    *,
    small: bool = False,
) -> dict:
    """Cap filtered buckets, sample replay by category, shuffle, and write the mix."""
    rng = random.Random(SEED)
    profile_rows = [row for row in rows if row["bucket"] == "B5"]
    fresh = profile_rows if small else _sample_profiles(profile_rows, 900, rng)
    reused = _sample_reuse([row for row in rows if row["bucket"] != "B5"], rng, small=small)
    replay = _sample_replay(replay_path, rng, small=small)
    combined = fresh + reused + replay
    rng.shuffle(combined)
    path = work / "sft_mix_v6.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in combined:
            trainer_row = {key: row[key] for key in TRAINER_FIELDS}
            handle.write(json.dumps(trainer_row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    stats = {
        "total": len(combined),
        "new_rows": len(fresh),
        "replay_rows": len(replay),
        "reused_rows": len(reused),
        "native_share": sum(bool(row["tools"]) for row in combined) / len(combined),
        "text_share": sum(not row["tools"] for row in combined) / len(combined),
        "ask_share": sum(row["category"] in {"ask", "missing", "v3_ask", "w2c_ask"} for row in combined) / len(combined),
        "profile_fill_share": sum(row["category"] in {"fill", "override", "personal", "home"}
                                  for row in combined) / len(combined),
        "by_bucket": dict(Counter(row["bucket"] for row in combined)),
        "by_lang": dict(Counter(_row_lang(row) for row in combined)),
        "by_generator": dict(Counter(row["generator"] for row in combined)),
        "by_source": dict(Counter(row["source"] for row in combined)),
        "by_category": dict(Counter(row["category"] for row in combined)),
        "requested": {
            "B5_rows": 0 if small else 900,
            "B5_triplets": 0 if small else 300,
            "reused_rows": 0 if small else sum(REUSE_QUOTAS.values()),
            "replay_rows": 0 if small else sum(REPLAY_QUOTAS.values()),
        },
        "actual": {
            "B5_rows": len(fresh),
            "B5_triplets": 0 if small else len(fresh) // 3,
            "reused_rows": len(reused),
            "replay_rows": len(replay),
        },
    }
    stats["shortfalls"] = {
        name: {"requested": stats["requested"][name], "actual": stats["actual"][name]}
        for name in stats["requested"]
        if stats["actual"][name] < stats["requested"][name]
    }
    _save_json(work / "data_stats_v6.json", stats)
    return stats
