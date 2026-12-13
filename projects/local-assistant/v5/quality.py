"""Four-set decontamination, deterministic replay, and SFT mix output."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

TARGETS = {"B1": 900, "B2": 800, "B3": 450, "B4": 450}
SEED = 20261207
V4_WORK = Path("/workspace/local-assistant-work/v4")
REPLAY_QUOTAS = {
    "w2c_decline": 400,
    "nearmiss": 400,
    "v3_behaviors": 500,
    "xlam_toolace": 500,
    "local": 200,
    "native_multiturn": 150,
    "error_param": 150,
    "parallel_clean": 100,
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
    return {
        "row_index": index,
        "messages": [{"role": "user", "content": user} for user in [*users, *turns]],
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


def _sample_replay(path: Path, rng: random.Random) -> list[dict]:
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
        total = sum(map(len, strata.values()))
        if total < quota:
            raise RuntimeError(f"v4 replay stratum {group} has {total} rows, requires {quota}")
        shares = {key: quota * len(pool) / total for key, pool in strata.items()}
        counts = {key: math.floor(share) for key, share in shares.items()}
        ranked = sorted(strata, key=lambda key: (counts[key] - shares[key], key))
        for key in ranked[: quota - sum(counts.values())]:
            counts[key] += 1
        for key in sorted(strata):
            for row in rng.sample(strata[key], counts[key]):
                replay.append({**row, "bucket": f"replay:{group}", "generator": "v4_replay"})
    return replay


def _select_rows(rows: list[dict], bucket: str, target: int, rng: random.Random) -> list[dict]:
    if bucket in {"B1", "B3"}:
        triplets = defaultdict(list)
        for row in rows:
            triplets[row["group"]].append(row)
        groups = [group for group in triplets.values() if len(group) == 3]
        rng.shuffle(groups)
        return [row for group in groups for row in group][:target]
    rng.shuffle(rows)
    return rows[:target]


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
    replay_path: Path | None = None,
    targets: dict[str, int] = TARGETS,
) -> dict:
    """Cap filtered buckets, sample replay by category, shuffle, and write the mix."""
    rng = random.Random(SEED)
    fresh = []
    selected_counts = {}
    for bucket, target in targets.items():
        kept = _select_rows([row for row in rows if row["bucket"] == bucket], bucket, target, rng)
        selected_counts[bucket] = len(kept)
        fresh.extend(kept)
    replay = _sample_replay(replay_path, rng) if replay_path is not None else []
    combined = fresh + replay
    rng.shuffle(combined)
    path = work / "sft_mix_v5.jsonl"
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
        "targets": targets,
        "shortfall": {bucket: targets[bucket] - count for bucket, count in selected_counts.items()},
        "by_bucket": dict(Counter(row["bucket"] for row in combined)),
        "by_lang": dict(Counter(_row_lang(row) for row in combined)),
        "by_generator": dict(Counter(row["generator"] for row in combined)),
        "by_source": dict(Counter(row["source"] for row in combined)),
        "by_category": dict(Counter(row["category"] for row in combined)),
    }
    _save_json(work / "data_stats_v5.json", stats)
    return stats
