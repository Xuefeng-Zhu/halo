"""Decontaminate against BFCL, ACEBench, When2Call test, and our OOD set."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

from paths import ACE_DIR, BFCL_DIR, LA, OOD_PATH, W2C_TEST_DIR, work

sys.path.insert(0, str(LA))
import build_data as B  # noqa: E402


def _json_or_jsonl(path: Path):
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
    except json.JSONDecodeError:
        pass
    return [json.loads(l) for l in raw.splitlines() if l.strip()]


def _walk_user_text(obj, out: list[str]):
    if isinstance(obj, str):
        if len(obj.strip()) >= 4:
            out.append(obj)
        return
    if isinstance(obj, dict):
        if obj.get("role") == "user" and isinstance(obj.get("content"), str):
            out.append(obj["content"])
            return
        for k in ("question", "content", "user", "prompt", "query"):
            if k in obj:
                _walk_user_text(obj[k], out)
        return
    if isinstance(obj, list):
        for x in obj:
            _walk_user_text(x, out)


def ace_users_and_tools():
    users, tools = [], set()
    if not ACE_DIR.exists():
        return users, tools
    for f in ACE_DIR.glob("data_*/*.json"):
        if "possible_answer" in str(f):
            continue
        try:
            items = _json_or_jsonl(f)
        except Exception:
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            _walk_user_text(it.get("question"), users)
            fn = it.get("function") or it.get("functions") or []
            if isinstance(fn, dict):
                fn = [fn]
            for t in fn:
                if isinstance(t, dict):
                    n = t.get("name") or (t.get("function") or {}).get("name") if isinstance(t.get("function"), dict) else t.get("name")
                    if isinstance(n, str):
                        tools.add(n)
    return users, tools


def w2c_users_and_tools():
    users, tools = [], set()
    if not W2C_TEST_DIR.exists():
        return users, tools
    for f in W2C_TEST_DIR.glob("*.jsonl"):
        for line in f.open():
            o = json.loads(line)
            q = o.get("question")
            if isinstance(q, str):
                users.append(q)
            for t in o.get("tools") or []:
                if isinstance(t, str):
                    try:
                        t = json.loads(t)
                    except json.JSONDecodeError:
                        continue
                if isinstance(t, dict):
                    n = t.get("name") or (t.get("function") or {}).get("name")
                    if isinstance(n, str):
                        tools.add(n)
    return users, tools


def ood_users_and_tools():
    users, tools = [], set()
    if not OOD_PATH.exists():
        return users, tools
    for line in OOD_PATH.open():
        r = json.loads(line)
        for m in r.get("messages") or []:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                users.append(m["content"])
        ts = r.get("tools")
        if isinstance(ts, str):
            ts = json.loads(ts)
        for t in ts or []:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            if fn.get("name"):
                tools.add(fn["name"])
    return users, tools


def candidate_users(item: dict) -> list[str]:
    o = item.get("out") or {}
    keys = ("user", "user_1", "user_2", "yes_user", "no_user", "answer_user")
    out = [o[k] for k in keys if isinstance(o.get(k), str) and o[k].strip()]
    for m in item.get("messages") or []:
        if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip():
            out.append(m["content"])
    # unique, order preserved
    seen, uniq = set(), []
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def candidate_tools(item: dict) -> set[str]:
    ts = item.get("tools") or []
    if isinstance(ts, str):
        ts = json.loads(ts)
    names = set()
    for t in ts:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if fn.get("name") and fn["name"] != "escalate_to_cloud":
            names.add(fn["name"])
    return names


def build_index(*, extra_users=(), write_meta=True):
    bfcl_users = B.bfcl_prompts(str(BFCL_DIR)) if BFCL_DIR.exists() else []
    ace_u, ace_t = ace_users_and_tools()
    w2c_u, w2c_t = w2c_users_and_tools()
    ood_u, ood_t = ood_users_and_tools()
    all_users = list(bfcl_users) + ace_u + w2c_u + ood_u
    tools = ace_t | w2c_t | ood_t
    decon = B.Decon([*all_users, *extra_users])
    # Persist only counts, never the test text, in the work dir stats.
    meta = {
        "n_bfcl": len(bfcl_users), "n_ace": len(ace_u), "n_w2c": len(w2c_u),
        "n_ood": len(ood_u), "n_test_tools": len(tools),
    }
    if write_meta:
        work("decon_index_meta.json").write_text(json.dumps(meta, indent=1))
    return decon, all_users, tools, meta


def run(items: list[dict], tag: str = "decon", *, index=None, embed_test=None,
        all_candidate_turns=False, stats_path: Path | None = None) -> tuple[list[dict], dict]:
    from embed import embed
    decon, test_users, test_tools, meta = index if index is not None else build_index()
    texts, owners = [], []
    for i, it in enumerate(items):
        us = candidate_users(it)
        turns = us if all_candidate_turns else us[:1]
        texts.extend(turns or [""])
        owners.extend([i] * max(len(turns), 1))
    print(f"decon index ready test_users={len(test_users)} candidates={len(items)}", flush=True)
    E = np.array(embed(texts, tag="embed_candidates"), dtype=np.float32)
    T = np.array(
        embed_test(test_users) if embed_test is not None else embed(test_users, tag="embed_test"),
        dtype=np.float32,
    )
    print("decon embeddings ready, computing max cosine", flush=True)
    E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-8, None)
    T /= np.clip(np.linalg.norm(T, axis=1, keepdims=True), 1e-8, None)
    # chunked max cosine to cap memory
    max_by_text = np.full(len(texts), -1.0, dtype=np.float32)
    step = 512
    for i in range(0, len(T), step):
        chunk = T[i:i + step]
        sim = E @ chunk.T
        max_by_text = np.maximum(max_by_text, sim.max(axis=1))
    max_cos = np.full(len(items), -1.0, dtype=np.float32)
    np.maximum.at(max_cos, owners, max_by_text)
    kept, drop = [], collections.Counter()
    seen = set()
    for it, s in zip(items, max_cos):
        names = candidate_tools(it)
        if names & test_tools:
            drop["test_tool_name"] += 1
            continue
        if float(s) >= 0.85:
            drop["embedding>=0.85"] += 1
            continue
        users = candidate_users(it)
        if any(decon.hit(u) for u in users):
            drop["ngram_or_exact"] += 1
            continue
        key = (B.norm_words(" ".join(users)), tuple(sorted(names)))
        key_s = " ".join(key[0]) + "|" + ",".join(key[1])
        if key_s in seen:
            drop["near_duplicate"] += 1
            continue
        seen.add(key_s)
        it = dict(it)
        it["test_max_cos"] = round(float(s), 4)
        kept.append(it)
    st = {
        "in": len(items), "kept": len(kept), "dropped": dict(drop),
        "max_cos_mean": float(max_cos.mean()) if len(max_cos) else 0,
        "max_cos_p95": float(np.percentile(max_cos, 95)) if len(max_cos) else 0,
        "max_cos_max": float(max_cos.max()) if len(max_cos) else 0,
        **meta,
    }
    (stats_path or work(f"{tag}_stats.json")).write_text(json.dumps(st, indent=1))
    return kept, st
