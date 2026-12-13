"""Nebius embeddings for decontamination only. Never used as training text. Never prints the key.

Uses a hard request timeout and an on-disk cache so a stalled HTTPS call cannot
block the orchestrator forever, and so decon can resume without re-embedding.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import requests

from costs import add_cost, embed_cost, load_state
from paths import EMBED_MODEL, work

BASE = "https://api.tokenfactory.nebius.com/v1"
# Short strings are enough to catch near-copies; huge MCQ payloads must not go on the wire.
MAX_CHARS = 1024
CONNECT_TIMEOUT = 10
READ_TIMEOUT = 45
BATCH = 64
CACHE = work("embed_cache.npz")
INDEX = work("embed_cache_index.json")


def _key() -> str:
    k = os.environ.get("NEBIUS_API_KEY") or ""
    if not k:
        raise SystemExit("NEBIUS_API_KEY is not set (needed for decontamination embeddings only)")
    return k


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_cache() -> dict[str, np.ndarray]:
    if not CACHE.exists() or not INDEX.exists():
        return {}
    try:
        hashes = json.loads(INDEX.read_text())
        data = np.load(CACHE, allow_pickle=False)
        vecs = data["vecs"]
        if len(hashes) != len(vecs):
            return {}
        return {h: vecs[i] for i, h in enumerate(hashes)}
    except Exception:
        return {}


def _save_cache(cache: dict[str, np.ndarray]) -> None:
    if not cache:
        return
    hashes = list(cache.keys())
    vecs = np.stack([cache[h] for h in hashes]).astype(np.float32)
    # np.savez appends .npz unless the path already ends with it, so the
    # temp name must end in .npz or os.replace looks for a file that was never written.
    tmp_npz = Path(str(CACHE) + ".tmp.npz")
    tmp_idx = Path(str(INDEX) + ".tmp")
    np.savez(tmp_npz, vecs=vecs)
    tmp_idx.write_text(json.dumps(hashes))
    os.replace(tmp_npz, CACHE)
    os.replace(tmp_idx, INDEX)


def _post_batch(texts: list[str]) -> tuple[list[list[float]], int]:
    body = {"model": EMBED_MODEL, "input": texts}
    headers = {"Authorization": "Bearer " + _key(), "Content-Type": "application/json"}
    last = None
    for attempt in range(5):
        try:
            r = requests.post(
                BASE + "/embeddings",
                headers=headers,
                json=body,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            )
            if r.status_code >= 500 or r.status_code == 429:
                last = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code >= 300:
                raise RuntimeError(f"embed HTTP {r.status_code}: {(r.text or '')[:200]}")
            data = r.json()
            vecs = [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
            u = data.get("usage") or {}
            tok = u.get("prompt_tokens") or u.get("total_tokens") or 0
            return vecs, tok
        except (requests.Timeout, requests.ConnectionError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"embed failed after retries: {type(last).__name__}: {last}")


def embed(texts: list[str], batch: int = BATCH, tag: str = "embed") -> list[list[float]]:
    """Embed texts, truncating and caching. Returns vectors aligned with `texts`."""
    clipped = [(t or "")[:MAX_CHARS] for t in texts]
    cache = _load_cache()
    missing_idx = [i for i, t in enumerate(clipped) if _h(t) not in cache]
    print(f"embed {tag}: {len(texts)} texts, {len(texts) - len(missing_idx)} cached, {len(missing_idx)} to fetch", flush=True)
    total_tok = 0
    billed_tok = 0
    fetched = 0
    t0 = time.time()
    for start in range(0, len(missing_idx), batch):
        chunk_i = missing_idx[start:start + batch]
        chunk = [clipped[i] for i in chunk_i]
        vecs, tok = _post_batch(chunk)
        total_tok += tok
        fetched += len(chunk)
        for i, v in zip(chunk_i, vecs):
            cache[_h(clipped[i])] = np.asarray(v, dtype=np.float32)
        if fetched % (batch * 8) == 0 or start + batch >= len(missing_idx):
            _save_cache(cache)
            delta = total_tok - billed_tok
            if delta:
                add_cost(tag, EMBED_MODEL, embed_cost(delta), {"prompt_tokens": delta, "n": fetched, "batch": False})
                billed_tok = total_tok
            print(
                f"embed {tag}: fetched {fetched}/{len(missing_idx)} in {time.time() - t0:.1f}s",
                flush=True,
            )
    if fetched:
        _save_cache(cache)
        delta = total_tok - billed_tok
        if delta:
            add_cost(tag, EMBED_MODEL, embed_cost(delta), {"prompt_tokens": delta, "n": fetched, "batch": False})
    out = []
    for t in clipped:
        v = cache.get(_h(t))
        if v is None:
            raise RuntimeError("embed cache miss after fetch")
        out.append(v.tolist() if hasattr(v, "tolist") else v)
    print(f"embed {tag}: done n={len(out)} new_cost_tokens={total_tok} spent=${load_state().get('spent_usd') or 0:.4f}", flush=True)
    return out
