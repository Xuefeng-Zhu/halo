"""Quality layer 3: near-duplicate removal inside the OOD set + overlap check against training data and the old 210-item test set.

Similarity = OpenAI text-embedding-3-small (256-d) cosine AND character 4-gram Jaccard on the concatenated user turns.
An item is dropped when cos >= COS_T or jaccard >= JAC_T against (b) any training user message
(sft_mix.jsonl v1 + sft_mix_v2.jsonl), or (c) any old local test item; or (a) cos >= COS_DUP / jaccard >= JAC_T vs an earlier kept OOD item of the same category
(cross-category pairs are kept on purpose: ask-vs-single and confirm-vs-single minimal pairs are contrastive tests). Training-set embeddings are cached outside the repo.
  python dedup_overlap.py  (needs numpy)  -> ood_test.jsonl, qc_layer3.json, qc_layer3_dropped.jsonl
"""
import collections
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path("/workspace/local-assistant-work/data")
CACHE = Path("/workspace/local-assistant-work/ood_emb")
CACHE.mkdir(parents=True, exist_ok=True)
COS_T, JAC_T = 0.92, 0.6   # vs training data / old test set
COS_DUP = 0.78              # within-set, same category (inspected top pairs: >=0.78 were paraphrases of one scenario)
EMB_MODEL, DIM = "text-embedding-3-small", 256
USAGE_LOG = HERE / "raw" / "usage_log.jsonl"


def embed(texts):
    out = []
    for i in range(0, len(texts), 512):
        batch = [t[:2000] or " " for t in texts[i:i + 512]]
        req = urllib.request.Request("https://api.openai.com/v1/embeddings", method="POST",
                                     data=json.dumps({"model": EMB_MODEL, "input": batch, "dimensions": DIM}).encode(),
                                     headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=300))
        with open(USAGE_LOG, "a") as lf:
            lf.write(json.dumps({"provider": "openai", "model": EMB_MODEL, "prompt": d["usage"]["prompt_tokens"], "completion": 0}) + "\n")
        out += [e["embedding"] for e in d["data"]]
    a = np.array(out, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def grams(t, n=4):
    t = "".join(t.lower().split())
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jac(a, b):
    return len(a & b) / max(1, len(a | b))


def user_text(msgs):
    return "\n".join(m["content"] for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str))


def ref_texts():
    p = CACHE / "ref_texts.json"
    if p.exists():
        return json.loads(p.read_text())
    train = set()
    for f in ("sft_mix.jsonl", "sft_mix_v2.jsonl"):
        for x in open(DATA / f):
            r = json.loads(x)
            t = user_text(r["messages"])
            if t:
                train.add(t[:2000])
    old = sorted({user_text(json.loads(x)["messages"]) for x in open(DATA / "local_assistant_test.jsonl")})
    d = {"train": sorted(train), "old_test": old}
    p.write_text(json.dumps(d, ensure_ascii=False))
    return d


def ref_emb(name, texts):
    p = CACHE / f"{name}_{EMB_MODEL}_{DIM}.npy"
    if p.exists():
        e = np.load(p)
        if len(e) == len(texts):
            return e
    e = embed(texts)
    np.save(p, e)
    return e


def main():
    rows = [json.loads(x) for x in open(HERE / "verified.jsonl")]
    rows.sort(key=lambda r: r["id"])
    texts = [user_text(r["messages"]) for r in rows]
    E = embed(texts)
    refs = ref_texts()
    Rtr, Rold = ref_emb("train", refs["train"]), ref_emb("old_test", refs["old_test"])
    G = [grams(t) for t in texts]
    kept, dropped, stats = [], [], []
    for i, r in enumerate(rows):
        reason = None
        info = {}
        for name, R, rt in (("train", Rtr, refs["train"]), ("old_test", Rold, refs["old_test"])):
            sims = R @ E[i]
            top = np.argsort(-sims)[:20]
            best_j = max(jac(G[i], grams(rt[j])) for j in top)
            info[name] = {"max_cos": float(sims[top[0]]), "nn": rt[top[0]][:120], "max_jaccard_top20": best_j}
            if sims[top[0]] >= COS_T or best_j >= JAC_T:
                reason = reason or f"overlap_{name}"
        for k in kept:
            c = float(E[i] @ E[k]); j = jac(G[i], G[k])
            if (c >= COS_DUP or j >= JAC_T) and rows[k]["category"] == r["category"]:
                reason = reason or "near_duplicate"; info["dup_of"] = rows[k]["id"]; info["dup_cos"] = c
                break
        stats.append({"id": r["id"], **{f"{n}_cos": info[n]["max_cos"] for n in ("train", "old_test")}})
        if reason:
            dropped.append({"id": r["id"], "reason": reason, "category": r["category"], "user": texts[i][:200], **info})
        else:
            kept.append(i)
    out = [rows[i] for i in kept]
    with open(HERE / "ood_test.jsonl", "w") as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(HERE / "qc_layer3_dropped.jsonl", "w") as fo:
        for d in dropped:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    trc = np.array([s["train_cos"] for s in stats]); olc = np.array([s["old_test_cos"] for s in stats])
    n = len(out)
    rep = {"in": len(rows), "layer3_dropped": len(dropped), "final": n, "thresholds": {"overlap_cos": COS_T, "char4_jaccard": JAC_T, "within_set_same_category_cos": COS_DUP},
           "drop_reasons": collections.Counter(d["reason"] for d in dropped),
           "nearest_train_cos": {"mean": float(trc.mean()), "p50": float(np.median(trc)), "p95": float(np.percentile(trc, 95)), "max": float(trc.max())},
           "nearest_old_test_cos": {"mean": float(olc.mean()), "p50": float(np.median(olc)), "p95": float(np.percentile(olc, 95)), "max": float(olc.max())},
           "n_train_ref_texts": len(refs["train"]), "n_old_test_texts": len(refs["old_test"]),
           "by_category": collections.Counter(r["category"] for r in out), "by_lang": collections.Counter(r["lang"] for r in out),
           "by_generator": collections.Counter(r["generator"] for r in out),
           "zh_or_mix_share": sum(r["lang"] != "en" for r in out) / max(1, n)}
    rep["balance_check"] = {"target_per_category": 33, "categories_below_25": [c for c, v in rep["by_category"].items() if v < 25],
                            "zh_mix_target": 0.35, "zh_mix_ok": abs(rep["zh_or_mix_share"] - 0.35) <= 0.07}
    (HERE / "qc_layer3.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
