#!/usr/bin/env python3
"""Fixed-seed stratified sample of the When2Call MCQ test prompts.

The official test has no gold "direct" labels (3652 = 1295 tool_call + 1062
request_for_info + 1295 cannot_answer). Default: 200 per gold class = 600.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_mcq import ANSWER_ORDER, write_bin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-bin", required=True)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    by = defaultdict(list)
    with open(a.in_jsonl) as f:
        for line in f:
            r = json.loads(line)
            by[r["correct_answer"]].append(r)

    rng = random.Random(a.seed)
    sample = []
    counts = {}
    # Only gold classes that exist; "direct" has support 0 in the official test.
    gold_classes = [c for c in ANSWER_ORDER if by[c]]
    for cat in gold_classes:
        items = list(by[cat])
        rng.shuffle(items)
        n = min(a.per_class, len(items))
        sample.extend(items[:n])
        counts[cat] = n
        leftover = len(items) - n
        if leftover < 0:
            pass
    rng.shuffle(sample)

    Path(a.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_jsonl, "w") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_bin(Path(a.out_bin), sample)
    meta = {
        "n": len(sample),
        "per_class_requested": a.per_class,
        "seed": a.seed,
        "gold_counts": counts,
        "uuids": [r["uuid"] for r in sample],
        "source_jsonl": a.in_jsonl,
        "note": "Stratified by gold correct_answer; official test has no gold 'direct' items.",
    }
    Path(a.out_jsonl).with_name("sample_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in meta if k != "uuids"}, indent=2))


if __name__ == "__main__":
    main()
