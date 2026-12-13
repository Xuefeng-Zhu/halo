#!/usr/bin/env python3
"""Rebuild the 600-item When2Call generation sample (items.jsonl) from the public When2Call test MCQ file.

usage: prep.py [WHEN2CALL_CHECKOUT] [OUT_JSONL]
WHEN2CALL_CHECKOUT defaults to $W2C_CHECKOUT; OUT_JSONL defaults to items.jsonl. The schema normalization lives in
w2c_sample.py (shared with results/h100_eval/build_w2c_items.py, which also checks the SHA-256 of the result).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w2c_sample  # noqa: E402


def main(argv):
    checkout = argv[0] if argv else os.environ.get("W2C_CHECKOUT")
    if not checkout:
        raise SystemExit(__doc__)
    out = Path(argv[1] if len(argv) > 1 else "items.jsonl")
    text = w2c_sample.build_items(Path(checkout) / "data/test/when2call_test_mcq.jsonl")
    out.write_text(text)
    print(f"{out}: {text.count(chr(10))} items")


if __name__ == "__main__":
    main(sys.argv[1:])
