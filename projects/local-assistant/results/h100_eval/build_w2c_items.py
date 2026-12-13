#!/usr/bin/env python3
"""Rebuild the 600-item When2Call generation sample (w2c_items.jsonl) from the public When2Call test MCQ file.

The schema normalization is shared with results/when2call/generation/code/prep.py through w2c_sample.py. The output
must hash to EXPECTED_SHA256, the file used for the published and the H100 runs.
usage: build_w2c_items.py WHEN2CALL_CHECKOUT OUT_JSONL
Environment: W2C_META overrides the path of sample_meta.json (used inside the Modal container).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE.parent / "when2call/generation/code", Path("/code/w2c")):
    if (candidate / "w2c_sample.py").is_file():
        sys.path.insert(0, str(candidate))
import w2c_sample  # noqa: E402

EXPECTED_SHA256 = "1566e277637ca17571a0492a8c9d54e62f4b6c0c88a56a40a29af9e83210278a"
WHEN2CALL_COMMIT = w2c_sample.WHEN2CALL_COMMIT


def build(checkout, meta=None):
    meta = meta or w2c_sample.sample_meta_path()
    uuids = json.loads(Path(meta).read_text())["uuids"]
    return w2c_sample.build_items(Path(checkout) / "data/test/when2call_test_mcq.jsonl", uuids)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    text = build(sys.argv[1])
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"When2Call sample hash mismatch: {digest}")
    Path(sys.argv[2]).write_text(text)
    print(f"{sys.argv[2]}: 600 items, sha256 {digest}")


if __name__ == "__main__":
    main()
