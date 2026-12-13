#!/usr/bin/env python3
"""Append a timeout/skip row for the in-progress item so --resume will pass it.

Usage: timeout_skip.py scores.jsonl heartbeat.json [reason]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def already(out: Path, uuid: str) -> bool:
    if not out.exists():
        return False
    for line in out.read_text().splitlines():
        if not line.strip():
            continue
        try:
            if json.loads(line).get("uuid") == uuid:
                return True
        except Exception:
            if f'"uuid":"{uuid}"' in line:
                return True
    return False


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: timeout_skip.py scores.jsonl heartbeat.json [reason]", file=sys.stderr)
        return 2
    out = Path(argv[1])
    hb = Path(argv[2])
    reason = argv[3] if len(argv) > 3 else "timeout"
    if not hb.exists():
        print(f"no heartbeat at {hb}; nothing to skip", file=sys.stderr)
        return 0
    info = json.loads(hb.read_text())
    uuid = info["uuid"]
    if already(out, uuid):
        print(f"already scored {uuid}; dropping heartbeat", file=sys.stderr)
        hb.unlink(missing_ok=True)
        return 0
    row = {
        "uuid": uuid,
        "target_index": int(info.get("target_index", -1)),
        "n_tools": int(info.get("n_tools", -1)),
        "n_prompt_tokens": int(info.get("n_prompt_tokens", -1)),
        "pred_acc": -1,
        "pred_acc_norm": -1,
        "overflow": False,
        "timeout": True,
        "skip_reason": reason,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
    print(
        f"SKIP {reason} uuid={uuid} index={info.get('index')} "
        f"n_prompt={row['n_prompt_tokens']}",
        file=sys.stderr,
    )
    hb.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
