#!/usr/bin/env python3
"""After a model finishes (or to refresh partial docs): write official metrics and patch the README tables."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "when2call"
PY = "/workspace/local-assistant-work/.venv/bin/python"
TAGS = ["sft-v3", "base-4b", "sft-v2"]
N_FULL = 3652
LABEL = {"sft-v3": "sft-v3 (Qwen3.5-4B SFT v3)", "base-4b": "base-4b (Qwen3.5-4B)", "sft-v2": "sft-v2 (Qwen3.5-4B SFT v2)"}


def score_specs(complete_only: bool):
    specs = []
    for tag in TAGS:
        p = RES / "raw" / f"{tag}.jsonl"
        if not p.exists() or p.stat().st_size == 0:
            continue
        n = sum(1 for line in p.open() if line.strip())
        if complete_only and n < N_FULL:
            continue
        if n == 0:
            continue
        specs.append(f"{tag}={p}")
    return specs


def run_report(out_json: Path, out_md: Path, uuids: Path | None, complete_only: bool) -> str:
    specs = score_specs(complete_only=complete_only)
    if not specs:
        out_json.write_text("{}\n")
        out_md.write_text("_no complete scores yet_\n")
        return "_no complete scores yet_"
    cmd = [PY, str(HERE / "report.py"), "--scores", *specs, "--out-json", str(out_json), "--out-md", str(out_md)]
    if uuids:
        cmd += ["--uuids-json", str(uuids)]
    subprocess.check_call(cmd)
    return out_md.read_text().strip()


def replace_block(text: str, begin: str, end: str, body: str) -> str:
    a = text.find(begin)
    b = text.find(end)
    if a < 0 or b < 0 or b < a:
        raise SystemExit(f"missing markers {begin} {end}")
    return text[: a + len(begin)] + "\n\n" + body.strip() + "\n\n" + text[b:]


def counts() -> str:
    rows = []
    for tag in TAGS:
        p = RES / "raw" / f"{tag}.jsonl"
        n = sum(1 for line in p.open() if line.strip()) if p.exists() else 0
        status = "done" if n >= N_FULL else ("in progress" if n else "not started")
        rows.append(f"| {tag} | {n} / {N_FULL} | {status} |")
    return "| Model | items scored | status |\n|---|---:|---|\n" + "\n".join(rows)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    full_md = run_report(RES / "metrics.json", RES / "table.md", None, complete_only=True)
    sample_md = run_report(
        RES / "sample_metrics.json",
        RES / "sample_table.md",
        RES / "sample_meta.json",
        complete_only=False,
    )
    # sample table is only meaningful once a model has all 600 sample uuids
    sample = json.loads((RES / "sample_meta.json").read_text())
    sample_uuids = set(sample["uuids"])
    # rewrite sample_metrics to only include tags with a complete sample
    sm = json.loads((RES / "sample_metrics.json").read_text()) if (RES / "sample_metrics.json").exists() else {}
    keep = {}
    for tag, s in sm.items():
        if s.get("n", 0) >= len(sample_uuids):
            keep[tag] = s
    (RES / "sample_metrics.json").write_text(json.dumps(keep, indent=2) + "\n")
    if keep:
        # regenerate sample md from filtered json via a temp run? easier to rerun report on only complete tags
        specs = []
        for tag in TAGS:
            if tag in keep:
                specs.append(f"{tag}={RES / 'raw' / (tag + '.jsonl')}")
        if specs:
            subprocess.check_call(
                [PY, str(HERE / "report.py"), "--scores", *specs,
                 "--out-json", str(RES / "sample_metrics.json"),
                 "--out-md", str(RES / "sample_table.md"),
                 "--uuids-json", str(RES / "sample_meta.json")]
            )
            sample_md = (RES / "sample_table.md").read_text().strip()
        else:
            sample_md = "_sample subset not complete for any model yet_"
    else:
        sample_md = "_sample subset not complete for any model yet_"

    readme = (RES / "README.md").read_text()
    readme = replace_block(readme, "<!-- BEGIN_STATUS -->", "<!-- END_STATUS -->", counts())
    readme = replace_block(readme, "<!-- BEGIN_FULL_TABLE -->", "<!-- END_FULL_TABLE -->", full_md)
    readme = replace_block(readme, "<!-- BEGIN_SAMPLE_TABLE -->", "<!-- END_SAMPLE_TABLE -->", sample_md)
    (RES / "README.md").write_text(readme)
    print("updated README")
    print("FULL:\n", full_md)
    print("SAMPLE:\n", sample_md)


if __name__ == "__main__":
    main()
