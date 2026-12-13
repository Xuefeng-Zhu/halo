#!/usr/bin/env python3
"""Grade ordered ACEBench outputs with the upstream eval_main.py."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Historical SageMaker drivers substitute these two defaults in the standalone script.
WORK = "/workspace/ace-sm/evalwork"
MODELS = ["base-4b", "sft-v2", "sft-v3", "gpt-6.1-terra", "gpt-6-luna", "mistral-small"]
NORMAL = ["normal_single_turn_single_function","normal_single_turn_parallel_function","normal_multi_turn_user_adjust","normal_multi_turn_user_switch","normal_similar_api","normal_preference","normal_atom_bool","normal_atom_enum","normal_atom_number","normal_atom_list","normal_atom_object_deep","normal_atom_object_short"]
SPECIAL = ["special_incomplete","special_error_param","special_irrelevant"]
CATS = NORMAL + SPECIAL


def aggregate(scores):
    if {key for key in scores if not key.startswith("_")} != set(CATS):
        raise ValueError("Expected all 15 non-agent category scores")
    for cat in CATS:
        accuracy = scores[cat]["accuracy"]
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError(f"{cat}: accuracy outside [0,1]")
    normal = sum(scores[c]["accuracy"] for c in NORMAL) / len(NORMAL)
    special = sum(scores[c]["accuracy"] for c in SPECIAL) / len(SPECIAL)
    weighted = (0.578 * normal + 0.2676 * special) / (0.578 + 0.2676)
    return {"_normal": round(normal, 3), "_special": round(special, 3),
            "_overall_non_agent": round(weighted, 3)}


def grade(args, work):
    shutil.copytree(args.root, work, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "fig", "docs", "result_all", "score_all", "result_excel"))
    scores, details = {}, {}
    for model in args.model or MODELS:
        for lang in ("zh", "en"):
            source = args.raw / f"result_{lang}" / model
            if not args.model and not source.exists():
                continue
            shutil.copytree(source, work / "result_all" / f"result_{lang}" / model)
            log = args.out / f"eval_log_{lang}_{model}.txt"
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(
                    [sys.executable, "eval_main.py", "--language", lang, "--model", model,
                     "--category", *CATS], cwd=work, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"ACEBench grader failed for {lang}/{model}. See {log}")
            categories = {}
            for cat in CATS:
                path = work / "score_all" / f"score_{lang}" / model / f"data_{cat}_score.json"
                with path.open(encoding="utf-8") as stream:
                    meta = json.loads(next(stream))
                    details[f"{lang}/{model}/{cat}"] = [json.loads(line) for line in stream if line.strip()]
                categories[cat] = {"accuracy": meta["accuracy"], "correct": meta["correct_count"],
                                   "total": meta["total_count"]}
            categories.update(aggregate(categories))
            scores.setdefault(model, {})[lang] = categories
    if not scores:
        raise ValueError("No model outputs to grade")
    (args.out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n", encoding="utf-8")
    (args.out / "error_details.json").write_text(json.dumps(details, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/workspace/benchmark-research/ACEBench"))
    parser.add_argument("--work-parent", type=Path, default=Path(WORK))
    parser.add_argument("--model", action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work_parent) as scratch:
        grade(args, Path(scratch) / "ACEBench")


if __name__ == "__main__":
    main()
