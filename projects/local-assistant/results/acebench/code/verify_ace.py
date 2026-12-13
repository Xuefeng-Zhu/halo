#!/usr/bin/env python3
"""Run the bilingual ACEBench non-agent evaluation or summarize stored category scores."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import ace_gen
import score

REVISION = "56dd66cf6439b0d9655ee1b353e4cd745c6f664e"


def verify_coverage(root, raw, model):
    for lang, expected_turns in (("zh", 967), ("en", 973)):
        turns = units = 0
        for cat in score.CATS:
            inputs = ace_gen.read_rows(root / "data_all" / f"data_{lang}" / f"data_{cat}.json")
            answers = ace_gen.read_rows(raw / f"result_{lang}" / model / f"data_{cat}_result.json")
            ids = [row["id"] for row in inputs]
            if (len(ids) != len(set(ids)) or ids != [row["id"] for row in answers]
                    or not all(isinstance(r.get("result"), str) and r["result"].strip() for r in answers)):
                raise ValueError(f"{lang}/{cat}: expected one nonblank answer per ordered input ID")
            turns += len(ids)
            units += len({i.rsplit("_", 1)[0] for i in ids}) if "normal_multi_turn" in cat else len(ids)
        if (turns, units) != (expected_turns, 850):
            raise ValueError(f"{lang}: unexpected coverage ({turns} turns, {units} units)")
        sys.stdout.write(f"{lang}: {turns} turns, {units} scored units\n")
        sys.stdout.flush()


def headline(path, model):
    categories = json.loads(path.read_text(encoding="utf-8"))[model]
    results = {lang: round(score.aggregate(categories[lang])["_overall_non_agent"] * 100, 1)
               for lang in ("zh", "en")}
    return {**results, "overall": round((results["zh"] + results["en"]) / 2, 2)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model label used in results")
    parser.add_argument("--url", help="Base URL of llama-server serving one GGUF")
    parser.add_argument("--root", type=Path, default=Path("/tmp/ACEBench"))
    parser.add_argument("--out", type=Path, help="New or empty directory")
    parser.add_argument("--from-scores", "--score-only", type=Path, metavar="SCORES_JSON")
    args = ace_gen.parse_args(parser, argv)
    if args.from_scores:
        path = args.from_scores
    else:
        if not args.out or not args.url:
            parser.error("generation requires --out and --url")
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("--out must be new or empty")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.root, text=True).strip()
        if revision != REVISION:
            parser.error(f"ACEBench must be checked out at {REVISION}")
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "data_all", "category.py",
                        "eval_main.py", "model_inference", "model_eval"], cwd=args.root, check=True)
        if args.out.resolve().is_relative_to(args.root.resolve()):
            parser.error("--out must be outside the ACEBench checkout")
        ace_gen.main(["--model", args.model, "--url", args.url, "--root", str(args.root),
                      "--out", str(args.out)] + (["--allow-python-other"] if args.allow_python_other else []))
        verify_coverage(args.root, args.out, args.model)
        subprocess.run([sys.executable, str(Path(__file__).with_name("score.py")),
                        str(args.out), str(args.out), "--root", str(args.root),
                        "--model", args.model, "--work-parent", str(args.out)], check=True)
        path = args.out / "scores.json"
    sys.stdout.write(json.dumps({args.model: headline(path, args.model)}) + "\n")


if __name__ == "__main__":
    main()
