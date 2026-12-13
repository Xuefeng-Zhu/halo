#!/usr/bin/env python3
"""Validate and summarize a matched base vs v4 run (modal_eval.py or rerun_local.py output) or the saved evidence.

usage: summarize.py RUN_DIR OUT_DIR [--judge] [--judge-cap USD] [--skip-w2c] [--seeds 0,1,2] [--allow-unbound-labels]

RUN_DIR is either
  * a run directory (manifest.json, acebench/<tag>/scores.json, when2call/<tag>.jsonl raw replies, optionally
    when2call/<tag>.judge-terra.jsonl labels), or
  * this directory (results/h100_eval): manifest.json plus runs/<tag>/scores.json and runs/<tag>/<tag>.judge-terra.jsonl.
<tag> is <model>_seed<seed>, for example sft-v4_seed1.

Recomputing from the saved labels needs no API key, no cost file and no network:
  python summarize.py projects/local-assistant/results/h100_eval /tmp/h100_check
Only --judge sends free-text replies to the test-only Terra judge (judge.py; OPENAI_API_KEY and httpx). --skip-w2c
summarizes ACEBench alone (the token-free rerun does this unless it is given --judge).

Before anything is judged or summed, and before any paid call, the script checks:
  * the run set is exactly {base-4b, sft-v4} x seeds, with no duplicate or missing pair;
  * every ACEBench score file holds all 15 non-agent categories for zh and en;
  * every run has its saved labels or its raw replies (a later run with neither is rejected even when judging is on),
    and each such file covers exactly the 600 sampled question UUIDs once each;
  * every saved label is one of the four valid labels; a failed label (judge_fail, error, empty) is retried only with
    --judge, otherwise it is an error;
  * every saved label file belongs to its run: labels_manifest.json (next to manifest.json, or written by an earlier
    summary to OUT_DIR) records the SHA-256, the correct count and the total of each run's label file, keyed by model
    and seed. A label file copied from another run is rejected. Labels that were just produced by --judge are bound by
    writing labels_manifest.json to OUT_DIR; saved labels with no manifest are rejected unless --allow-unbound-labels.
Any gap stops the run with an error.
Writes OUT_DIR/summary.json (per run, mean and sample std), OUT_DIR/table.md and OUT_DIR/metrics/<tag>.json.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

LA = Path(__file__).resolve().parents[2]
W2C_CODE = LA / "results/when2call/generation/code"
SAMPLE_META = LA / "results/when2call/sample_meta.json"
sys.path.insert(0, str(LA / "results/acebench/code"))
import score  # noqa: E402

MODELS = ("base-4b", "sft-v4")
W2C_KEYS = ["accuracy", "recall_tool_call", "recall_request_for_info", "recall_cannot_answer", "macro_f1_3class"]
LABELS = {"direct_answer", "tool_call", "request_for_info", "cannot_answer"}
FAILED = {"judge_fail", "error", "empty"}
LABELS_MANIFEST = "labels_manifest.json"


class RunError(SystemExit):
    """A run that is incomplete, duplicated or inconsistent."""

    def __init__(self, message):
        super().__init__(f"summarize.py: {message}")


def sample_uuids(meta_path=SAMPLE_META):
    uuids = json.loads(Path(meta_path).read_text())["uuids"]
    if len(uuids) != len(set(uuids)):
        raise RunError("sample_meta.json lists a UUID twice")
    return uuids


def check_run_set(manifest, seeds):
    """The manifest must hold exactly one run for each (model, seed) pair, nothing else."""
    if sorted(manifest.get("models", {})) != sorted(MODELS):
        raise RunError(f"manifest models {sorted(manifest.get('models', {}))} are not {sorted(MODELS)}")
    if list(manifest.get("seeds", [])) != list(seeds):
        raise RunError(f"manifest seeds {manifest.get('seeds')} are not {list(seeds)}")
    pairs = [(r["model"], r["seed"]) for r in manifest["runs"]]
    duplicates = sorted({p for p in pairs if pairs.count(p) > 1})
    if duplicates:
        raise RunError(f"duplicate model/seed runs: {duplicates}")
    expected = {(m, s) for m in MODELS for s in seeds}
    if set(pairs) != expected:
        raise RunError(f"missing runs {sorted(expected - set(pairs))}, unexpected runs {sorted(set(pairs) - expected)}")


def check_uuids(rows, expected, name):
    """rows are dicts with a uuid: no duplicates, no missing and no extra sample items."""
    seen = [r["uuid"] for r in rows]
    if len(seen) != len(set(seen)):
        dup = sorted({u for u in seen if seen.count(u) > 1})
        raise RunError(f"{name}: duplicate UUIDs ({len(dup)}), first {dup[:3]}")
    missing, extra = set(expected) - set(seen), set(seen) - set(expected)
    if missing or extra:
        raise RunError(f"{name}: {len(seen)} rows, {len(missing)} sample UUIDs missing, {len(extra)} not in the sample")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_stats(rows):
    return {"sha256": None, "correct": sum(r["pred"] == r["gold"] for r in rows), "total": len(rows)}


class RunDir:
    """Locate the files of one run in either layout."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())

    def scores(self, tag):
        for path in (self.root / "acebench" / tag / "scores.json", self.root / "runs" / tag / "scores.json"):
            if path.is_file():
                return path
        raise RunError(f"{tag}: no ACEBench scores.json under {self.root}")

    def labels(self, tag):
        for path in (self.root / "when2call" / f"{tag}.judge-terra.jsonl", self.root / "runs" / tag / f"{tag}.judge-terra.jsonl"):
            if path.is_file():
                return path
        return None

    def raw(self, tag):
        path = self.root / "when2call" / f"{tag}.jsonl"
        return path if path.is_file() else None

    def items(self):
        path = self.root / "w2c_items.jsonl"
        return path if path.is_file() else None


def ace_metrics(scores_path, model):
    langs = json.loads(Path(scores_path).read_text())[model]
    if sorted(langs) != ["en", "zh"]:
        raise RunError(f"{scores_path}: languages {sorted(langs)} are not ['en', 'zh']")
    out = {}
    for lang in ("zh", "en"):
        agg = score.aggregate(langs[lang])  # raises unless all 15 categories are present
        out[f"{lang}_overall"] = round(agg["_overall_non_agent"] * 100, 1)
        out[f"{lang}_normal"] = round(agg["_normal"] * 100, 1)
        out[f"{lang}_special"] = round(agg["_special"] * 100, 1)
        for cat in score.SPECIAL:
            out[f"{lang}_{cat}"] = round(langs[lang][cat]["accuracy"] * 100, 1)
    out["overall"] = round((out["zh_overall"] + out["en_overall"]) / 2, 2)
    return out


def load_binding(run, out_dir):
    """labels_manifest.json from the run directory, else from an earlier summary in out_dir, else None."""
    for path in (run.root / LABELS_MANIFEST, Path(out_dir) / LABELS_MANIFEST):
        if path.is_file():
            return json.loads(path.read_text())["runs"], path
    return None, None


def check_binding(binding, tag, path, rows):
    entry = binding.get(tag)
    if entry is None:
        raise RunError(f"{tag}: labels_manifest.json has no entry for this model and seed")
    digest = sha256(path)
    stats = label_stats(rows)
    if digest != entry["sha256"] or stats["correct"] != entry["correct"] or stats["total"] != entry["total"]:
        raise RunError(f"{tag}: the label file does not match labels_manifest.json for this model and seed "
                       f"(sha256 {digest[:12]} vs {entry['sha256'][:12]}, correct {stats['correct']}/{stats['total']} vs "
                       f"{entry['correct']}/{entry['total']}); was a label file copied from another run?")


def run_judge(items, resp, out, cap):
    subprocess.run([sys.executable, str(W2C_CODE / "judge.py"), "--items", str(items), "--resp", str(resp),
                    "--out", str(out), "--cap", str(cap)], check=True)


def plan_w2c(run, order, uuids, judge, out_dir, allow_unbound):
    """Inspect every run before any paid call. Returns {tag: plan} and raises on the first problem."""
    binding, binding_path = load_binding(run, out_dir)
    plans = {}
    for model, seed in order:
        tag = f"{model}_seed{seed}"
        labels, raw = run.labels(tag), run.raw(tag)
        if labels is None and raw is None:
            raise RunError(f"{tag}: neither saved labels nor raw replies found")
        if labels is not None:
            rows = read_jsonl(labels)
            check_uuids(rows, uuids, f"{tag} labels")
            unknown = sorted({str(r.get("pred")) for r in rows} - LABELS - FAILED)
            if unknown:
                raise RunError(f"{tag}: unknown label values {unknown}")
            failed = [r for r in rows if r["pred"] in FAILED]
            if failed:
                if not judge:
                    raise RunError(f"{tag}: {len(failed)} labels failed (judge_fail, error or empty); "
                                   f"pass --judge to label them again, or --skip-w2c")
                if raw is None:
                    raise RunError(f"{tag}: {len(failed)} labels failed and there are no raw replies to judge again")
                check_uuids(read_jsonl(raw), uuids, f"{tag} raw replies")
                plans[tag] = {"action": "judge", "raw": raw, "why": f"{len(failed)} failed labels"}
                continue
            if binding is not None:
                check_binding(binding, tag, labels, rows)
            elif not allow_unbound:
                raise RunError(f"{tag}: no labels_manifest.json binds the saved labels to their model and seed "
                               f"(looked in {run.root} and {out_dir}); pass --allow-unbound-labels to summarize anyway")
            plans[tag] = {"action": "saved", "labels": labels}
        else:
            check_uuids(read_jsonl(raw), uuids, f"{tag} raw replies")
            if not judge:
                raise RunError(f"{tag}: no saved labels (<tag>.judge-terra.jsonl). Pass --judge to label the raw replies "
                               f"(needs OPENAI_API_KEY) or --skip-w2c.")
            plans[tag] = {"action": "judge", "raw": raw, "why": "no saved labels"}
    if judge and any(p["action"] == "judge" for p in plans.values()) and run.items() is None:
        raise RunError("--judge needs w2c_items.jsonl in the run directory")
    return plans, binding_path


def w2c_metrics(tag, labels, out_dir, uuids):
    rows = read_jsonl(labels)
    check_uuids(rows, uuids, f"{tag} labels")
    bad = [r for r in rows if r["pred"] not in LABELS]
    if bad:
        raise RunError(f"{tag}: {len(bad)} labels failed or unknown after judging")
    metrics_dir = Path(out_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_json = metrics_dir / f"{tag}.json"
    subprocess.run([sys.executable, str(W2C_CODE / "metrics.py"), str(out_json), f"{tag}={labels}"], check=True,
                   stdout=subprocess.DEVNULL)
    metrics = json.loads(out_json.read_text())[tag]
    result = {k: round(metrics[k], 2) for k in W2C_KEYS}
    result["correct"] = round(metrics["accuracy"] * len(uuids) / 100)
    cost = Path(str(labels) + ".cost.json")  # written by judge.py; absent for saved labels
    result["judge_usd"] = round(json.loads(cost.read_text())["spent_usd"], 4) if cost.is_file() else None
    return result


def stats(values):
    return {"mean": round(statistics.mean(values), 2), "std": round(statistics.stdev(values), 2) if len(values) > 1 else 0.0,
            "runs": values}


def summarize(run_dir, out_dir, seeds=(0, 1, 2), judge=False, cap=1.5, skip_w2c=False, uuids=None, allow_unbound=False):
    run = RunDir(run_dir)
    manifest = run.manifest
    check_run_set(manifest, seeds)
    uuids = uuids or sample_uuids()
    entries = {(r["model"], r["seed"]): r for r in manifest["runs"]}
    order = [(r["model"], r["seed"]) for r in manifest["runs"]]  # manifest order, as published
    # Everything that does not cost money comes first: no run is judged before all runs are known to be complete.
    ace = {}
    for model, seed in order:
        tag = f"{model}_seed{seed}"
        ace[tag] = ace_metrics(run.scores(tag), model)
        declared = entries[(model, seed)].get("acebench", {}).get("overall")
        if declared is not None and abs(declared - ace[tag]["overall"]) > 0.05:
            raise RunError(f"{tag}: manifest ACEBench overall {declared} differs from recomputed {ace[tag]['overall']}")
    plans, binding_path = ({}, None) if skip_w2c else (plan_w2c(run, order, uuids, judge, out_dir, allow_unbound))

    # All runs are valid. Only now may the paid judge run.
    label_files, judged_any = {}, False
    for model, seed in order:
        tag = f"{model}_seed{seed}"
        if skip_w2c:
            break
        plan = plans[tag]
        if plan["action"] == "saved":
            label_files[tag] = plan["labels"]
        else:
            raw = plan["raw"]
            labels = raw.with_name(f"{tag}.judge-terra.jsonl")
            print(f"{tag}: judging ({plan['why']})", flush=True)
            run_judge(run.items(), raw, labels, cap)
            label_files[tag] = labels
            judged_any = True

    runs = []
    for model, seed in order:
        tag = f"{model}_seed{seed}"
        row = {"model": model, "seed": seed, "run_seconds": entries[(model, seed)]["run_seconds"], "acebench": ace[tag]}
        if not skip_w2c:
            row["when2call"] = w2c_metrics(tag, label_files[tag], out_dir, uuids)
        runs.append(row)
        print(tag, row["acebench"]["overall"], row.get("when2call", {}).get("accuracy"), flush=True)
    summary = {k: manifest[k] for k in ("run_id", "gpu", "seeds", "llama_cpp", "acebench", "when2call", "server_flags",
                                         "python", "models", "job_seconds")}
    summary["runs"] = runs
    summary["aggregate"] = {}
    for model in MODELS:
        mine = [r for r in runs if r["model"] == model]
        agg = {f"acebench.{k}": stats([r["acebench"][k] for r in mine]) for k in mine[0]["acebench"]}
        if not skip_w2c:
            agg.update({f"when2call.{k}": stats([r["when2call"][k] for r in mine]) for k in W2C_KEYS + ["correct"]})
        summary["aggregate"][model] = agg
    costs = [r["when2call"]["judge_usd"] for r in runs if "when2call" in r]
    summary["judge_usd"] = round(sum(costs), 4) if costs and None not in costs else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if judged_any or (not skip_w2c and binding_path is None and allow_unbound):
        # Bind the label files to their model and seed for later recomputation (never overwrites a manifest in the run dir).
        bound = {"runs": {}}
        for model, seed in order:
            tag = f"{model}_seed{seed}"
            bound["runs"][tag] = {"model": model, "seed": seed, "sha256": sha256(label_files[tag]),
                                  **{k: v for k, v in label_stats(read_jsonl(label_files[tag])).items() if k != "sha256"}}
        (out_dir / LABELS_MANIFEST).write_text(json.dumps(bound, indent=1) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    base, mine = summary["aggregate"]["base-4b"], summary["aggregate"]["sft-v4"]
    lines = ["| metric | base-4b runs | base-4b mean ± std | sft-v4 runs | sft-v4 mean ± std |", "|---|---|---:|---|---:|"]
    keys = ["acebench.overall", "acebench.zh_overall", "acebench.en_overall", "acebench.zh_special_error_param",
            "acebench.en_special_error_param"]
    if not skip_w2c:
        keys += ["when2call.accuracy", "when2call.correct", "when2call.recall_request_for_info",
                 "when2call.recall_cannot_answer", "when2call.recall_tool_call"]
    for key in keys:
        b, m = base[key], mine[key]
        lines.append(f"| {key} | {' / '.join(map(str, b['runs']))} | {b['mean']} ± {b['std']} | "
                     f"{' / '.join(map(str, m['runs']))} | {m['mean']} ± {m['std']} |")
    (out_dir / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if summary["judge_usd"] is not None:
        print("judge cost $", summary["judge_usd"])
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--judge", action="store_true", help="label raw replies that have no saved labels (OPENAI_API_KEY, httpx)")
    ap.add_argument("--judge-cap", type=float, default=1.5)
    ap.add_argument("--skip-w2c", action="store_true", help="summarize ACEBench only")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--allow-unbound-labels", action="store_true",
                    help="summarize saved labels that no labels_manifest.json binds to their model and seed")
    a = ap.parse_args()
    if a.judge and not os.environ.get("OPENAI_API_KEY"):
        raise RunError("--judge needs OPENAI_API_KEY (test-only judge); omit --judge to use saved labels")
    summarize(a.run_dir, a.out_dir, [int(s) for s in a.seeds.split(",")], a.judge, a.judge_cap, a.skip_w2c,
              allow_unbound=a.allow_unbound_labels)


if __name__ == "__main__":
    main()
