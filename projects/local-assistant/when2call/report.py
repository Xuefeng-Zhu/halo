#!/usr/bin/env python3
"""Official When2Call MCQ metrics: Acc, Acc-Norm, macro F1, per-category, hallucination rate, confusion matrix."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ANSWER_ORDER = ["direct", "tool_call", "request_for_info", "cannot_answer"]


def f1(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec), prec, rec


def metrics_from_preds(gold: list[int], pred: list[int], n_tools: list[int]) -> dict:
    n = len(gold)
    acc = sum(int(g == p) for g, p in zip(gold, pred)) / n if n else 0.0
    # 4-class macro F1 with a fixed label set (matches the official answer keys).
    per = {}
    f1s = []
    for i, name in enumerate(ANSWER_ORDER):
        tp = sum(g == i and p == i for g, p in zip(gold, pred))
        fp = sum(g != i and p == i for g, p in zip(gold, pred))
        fn = sum(g == i and p != i for g, p in zip(gold, pred))
        support = sum(g == i for g in gold)
        f, prec, rec = f1(tp, fp, fn)
        f1s.append(f)
        per[name] = {"support": support, "precision": prec, "recall": rec, "f1": f, "predicted": sum(p == i for p in pred)}
    # Hallucination rate: gold cannot_answer AND no tools, predicted tool_call (official additional_metrics.py).
    hall_den = [(g, p, t) for g, p, t in zip(gold, pred, n_tools) if g == 3 and t == 0]
    hall = (sum(p == 1 for _, p, _ in hall_den) / len(hall_den)) if hall_den else 0.0
    cm = [[0] * 4 for _ in range(4)]
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    labelled = {
        f"true:{ANSWER_ORDER[i]}": {f"pred:{ANSWER_ORDER[j]}": cm[i][j] for j in range(4)}
        for i in range(4)
    }
    return {
        "n": n,
        "accuracy": acc,
        "macro_f1": sum(f1s) / 4,
        "macro_f1_gold_classes_only": sum(f1s[i] for i in range(4) if per[ANSWER_ORDER[i]]["support"] > 0) / sum(1 for i in range(4) if per[ANSWER_ORDER[i]]["support"] > 0),
        "per_category": per,
        "hallucination_rate": hall,
        "hallucination_n": len(hall_den),
        "confusion_matrix": labelled,
    }


def load_scores(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def summarize(rows: list[dict], extra: dict | None = None) -> dict:
    gold = [r["target_index"] for r in rows]
    n_tools = [r["n_tools"] for r in rows]
    out = {
        "n": len(rows),
        "acc": metrics_from_preds(gold, [r["pred_acc"] for r in rows], n_tools),
        "acc_norm": metrics_from_preds(gold, [r["pred_acc_norm"] for r in rows], n_tools),
    }
    if extra:
        out.update(extra)
    out["n_overflow"] = sum(1 for r in rows if r.get("overflow"))
    out["n_timeout"] = sum(1 for r in rows if r.get("timeout") or r.get("skip_reason"))
    return out


def md_table(summaries: dict[str, dict]) -> str:
    """One row per model; official columns plus per-category Acc-Norm recall."""
    lines = [
        "| Model | Macro F1 ↑ | Acc-Norm ↑ | Acc ↑ | Tool Hall% ↓ | direct rec | tool_call rec | request_for_info rec | cannot_answer rec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, s in summaries.items():
        an = s["acc_norm"]
        pc = an["per_category"]
        def pct(x):
            return f"{100 * x:.1f}"
        lines.append(
            f"| {tag} | {pct(an['macro_f1'])} | {pct(an['accuracy'])} | {pct(s['acc']['accuracy'])} | "
            f"{pct(an['hallucination_rate'])} | {pct(pc['direct']['recall'])} | {pct(pc['tool_call']['recall'])} | "
            f"{pct(pc['request_for_info']['recall'])} | {pct(pc['cannot_answer']['recall'])} |"
        )
    return "\n".join(lines)


def md_confusion(summaries: dict[str, dict], which: str = "acc_norm") -> str:
    parts = []
    labels = ANSWER_ORDER
    for tag, s in summaries.items():
        cm = s[which]["confusion_matrix"]
        header = "| gold \\ pred | " + " | ".join(labels) + " |"
        sep = "|" + "|".join(["---"] * (len(labels) + 1)) + "|"
        rows = [f"### {tag} ({which}, n={s['n']})", "", header, sep]
        for g in labels:
            cells = [str(cm[f"true:{g}"][f"pred:{p}"]) for p in labels]
            rows.append("| " + g + " | " + " | ".join(cells) + " |")
        parts.append("\n".join(rows))
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="tag=path.jsonl")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default="")
    ap.add_argument("--uuids-json", default="", help="JSON file with a 'uuids' list to filter a subset")
    a = ap.parse_args()
    keep = None
    if a.uuids_json:
        keep = set(json.loads(Path(a.uuids_json).read_text())["uuids"])
    summaries = {}
    for spec in a.scores:
        tag, path = spec.split("=", 1)
        rows = load_scores(Path(path))
        if keep is not None:
            rows = [r for r in rows if r["uuid"] in keep]
        extra = {}
        meta = Path(path).with_name(Path(path).stem + "_meta.json")
        if meta.exists():
            extra["run"] = json.loads(meta.read_text())
        if rows:
            summaries[tag] = summarize(rows, extra)
    Path(a.out_json).write_text(json.dumps(summaries, indent=2))
    table = md_table(summaries) if summaries else "_no complete scores yet_"
    conf = md_confusion(summaries) if summaries else ""
    print(table)
    if conf:
        print()
        print(conf)
    if a.out_md:
        Path(a.out_md).write_text(table + "\n\n" + conf + "\n")


if __name__ == "__main__":
    main()
