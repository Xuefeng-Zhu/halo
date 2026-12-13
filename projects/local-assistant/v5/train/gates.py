"""Compare completed v5 scores with the thresholds in V5_PLAN.md."""

import json
from decimal import Decimal
from pathlib import Path

LANGUAGES = ("en", "zh")
MULTITURN = ("normal_multi_turn_user_adjust", "normal_multi_turn_user_switch")
W2C_GATES = {
    "recall_cannot_answer": 87.0,
    "recall_request_for_info": 75.0,
    "accuracy": 81.0,
}


def check(value, minimum):
    return {"score": float(value), "minimum": float(minimum), "passed": value >= minimum}


def percent(value):
    return Decimal(str(value)) * 100


def build_gate_report(ace, baseline, w2c):
    overall = sum(percent(ace[lang]["_overall_non_agent"]) for lang in LANGUAGES) / 2
    error_param = sum(percent(ace[lang]["special_error_param"]["accuracy"]) for lang in LANGUAGES) / 2
    categories = {}
    multi_turn = {}
    for lang in LANGUAGES:
        for category, entry in baseline[lang].items():
            if category.startswith("_"):
                continue
            name = f"{lang}/{category}"
            previous = percent(entry["accuracy"])
            current = percent(ace[lang][category]["accuracy"])
            categories[name] = check(current, previous - 3)
            if category in MULTITURN:
                multi_turn[name] = check(current, previous)
    metrics = {
        "ace_overall": check(overall, Decimal("72.9")),
        "ace_error_param": check(error_param, Decimal("45")),
        "ace_category_floor": categories,
        "ace_multiturn": multi_turn,
        "w2c": {metric: check(w2c[metric], minimum) for metric, minimum in W2C_GATES.items()},
    }
    passes = [
        metrics["ace_overall"]["passed"], metrics["ace_error_param"]["passed"],
        *(item["passed"] for item in categories.values()),
        *(item["passed"] for item in multi_turn.values()),
        *(item["passed"] for item in metrics["w2c"].values()),
    ]
    return {
        **metrics,
        "multi_turn_sampling_noise_pp": 5,
        "ood_confirm_ask_escalate": "pending",
        "decision": "pending_ood" if all(passes) else "keep_v4",
    }


def write_gate_report(ace_root: Path, w2c_root: Path):
    ace = json.loads((ace_root / "v5/scores.json").read_text())["sft-v5"]
    baseline = json.loads((ace_root / "v4/scores.json").read_text())["sft-v4"]
    w2c = json.loads((w2c_root / "v5/metrics.json").read_text())["sft-v5"]
    report = build_gate_report(ace, baseline, w2c)
    path = ace_root / "v5/quality_gates.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)
