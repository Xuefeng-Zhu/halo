"""Apply the GRPO_PLAN.md gates (identical to V6_PLAN.md) and compare scores with v4."""

import json
from decimal import Decimal
from pathlib import Path

LANGUAGES = ("en", "zh")
W2C_METRICS = {
    "refuse": "recall_cannot_answer",
    "ask": "recall_request_for_info",
    "accuracy": "accuracy",
}


def check(value, minimum):
    return {"score": float(value), "minimum": float(minimum), "passed": value >= minimum}


def percent(value):
    return Decimal(str(value)) * 100


def overall(ace):
    return sum(percent(ace[lang]["_overall_non_agent"]) for lang in LANGUAGES) / 2


def error_param(ace):
    return sum(percent(ace[lang]["special_error_param"]["accuracy"]) for lang in LANGUAGES) / 2


def delta(current, previous):
    current, previous = Decimal(str(current)), Decimal(str(previous))
    return {"grpo": float(current), "v4": float(previous), "delta": float(current - previous)}


def category_deltas(ace, baseline):
    return {
        f"{lang}/{name}": delta(percent(ace[lang][name]["accuracy"]), percent(entry["accuracy"]))
        for lang in LANGUAGES for name, entry in baseline[lang].items() if not name.startswith("_")
    }


def build_gate_report(ace, baseline, w2c):
    categories = {
        name: check(Decimal(str(values["grpo"])), Decimal(str(values["v4"])) - 3)
        for name, values in category_deltas(ace, baseline).items()
    }
    ace_gate = check(overall(ace), Decimal("72.9"))
    error_gate = check(error_param(ace), 45)
    refuse_gate = check(w2c[W2C_METRICS["refuse"]], 87)
    passes = [ace_gate["passed"], error_gate["passed"], refuse_gate["passed"],
              *(item["passed"] for item in categories.values())]
    return {
        "ace_overall": ace_gate,
        "ace_error_param": error_gate,
        "ace_category_floor": categories,
        "w2c": {
            W2C_METRICS["refuse"]: refuse_gate,
            **{key: {"score": w2c[key]} for key in (W2C_METRICS["ask"], W2C_METRICS["accuracy"])},
        },
        "decision": "candidate" if all(passes) else "keep_v4",
    }


def write_gate_report(ace_root: Path, w2c_root: Path):
    ace = json.loads((ace_root / "grpo/scores.json").read_text())["sft-grpo"]
    baseline = json.loads((ace_root / "v4/scores.json").read_text())["sft-v4"]
    w2c = json.loads((w2c_root / "grpo/metrics.json").read_text())["sft-grpo"]
    w2c_baseline = json.loads((w2c_root / "v4/metrics.json").read_text())["sft-v4"]
    report = build_gate_report(ace, baseline, w2c)
    categories = category_deltas(ace, baseline)
    comparison = {
        "overall": delta(overall(ace), overall(baseline)),
        "error_param": delta(error_param(ace), error_param(baseline)),
        "categories": categories,
        "preference": {key: categories[f"{key}/normal_preference"] for key in LANGUAGES},
        "incomplete": {key: categories[f"{key}/special_incomplete"] for key in LANGUAGES},
        "drops_gt_3": [name for name, gate in report["ace_category_floor"].items() if not gate["passed"]],
        "w2c": {name: delta(w2c[key], w2c_baseline[key]) for name, key in W2C_METRICS.items()},
        "decision": report["decision"],
    }
    for filename, value in (("quality_gates.json", report), ("comparison_vs_v4.json", comparison)):
        path = ace_root / "grpo" / filename
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)
    return report
