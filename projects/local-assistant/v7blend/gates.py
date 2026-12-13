"""Apply the v4 gate to one v7-blend alpha and compare it with v4 and v6.

Gate vs v4: ACE overall >= 72.9, error_param >= 45, When2Call refuse >= 87, and
no other ACE category (en/zh) more than 3 points below v4. When2Call ask is
reported against v4 but is not a gate.
"""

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


def compare(values):
    """values: {"blend": x, "v4": y, "v6": z} -> scores plus deltas vs v4 and v6."""
    numbers = {key: Decimal(str(value)) for key, value in values.items()}
    return {
        **{key: float(value) for key, value in numbers.items()},
        "delta_vs_v4": float(numbers["blend"] - numbers["v4"]),
        "delta_vs_v6": float(numbers["blend"] - numbers["v6"]),
    }


def category_table(aces):
    return {
        f"{lang}/{name}": compare({key: percent(ace[lang][name]["accuracy"]) for key, ace in aces.items()})
        for lang in LANGUAGES for name in aces["v4"][lang] if not name.startswith("_")
    }


def write_gate_report(ace_root: Path, w2c_root: Path, variant: str):
    label = f"sft-v7blend-{variant}"
    aces = {
        "blend": json.loads((ace_root / "v7blend" / variant / "scores.json").read_text())[label],
        "v4": json.loads((ace_root / "v4/scores.json").read_text())["sft-v4"],
        "v6": json.loads((ace_root / "v6/scores.json").read_text())["sft-v6"],
    }
    w2cs = {
        "blend": json.loads((w2c_root / "v7blend" / variant / "metrics.json").read_text())[label],
        "v4": json.loads((w2c_root / "v4/metrics.json").read_text())["sft-v4"],
        "v6": json.loads((w2c_root / "v6/metrics.json").read_text())["sft-v6"],
    }
    categories = category_table(aces)
    floors = {
        name: check(Decimal(str(values["blend"])), Decimal(str(values["v4"])) - 3)
        for name, values in categories.items()
    }
    ace_gate = check(overall(aces["blend"]), Decimal("72.9"))
    error_gate = check(error_param(aces["blend"]), 45)
    refuse_gate = check(w2cs["blend"][W2C_METRICS["refuse"]], 87)
    passes = [ace_gate["passed"], error_gate["passed"], refuse_gate["passed"],
              *(item["passed"] for item in floors.values())]
    decision = "candidate" if all(passes) else "keep_v4"
    report = {
        "variant": variant,
        "label": label,
        "ace_overall": ace_gate,
        "ace_error_param": error_gate,
        "ace_category_floor": floors,
        "w2c": {
            W2C_METRICS["refuse"]: refuse_gate,
            **{key: {"score": w2cs["blend"][key]} for key in (W2C_METRICS["ask"], W2C_METRICS["accuracy"])},
        },
        "decision": decision,
    }
    comparison = {
        "variant": variant,
        "overall": compare({key: overall(ace) for key, ace in aces.items()}),
        "error_param": compare({key: error_param(ace) for key, ace in aces.items()}),
        "categories": categories,
        "preference": {key: categories[f"{key}/normal_preference"] for key in LANGUAGES},
        "incomplete": {key: categories[f"{key}/special_incomplete"] for key in LANGUAGES},
        "drops_gt_3_vs_v4": [name for name, gate in floors.items() if not gate["passed"]],
        "w2c": {name: compare({key: w2c[metric] for key, w2c in w2cs.items()})
                for name, metric in W2C_METRICS.items()},
        "decision": decision,
    }
    destination = ace_root / "v7blend" / variant
    for filename, value in (("quality_gates.json", report), ("comparison_vs_v4.json", comparison)):
        path = destination / filename
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)
    return report
