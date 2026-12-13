"""The 600-item When2Call generation sample: one place for the schema normalization.

prep.py (the original sample builder) and h100_eval/build_w2c_items.py (the H100 rerun) both call build_items(), so
the two cannot drift apart. build_items() needs the public When2Call test MCQ file (data/test/when2call_test_mcq.jsonl
of https://github.com/NVIDIA/When2Call, commit ecc8d42388e91ab37e7e737d48e16e8ecea3d1dc) and the sampled UUIDs in
results/when2call/sample_meta.json.
"""
import json
import os
from pathlib import Path

WHEN2CALL_COMMIT = "ecc8d42388e91ab37e7e737d48e16e8ecea3d1dc"
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "integer": "integer", "any": "string"}


def fix(obj):
    """Rewrite Python-style JSON-schema type names ("dict", "float", ...) to JSON-schema ones, recursively."""
    if isinstance(obj, list):
        return [fix(x) for x in obj]
    if isinstance(obj, dict):
        return {k: (TYPE_MAP.get(v, v) if k == "type" and isinstance(v, str) else fix(v)) for k, v in obj.items()}
    return obj


def normalize_item(row):
    """One When2Call MCQ row -> one generation item (native OpenAI-style tools plus the original tool list)."""
    original = [json.loads(t) for t in row["tools"]]
    tools = [{"type": "function", "function": {**fix(t), "name": t["name"].replace(".", "_")}} for t in original]
    return {"uuid": row["uuid"], "question": row["question"], "correct_answer": row["correct_answer"],
            "n_tools": len(original), "tools": tools, "orig_tools": original, "source": row["source"]}


def sample_meta_path():
    """Where the sampled UUIDs are: $W2C_META if set (the Modal container puts the helper at /code/w2c, where the
    repository layout does not exist), else results/when2call/sample_meta.json of this repository. Resolved on use, not
    at import, so importing the module never depends on how deep the file sits."""
    if os.environ.get("W2C_META"):
        return Path(os.environ["W2C_META"])
    parents = Path(__file__).resolve().parents
    if len(parents) > 4:
        return parents[4] / "results/when2call/sample_meta.json"
    raise SystemExit("w2c_sample: set W2C_META to the path of sample_meta.json (this file is not inside the repository layout)")


def build_items(mcq_path, uuids=None):
    """Items for `uuids` (default: the sampled UUIDs in sample_meta.json) as JSONL text, one line per item, in sample order."""
    if uuids is None:
        uuids = json.loads(sample_meta_path().read_text())["uuids"]
    rows = {}
    with open(mcq_path) as stream:
        for line in stream:
            row = json.loads(line)
            rows[row["uuid"]] = row
    return "".join(json.dumps(normalize_item(rows[u]), ensure_ascii=False) + "\n" for u in uuids)
