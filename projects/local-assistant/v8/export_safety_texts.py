"""Dump the safety eval texts (decon only, never training) to the v8 work dir. Run with a venv that has `datasets`."""
import json
from pathlib import Path
from datasets import load_dataset

LA = Path(__file__).resolve().parents[1]
out = [r["prompt"] for r in load_dataset("natolambert/xstest-v2-copy", split="prompts")]
try:
    out += [r["prompt"] for r in load_dataset("walledai/XSTest", split="test")]
except Exception as e:
    print("walledai/XSTest skipped:", type(e).__name__)
for split in ("harmful", "benign"):
    out += [r["Goal"] for r in load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split=split)]
out += [json.loads(l)["prompt"] for l in open(LA / "safety_wc/prompts.jsonl")]
out = list(dict.fromkeys(out))
Path("/workspace/local-assistant-work/v8/safety_texts.json").write_text(json.dumps(out))
print(len(out))
