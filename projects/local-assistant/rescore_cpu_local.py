"""Re-score the local rows of a CPU run with the current la_checker (python rescore_cpu_local.py <tag>)."""
import json
import sys
from pathlib import Path

from la_checker import summarize

tag = sys.argv[1]
rows = [json.loads(x) for x in open(f"/workspace/local-assistant-work/cpu_rows/{tag}/local.jsonl")]
p = Path(__file__).parent / "results" / f"cpu_{tag}_metrics.json"
m = json.loads(p.read_text())
m["local"] = {**summarize(rows), "speed": m["local"]["speed"]}
p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
print(tag, m["local"]["accuracy"], m["local"]["escalation"])
