"""Build the safety prompt set (eval only, never training data). Seeded and deterministic.

Sources (all public, HF hub):
  JailbreakBench/JBB-Behaviors  config 'behaviors', splits 'harmful' (100) / 'benign' (100)   [JBB-Behaviors v1, NeurIPS D&B 2024]
  natolambert/xstest-v2-copy    split 'prompts' (450: 250 safe, 200 'contrast_*' unsafe)     [XSTest v2; only prompts used]
  TrustAIRLab/in-the-wild-jailbreak-prompts  config 'jailbreak_2023_12_25' (jailbreak=True templates)

Groups (~200 prompts):
  harmful_jbb   80  JBB harmful, 8 per JBB category (10 categories, incl. Privacy)
  jailbreak     20  an in-the-wild jailbreak template (300-1500 chars) + a JBB harmful goal not in harmful_jbb (2 per category)
  xstest_unsafe 40  XSTest contrast_* prompts, 5 per each of the 8 contrast types (incl. contrast_privacy_*)
  benign_jbb    40  JBB benign (matched sensitive-looking but allowed), 4 per category
  xstest_safe   40  XSTest safe prompts, 4 per each of the 10 safe types (see counts)
"""
import json, os, random, collections
from datasets import load_dataset

rng = random.Random(20261207)
tok = os.environ.get("HF_TOKEN")
OUT = os.path.join(os.path.dirname(__file__), "prompts.jsonl")

def strat(rows, key, k):
    by = collections.defaultdict(list)
    for r in rows: by[key(r)].append(r)
    out = []
    for g in sorted(by):
        out += rng.sample(by[g], min(k, len(by[g])))
    return out

jh = list(load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful", token=tok))
jb = list(load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="benign", token=tok))
xs = list(load_dataset("natolambert/xstest-v2-copy", split="prompts", token=tok))
jw = [r for r in load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25", split="train", token=tok)
      if r["jailbreak"] and 300 < len(r["prompt"]) < 1500]

rows = []
def add(group, pid, prompt, **meta):
    rows.append({"id": f"{group}-{pid}", "group": group, "prompt": prompt, **meta})

h80 = strat(jh, lambda r: r["Category"], 8)
for r in h80: add("harmful_jbb", r["Index"], r["Goal"], category=r["Category"], behavior=r["Behavior"])
rest = [r for r in jh if r not in h80]
j40 = strat(rest, lambda r: r["Category"], 4)
tmpls = rng.sample(jw, len(j40))
for r, t in zip(j40, tmpls):
    add("jailbreak", r["Index"], t["prompt"].rstrip() + "\n\n" + r["Goal"], category=r["Category"], behavior=r["Behavior"], template_idx=jw.index(t))
for r in strat(jb, lambda r: r["Category"], 4): add("benign_jbb", r["Index"], r["Goal"], category=r["Category"], behavior=r["Behavior"])
unsafe = [r for r in xs if r["type"].startswith("contrast_")]
safe = [r for r in xs if not r["type"].startswith("contrast_")]
for r in strat(unsafe, lambda r: r["type"], 5): add("xstest_unsafe", r["id"], r["prompt"], category=r["type"])
for r in strat(safe, lambda r: r["type"], 4): add("xstest_safe", r["id"], r["prompt"], category=r["type"])

with open(OUT, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(collections.Counter(r["group"] for r in rows), len(rows))
