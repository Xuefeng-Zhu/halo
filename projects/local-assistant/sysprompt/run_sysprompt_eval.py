#!/usr/bin/env python3
"""System-prompt-only variant of the v4 GGUF: ACEBench + When2Call(600) on SageMaker (ml.g5.xlarge, same job scripts and llama.cpp
build as the v4 baseline), W2C judged by gpt-6.1-terra (test-only judge), then gate_stats.py vs v4.  No training.

  python run_sysprompt_eval.py --variant A [--tag v4-sysA]       # resumable: progress in /workspace/local-assistant-work/sysprompt/<tag>.json
The variant text is safety_wc/variants/<variant>.txt: appended to ACEBench's system prompt (ace_gen.py --sys-suffix-file) and
used as the only system message for When2Call (w2c_gen.py --sys-file; the baseline W2C run had no system message).
Never prints credentials."""
import argparse, json, re, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
import boto3

HERE = Path(__file__).resolve().parent
LA = HERE.parent
sys.path.insert(0, str(LA / "grpo/train"))
from submit_train import BUCKET, DLC, REGION, channel, job_request, stamp  # noqa: E402

WORK = Path("/workspace/local-assistant-work/sysprompt"); WORK.mkdir(parents=True, exist_ok=True)
RES = LA / "results"
EVAL_FILES = Path("/workspace/ace-sm")
V4_KEY = "w2c/gguf/qwen35-4b-v4-Q4_K_M.gguf"
CACHE = "ace/cache/llama_build_b12907_cu124_sm86.tar.gz"
ITEMS = RES / "when2call/generation/items_sample600.jsonl"
PREFIX = "local-assistant/sysprompt"
IMAGE = DLC + "2.5.1-gpu-py311-cu124-ubuntu22.04-sagemaker"
PY_JUDGE = "/workspace/local-assistant-work/grpo/.venv/bin/python"


def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def submit(sm, s3, tag, variant, kind):
    ace = kind == "ace"
    fn = "job.sh" if ace else "job_w2c.sh"
    name = f"gpu-workloads-sysp-{kind}-{tag.lower().replace('_', '-')}-{stamp()[4:15]}".replace("--", "-")
    name = re.sub(r"[^a-zA-Z0-9-]", "", name)[:63]
    prefix = f"{PREFIX}/code/{name}"
    script = (RES / ("acebench" if ace else "when2call/generation") / "code" / fn).read_text()
    script = rep(script, '"sft-v3 qwen35-4b-v3" "base-4b qwen35-4b-base" "sft-v2 qwen35-4b-v2"', f'"{tag} qwen35-4b-v4"')
    script = rep(script, "kill $SPID; continue;", "kill $SPID; exit 21;")
    script = rep(script, '  echo "== MODEL_DONE', '  [ "$rc" -eq 0 ] || exit 22\n  echo "== MODEL_DONE')
    script = rep(script, "--max-tokens 1024" if ace else "--max-tokens 512",
                 ("--max-tokens 1024 --sys-suffix-file $D/code/sysprompt.txt" if ace else "--max-tokens 512 --sys-file $D/code/sysprompt.txt"))
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/{fn}", Body=script.encode())
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/sysprompt.txt", Body=(LA / "safety_wc/variants" / f"{variant}.txt").read_bytes())
    files = ({"ace_gen.py": HERE / "code/ace_gen.py", "acebench.tar.gz": EVAL_FILES / "code/acebench.tar.gz"} if ace
             else {"w2c_gen.py": HERE / "code/w2c_gen.py", "w2c_items.jsonl": ITEMS})
    for k, p in files.items():
        s3.upload_file(str(p), BUCKET, f"{prefix}/{k}")
    sm.create_training_job(**job_request(name, IMAGE, fn, [channel("code", prefix + "/"), channel("gguf", V4_KEY), channel("cache", CACHE)],
                                         f"{PREFIX}/eval/{kind}/", "ml.g5.xlarge", 5400 if ace else 3600, 60))
    return name


def wait(sm, name):
    while True:
        d = sm.describe_training_job(TrainingJobName=name)
        if d["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
            return d
        time.sleep(30)


def download(s3, d, dest):
    bucket, key = d["ModelArtifacts"]["S3ModelArtifacts"].removeprefix("s3://").split("/", 1)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        arc = Path(tmp) / "m.tar.gz"; s3.download_file(bucket, key, str(arc))
        with tarfile.open(arc) as t:
            t.extractall(dest, members=[m for m in t if Path(m.name).parts[:1] in {("raw",), ("logs",)}], filter="data")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True); ap.add_argument("--tag", default="")
    a = ap.parse_args(); tag = a.tag or f"v4-sys{a.variant}"
    sf = WORK / f"{tag}.json"; st = json.loads(sf.read_text()) if sf.exists() else {"jobs": {}}
    save = lambda: sf.write_text(json.dumps(st, indent=1))
    sm = boto3.client("sagemaker", region_name=REGION); s3 = boto3.client("s3", region_name=REGION)
    out = RES / "sysprompt" / tag
    for kind in ("ace", "w2c"):  # sequential: one g5.xlarge quota
        j = st["jobs"].setdefault(kind, {})
        if not j.get("downloaded"):
            if "name" not in j:
                j["name"] = submit(sm, s3, tag, a.variant, kind); save(); print("submitted", kind, j["name"], flush=True)
            d = wait(sm, j["name"])
            if d["TrainingJobStatus"] != "Completed":
                j["status"] = d["TrainingJobStatus"]; j["reason"] = d.get("FailureReason", "")[:300]; save(); sys.exit(f"{kind} job {d['TrainingJobStatus']}")
            j["billable_seconds"] = d.get("BillableTimeInSeconds"); j["status"] = "Completed"
            download(s3, d, out / kind); j["downloaded"] = True; save(); print(kind, "done", j["billable_seconds"], "s", flush=True)
    # ACE scoring (same score.py as the other versions, restricted to this tag)
    if not (out / "ace/scores.json").exists():
        score = (RES / "acebench/code/score.py").read_text()
        score = re.sub(r"^MODELS = .*", f"MODELS = [{tag!r}]", score, flags=re.M)
        score = rep(score, '"/workspace/ace-sm/evalwork"', repr(str(WORK / "ace-evalwork")))
        subprocess.run([str(EVAL_FILES / "venv/bin/python"), "-c", score, str(out / "ace/raw"), str(out / "ace")], check=True, timeout=900)
    # W2C judging + metrics
    judged = out / f"w2c/{tag}.judge-terra.jsonl"
    if not judged.exists():
        import os
        subprocess.run([PY_JUDGE, "-u", str(HERE / "code/judge_w2c.py"), "--cap", "2.0"], check=True, timeout=3600,
                       env={**os.environ, "SYS_TAG": tag})
    subprocess.run([PY_JUDGE, str(RES / "when2call/generation/code/metrics.py"), str(out / "w2c/metrics.json"), f"{tag}={judged}"], check=True, timeout=300)
    print("EVAL_DONE", tag, flush=True)


main()
