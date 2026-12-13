#!/usr/bin/env python3
"""Upload code bundle and submit one ml.g5.xlarge SageMaker job for the 3 GGUFs (full When2Call gen). Idempotent."""
import boto3, time, sys, os, json, shutil
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

B = "gpu-workloads-256604024085-us-west-2"
PREFIX = "ace/code_w2cfull"
OUT_PREFIX = "ace/output_w2cgen_full"
ROOT = "/workspace/ace-sm/w2cfull"
STATE = ROOT + "/STATE.json"
REGION = "us-west-2"
os.environ.setdefault("AWS_DEFAULT_REGION", REGION)

sm = boto3.client("sagemaker", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)


def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            return {}
    return {}


def save_state(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)


def job_status(name):
    try:
        d = sm.describe_training_job(TrainingJobName=name)
        return d["TrainingJobStatus"]
    except Exception as e:
        return f"MISSING:{e}"


st = load_state()
existing = st.get("sagemaker_job")
if existing:
    status = job_status(existing)
    print(f"existing job {existing} status={status}", file=sys.stderr)
    if status in {"InProgress", "Starting", "Downloading", "Uploading", "Stopping", "Completed"}:
        print(existing)
        sys.exit(0)
    if status == "Failed" or status.startswith("MISSING") or status in {"Stopped"}:
        print(f"previous job {existing} is {status}; submitting a new one", file=sys.stderr)

# upload bundle
files = {
    f"{PREFIX}/job_w2c.sh": f"{ROOT}/job_w2c.sh",
    f"{PREFIX}/w2c_gen.py": f"{ROOT}/w2c_gen.py",
    f"{PREFIX}/w2c_items.jsonl": f"{ROOT}/items_full.jsonl",
}
for tag in ("base-4b", "sft-v2", "sft-v3"):
    p = f"{ROOT}/seed/{tag}.jsonl"
    if os.path.exists(p):
        files[f"{PREFIX}/seed/{tag}.jsonl"] = p
for key, path in files.items():
    print("upload", key, os.path.getsize(path), file=sys.stderr, flush=True)
    s3.upload_file(path, B, key)

name = "gpu-workloads-w2cfull-" + time.strftime("%m%d-%H%M%S")
img = "763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:2.5.1-gpu-py311-cu124-ubuntu22.04-sagemaker"

def ch(n, p):
    return {
        "ChannelName": n,
        "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{B}/{p}/", "S3DataDistributionType": "FullyReplicated"}},
        "InputMode": "File",
    }

chans = [ch("code", PREFIX), ch("gguf", "w2c/gguf"), ch("cache", "ace/cache")]
sm.create_training_job(
    TrainingJobName=name,
    RoleArn="arn:aws:iam::256604024085:role/gpu-workloads-sagemaker-oregon",
    AlgorithmSpecification={"TrainingImage": img, "TrainingInputMode": "File", "ContainerEntrypoint": ["bash", "/opt/ml/input/data/code/job_w2c.sh"]},
    InputDataConfig=chans,
    OutputDataConfig={"S3OutputPath": f"s3://{B}/{OUT_PREFIX}/"},
    ResourceConfig={"InstanceType": "ml.g5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 60},
    StoppingCondition={"MaxRuntimeInSeconds": 6 * 3600},
)
pt = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PT")
open("/workspace/ace-sm/JOBS.txt", "a").write(name + "  " + time.strftime("%Y-%m-%d %H:%M:%S %Z") + "  w2cfull cache=True\n")
st["sagemaker_job"] = name
st["sagemaker_status"] = "submitted"
st["sagemaker_submitted_at"] = pt
save_state(st)

# update PENDING_JOBS.md (in-place, committed later)
pend = "/workspace/halo-private/projects/local-assistant/results/PENDING_JOBS.md"
note = (
    f"# Pending SageMaker jobs (state file)\n\n"
    f"Updated {pt}. Region us-west-2, bucket `gpu-workloads-256604024085-us-west-2`, "
    f"creds from env (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, never print). "
    f"Use `source /workspace/aws-venv/bin/activate`.\n\n"
    f"- `{name}` When2Call generation mode FULL 3,652 items, base-4b / sft-v2 / sft-v3 (Q4 GGUF), "
    f"ml.g5.xlarge, MaxRuntime 6h. Seeds the existing 600-sample responses and generates the rest. "
    f"Submitted {pt}.\n"
)
# keep prior content as a tail if present, but rewrite the header + this job
if os.path.exists(pend):
    old = open(pend).read()
    open(pend, "w").write(note + "\n<!-- previous -->\n" + old)
else:
    open(pend, "w").write(note)
print(name)
