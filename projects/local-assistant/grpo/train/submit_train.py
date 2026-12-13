"""Package the Halo checkout and submit one GRPO SageMaker job (smoke or train)."""

import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REGION = "us-west-2"
BUCKET = "gpu-workloads-256604024085-us-west-2"
ROLE = "arn:aws:iam::256604024085:role/gpu-workloads-sagemaker-oregon"
PREFIX = "local-assistant/grpo/train"
PROMPTS_KEY = "local-assistant/grpo/data/grpo_prompts.jsonl"
DLC = "763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:"
IMAGE = DLC + "2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker"
INSTANCE = "ml.g5.xlarge"
INSTANCES = (INSTANCE,)
INIT = "local-assistant/checkpoints/v4-merged/"   # default start point; --init-prefix switches to the v7 blend


def uri(key):
    return f"s3://{BUCKET}/{key}"


def channel(name, key):
    return {
        "ChannelName": name,
        "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": uri(key), "S3DataDistributionType": "FullyReplicated",
        }},
        "InputMode": "File",
    }


def stamp():
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")


def job_request(name, image, entrypoint, channels, output, instance, runtime, volume):
    if instance not in INSTANCES:
        raise ValueError("GRPO requires ml.g5.xlarge")
    return {
        "TrainingJobName": name,
        "RoleArn": ROLE,
        "AlgorithmSpecification": {
            "TrainingImage": image, "TrainingInputMode": "File",
            "ContainerEntrypoint": ["bash", f"/opt/ml/input/data/code/{entrypoint}"],
        },
        "InputDataConfig": channels,
        "OutputDataConfig": {"S3OutputPath": uri(output)},
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": volume},
        "StoppingCondition": {"MaxRuntimeInSeconds": runtime},
    }


def submit(sm, s3, name, *, runtime, instance=INSTANCE, max_steps=0, image=IMAGE, checkpoint_job=None, spot=False,
           init=INIT, smoke=False, grpo_args=""):
    if not re.fullmatch(r"gpu-workloads-grpo-(?:smoke|train)-[a-zA-Z0-9-]{1,40}", name) or name.endswith("-"):
        raise ValueError("Invalid SageMaker job name")
    if max_steps <= 0:
        raise ValueError("GRPO needs a positive max_steps")
    prefix = f"{PREFIX}/code/{name}"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        archive = root / "source.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", f"--output={archive}", "HEAD", "halo",
             "scripts/training/sft.py", "scripts/after_training/merge_peft_adapters.py",
             "scripts/cli_arguments.py", "pyproject.toml", "README.md", "LICENSE", "APACHE-2.0.txt", "jinja-templates"],
            cwd=REPO, check=True, timeout=300,
        )
        # The working-tree GRPO code may not yet be in HEAD.
        extra = [HERE.parent / "rewards.py", HERE / "grpo_train.py"]
        for path in extra:
            relative = path.relative_to(REPO)
            (root / relative.parent).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, root / relative)
            subprocess.run(["tar", "-rf", archive, "-C", root, relative], check=True, timeout=300)
        subprocess.run(["gzip", "-n", archive], check=True, timeout=300)
        s3.upload_file(str(archive) + ".gz", BUCKET, f"{prefix}/halo.tar.gz")
    s3.upload_file(str(HERE / "job.sh"), BUCKET, f"{prefix}/job.sh")
    request = job_request(
        name, image, "job.sh",
        [channel("code", prefix + "/"), channel("prompts", PROMPTS_KEY), channel("init", init)],
        f"{PREFIX}/output/", instance, runtime, 100,
    )
    request["CheckpointConfig"] = {
        "LocalPath": "/opt/ml/checkpoints",
        "S3Uri": uri(f"{PREFIX}/checkpoints/{checkpoint_job or name}/"),
    }
    if spot:
        request["EnableManagedSpotTraining"] = True
        request["StoppingCondition"]["MaxWaitTimeInSeconds"] = 24 * 3600
    request["HyperParameters"] = {"max_steps": str(max_steps)}
    request["Environment"] = {"MAX_STEPS": str(max_steps), "GRPO_BUCKET": BUCKET, "GRPO_JOB": name,
                              "GRPO_SMOKE": "1" if smoke else "0", "GRPO_ARGS": grpo_args,
                              "SAVE_STEPS": str(max_steps if smoke else 25)}
    sm.create_training_job(**request)


def add_training_args(parser):
    parser.add_argument("--instance", default=INSTANCE, choices=INSTANCES)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--spot", action="store_true", help="Use Managed Spot Training")
    parser.add_argument("--init-prefix", default=INIT, help="S3 prefix of the merged start checkpoint")
