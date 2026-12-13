"""Package the Halo checkout and submit one v4 SageMaker training job."""

import argparse
import re
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import boto3

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
REGION = "us-west-2"
BUCKET = "gpu-workloads-256604024085-us-west-2"
ROLE = "arn:aws:iam::256604024085:role/gpu-workloads-sagemaker-oregon"
PREFIX = "local-assistant/v4/train"
DLC = "763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:"
IMAGE = DLC + "2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker"
FALLBACK_IMAGE = DLC + "2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker-v1.9"
INSTANCE = "ml.g5.xlarge"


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


def job_request(name, image, entrypoint, channels, output, instance, hours, volume):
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
        "StoppingCondition": {"MaxRuntimeInSeconds": hours * 3600},
    }


def submit(sm, s3, name, *, instance=INSTANCE, max_steps=0, image=IMAGE, checkpoint_job=None, spot=False):
    if not re.fullmatch(r"gpu-workloads-[a-zA-Z0-9-]{1,49}", name) or name.endswith("-"):
        raise ValueError("Invalid SageMaker job name")
    if max_steps < 0:
        raise ValueError("max_steps must be nonnegative")
    prefix = f"{PREFIX}/code/{name}"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        archive = root / "source.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", f"--output={archive}", "HEAD", "halo",
             "scripts/training/sft.py", "scripts/after_training/merge_peft_adapters.py",
             "scripts/cli_arguments.py", "pyproject.toml", "README.md", "LICENSE", "APACHE-2.0.txt", "jinja-templates"],
            cwd=REPO, check=True,
        )
        # Include the v4 recipe from the working tree so a local launch works before a commit.
        recipe = HERE / "configs/sft-qwen35-4b-tools-lora-v4.yaml"
        relative = recipe.relative_to(REPO)
        (root / relative.parent).mkdir(parents=True)
        shutil.copyfile(recipe, root / relative)
        subprocess.run(["tar", "-rf", archive, "-C", root, relative], check=True)
        subprocess.run(["gzip", "-n", archive], check=True)
        s3.upload_file(str(archive) + ".gz", BUCKET, f"{prefix}/halo.tar.gz")
    s3.upload_file(str(HERE / "job.sh"), BUCKET, f"{prefix}/job.sh")
    request = job_request(
        name, image, "job.sh",
        [channel("code", prefix + "/"), channel("train", "local-assistant/v4/sft_mix_v4.jsonl"),
         channel("init", "local-assistant/checkpoints/v2-merged/")],
        f"{PREFIX}/output/", instance, 12, 100,
    )
    request["CheckpointConfig"] = {
        "LocalPath": "/opt/ml/checkpoints",
        "S3Uri": uri(f"{PREFIX}/checkpoints/{checkpoint_job or name}/"),
    }
    if spot:
        request["EnableManagedSpotTraining"] = True
        request["StoppingCondition"]["MaxWaitTimeInSeconds"] = 24 * 3600
    request["HyperParameters"] = {"max_steps": str(max_steps)}
    request["Environment"] = {"MAX_STEPS": str(max_steps), "V4_BUCKET": BUCKET, "V4_JOB": name}
    sm.create_training_job(**request)


def add_training_args(parser):
    parser.add_argument("--instance", default=INSTANCE, choices=(INSTANCE, "ml.g6.xlarge"))
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--spot", action="store_true", help="Use Managed Spot Training")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_args(parser)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--name-suffix", default=stamp())
    parser.add_argument("--checkpoint-job", help="Reuse a stopped job's checkpoint prefix")
    args = parser.parse_args()
    name = f"gpu-workloads-v4-{args.name_suffix}"
    submit(
        boto3.client("sagemaker", region_name=REGION), boto3.client("s3", region_name=REGION), name,
        instance=args.instance, max_steps=args.max_steps, image=args.image, checkpoint_job=args.checkpoint_job,
        spot=args.spot,
    )
    print(name)


if __name__ == "__main__":
    main()
