"""Shared SageMaker helpers (copied from v6 submit_train.py); eval jobs only."""

import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REGION = "us-west-2"
BUCKET = "gpu-workloads-256604024085-us-west-2"
ROLE = "arn:aws:iam::256604024085:role/gpu-workloads-sagemaker-oregon"
PREFIX = "local-assistant/v7blend"
DLC = "763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:"
IMAGE = DLC + "2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker"
INSTANCE = "ml.g5.xlarge"
INSTANCES = (INSTANCE,)
INIT = "local-assistant/checkpoints/v4-merged/"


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
        raise ValueError("v7blend requires ml.g5.xlarge")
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



def add_training_args(parser):
    parser.add_argument("--instance", default=INSTANCE, choices=INSTANCES)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--spot", action="store_true", help="Use Managed Spot Training")
