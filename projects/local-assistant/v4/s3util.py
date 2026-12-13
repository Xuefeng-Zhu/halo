"""Upload v4 artifacts to S3. Never prints AWS keys."""
from __future__ import annotations

from pathlib import Path

from paths import AWS_REGION, S3_BUCKET, S3_PREFIX, work


def upload_file(local: Path, key: str | None = None) -> str:
    import boto3
    key = key or f"{S3_PREFIX}/{local.name}"
    boto3.client("s3", region_name=AWS_REGION).upload_file(str(local), S3_BUCKET, key)
    uri = f"s3://{S3_BUCKET}/{key}"
    print(f"uploaded {local.name} -> {uri}", flush=True)
    return uri


def upload_outputs(paths: list[Path]) -> list[str]:
    uris = []
    for p in paths:
        if p.exists():
            uris.append(upload_file(p))
    work("s3_uris.json").write_text(__import__("json").dumps(uris, indent=1))
    return uris
