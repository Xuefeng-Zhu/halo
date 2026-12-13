# SageMaker GPU runner (When2Call)

This is the job used to score the official When2Call MCQ test on `ml.g5.xlarge` (A10G 24 GB) in us-west-2.

- Job name (must start with `gpu-workloads-`): `gpu-workloads-w2c-1202-055200`
- Role: `arn:aws:iam::256604024085:role/gpu-workloads-sagemaker-oregon`
- Bucket: `s3://gpu-workloads-256604024085-us-west-2/w2c/`
- Image: `763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:2.5.1-gpu-py311-cu124-ubuntu22.04-sagemaker`
- Inputs: `code/` (`job.sh`, `w2c_mcq_score.c`, `prompts.bin`, `src.tar.gz` of llama.cpp b12907) and `gguf/` (the three Q4_K_M files)
- `job.sh` builds llama.cpp with `GGML_CUDA=ON` (`CMAKE_CUDA_ARCHITECTURES=86` for A10G), compiles `w2c_mcq_score`, and scores `sft-v3`, `base-4b`, `sft-v2` sequentially with `--ngl 99 --ctx 8192 --batch 512`
- Outputs land in `/opt/ml/model` and are uploaded as `s3://…/w2c/output/<job>/output/model.tar.gz`

The IAM user can submit training jobs only on `ml.g5.xlarge` or `ml.g6.xlarge`, and cannot create roles or buckets. Do not put AWS keys in the job environment; the job uses the execution role.

For ACEBench, reuse this pattern: same image, instance type, role, bucket prefix, and job-name prefix; swap the entrypoint and input channels. The Qwen3.5-4B Q4 GGUFs can stay in `s3://…/w2c/gguf/`.
