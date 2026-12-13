# Local assistant v4 training

## Score the published GGUF

Skip training and conversion. Download `qwen35-4b-v4-Q4_K_M.gguf` from the [v4 model](https://huggingface.co/frankzhu1994/qwen35-4b-local-assistant-v4), then follow the [ACEBench instructions](../../results/acebench/README.md) to serve it and run `verify_ace.py` with Python 3.12. Use a fresh `--out` for each attempt. The verifier refuses non-empty directories.

Generation uses temperature 0 (greedy) and sends no seed, so the seed belongs to the server: start `llama-server` with `--seed <seed>` for each seeded run, and give every run a fresh `ACE_OUT`. The submitted scores come from the matched Modal H100 job in [`results/h100_eval`](../../results/h100_eval/README.md), which serves base and v4 in one job with seeds 0, 1 and 2:

```bash
modal run projects/local-assistant/results/h100_eval/modal_eval.py --mode full --seeds 0,1,2
```

## Retrain on one GPU

The launcher (`train_portable.sh`) and the recipe (`configs/sft-qwen35-4b-tools-lora-v4.yaml`) are added by this submission. They exist on the submitted commit of the `work` branch, not on base commit `d1828363`, so run them from a checkout of the submitted commit. With Halo and the Hugging Face CLI installed, run this from the checkout root on a CUDA GPU with bf16 support and enough memory for the recipe.

```bash
bash projects/local-assistant/v4/train/train_portable.sh
```

The script downloads the training JSONL and merged v2 initialization, trains with the v4 recipe and writes the merged model to `$OUT_DIR/merged`. Both default downloads are public and require no HF token. Set `DATASET_REPO` and `INIT_REPO` to use other Hub mirrors. `DATA_DIR`, `INIT_DIR` and `OUT_DIR` default to `data`, `init` and `run` under `${TMPDIR:-/tmp}/local-assistant-v4`. Choose a fresh output directory on a disk with room for checkpoints and merged weights. Use a new `OUT_DIR` for every training retry.

Use `--dry-run` to print the commands. This path has been dry-run only. The historical SageMaker entrypoint below checks for compute capability 8.6 or 8.9. The portable script uses the installed Halo environment on the selected GPU.

## Export and score a retrained model

The launcher stops after merging. For a training retry, choose a new `OUT_DIR`. To export the completed run, use its original `OUT_DIR` and `INIT_DIR`. Set `LLAMA_CPP_DIR` to a llama.cpp b12907 checkout with the converter dependencies installed and binaries built under `build/bin`.

The original orchestrator staged the tokenizer from the full Qwen checkpoint. The portable export below fills missing files from merged v2 and preserves files already in the merge.

```bash
(
  set -eu
  : "${LLAMA_CPP_DIR:?Set LLAMA_CPP_DIR to the b12907 checkout}"
  scratch=${TMPDIR:-/tmp}/local-assistant-v4
  init=${INIT_DIR:-$scratch/init}
  out=${OUT_DIR:-$scratch/run}
  for file in tokenizer_config.json tokenizer.json vocab.json merges.txt chat_template.jinja; do
    if [ ! -f "$out/merged/$file" ]; then
      cp "$init/$file" "$out/merged/$file"
    fi
  done
  python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$out/merged" --outtype bf16 --outfile "$out/v4-bf16.gguf"
  "$LLAMA_CPP_DIR/build/bin/llama-quantize" "$out/v4-bf16.gguf" "$out/v4-retrained-Q4_K_M.gguf" Q4_K_M
)
```

Serve `v4-retrained-Q4_K_M.gguf` in place of the published file and follow the same [ACEBench instructions](../../results/acebench/README.md) with a fresh output directory.

## Historical SageMaker run

Historical: this A10G path produced the earlier single-run scores and is kept for reference. Its evaluation image (`pytorch-training 2.5.1-gpu-py311`) has Python 3.11, so `results/acebench/code/job.sh` calls `ace_gen.py` with `--allow-python-other`; the ACEBench parser preflight still runs before inference. Use Python 3.12 and the H100 job above for new scores.

From the checkout root, launch the orchestrator with a Python interpreter that has boto3. On this host you can use `/workspace/aws-venv/bin/python` in place of `python`. The host process uses the normal boto3 credential chain. The training jobs use the SageMaker execution role. Supply the Terra judge credential in the orchestrator's environment before launching.

```bash
run=/workspace/local-assistant-work/v4train
mkdir -p "$run"
nohup python projects/local-assistant/v4/train/orchestrate_v4.py > "$run/nohup.log" 2>&1 &
```

`STATE.json` records completed phases, job names, job status, secondary status, and billable seconds. Follow `orchestrate.log` in the same directory for recent CloudWatch training lines. Restart with the same command after a host interruption. The orchestrator reuses job names and skips completed phases. A stopped or failed full job can be restarted from its S3 checkpoints with `--resume-train`. An OOM stops the pipeline at 4096 tokens. You can select `--instance ml.g6.xlarge` if A10G capacity is unavailable, or `--spot` to use Managed Spot Training. Select these options when you start a new state file.

The smoke run takes three optimizer steps with evaluation disabled and saves its adapter. The full job keeps 16 packed sequences per optimizer step and saves optimizer and RNG state for resume. It writes `adapter/` and `merged/` both to the SageMaker output tar and to `local-assistant/v4/train/<job>/` in the bucket. `TRAIN_DONE`, `MERGE_DONE`, and `UPLOAD_DONE` mark those stages in CloudWatch.

When `STATE.json` shows `"status": "done"`, the Q4_K_M GGUF is in `/workspace/local-assistant-work/gguf/` and under `w2c/gguf/` in S3. ACEBench scores are in `results/acebench/v4/scores.json` and When2Call metrics are in `results/when2call/generation/v4/metrics.json`, relative to the project. The evals use the v3 harness and llama.cpp b12907 settings. The When2Call generation job and Terra judge use the same 600-item sample. Use `--judge-python` if your BFCL and httpx installation lives outside `/workspace/benchmark-research/mt-venv`.

## Runtime and cost

The default DLC is the AWS PyTorch 2.9.0 training image with Python 3.12 and CUDA 13. The entrypoint installs PyTorch 2.11.0 and the Halo checkout from `HEAD`, with the v4 config and entrypoint from the working tree. You can pass the published `-v1.9` image tag via `--image`. Full attention uses SDPA because FlashAttention 2 needs a matching wheel. The GatedDeltaNet layers still use the pinned FLA and causal-conv1d extensions. The smoke run checks these kernels and memory use on the selected GPU.

At the historical v3 rate of about $1.41 per A10G hour, a 6 to 12 hour full job would cost about $8.46 to $16.92. Allow about $1.41 per additional hour for smoke and generation evals, plus up to $2 for Terra judging and separate S3 charges. Setup and downloading count toward the 12-hour job limit. The successful full job on one ml.g5.xlarge (A10G) recorded 23,117 billable seconds in `STATE.json`, including job setup. Check the rate on your account before submitting. [Historical When2Call run](../../results/when2call/generation/README.md)
