# Local assistant v5

V5 continues Qwen3.5-4B LoRA SFT from the merged v4 model. It targets tool applicability, flattened multi-turn requests, invalid versus missing arguments, and structured calls. The mix aims for 2,600 new rows plus 2,400 stratified v4 replay rows.

## Launch

From the repository root on the run host, make the log directory before redirecting output.

```bash
mkdir -p /workspace/local-assistant-work/v5train
nohup /workspace/local-assistant-work/v4/.venv/bin/python -u projects/local-assistant/v5/run_v5.py > /workspace/local-assistant-work/v5train/nohup.log 2>&1 &
```

The v4 data interpreter has boto3, requests, and NumPy and runs both data and SageMaker orchestration. Terra scoring uses the benchmark environment at `/workspace/benchmark-research/mt-venv/bin/python` for its HTTP client. The run host needs the v4 replay mix and test embedding cache, the local benchmark exclusion data, AWS access, and the Mistral and Nebius API credentials. Terra uses the OpenAI key only for evaluation.

Rerun the same command to continue after interruption. A lock permits one orchestrator per run directory. Add `--resume-train` to resume a failed or stopped non-OOM full training job from its SageMaker checkpoints. If a batch creation request ended before the service returned a job ID, recover the ID in the data state before restarting. Automatically submitting again could incur a duplicate charge.

For an offline check, run the same entry point with `--dry-run-data 6`. It uses template phrasing, lints and mixes six rows per bucket, and writes the output to a fresh directory under `/tmp`.

## Phases and state

- `/workspace/local-assistant-work/v5/STATE.json` records data phase completion, batch IDs, spend, and errors. The phases are `init`, `programmatic`, `submit_gen`, `wait_gen`, `lint`, `decon`, `mix`, and `upload`. The mix and its stats go to the `local-assistant/v5/` S3 prefix.
- `/workspace/local-assistant-work/v5train/STATE.json` records the active phase, finished phases, SageMaker job status, Mistral batch IDs, and combined API and AWS costs against the $10 cap. During data processing, the active phase is prefixed with `data:`.
- Training prepares the init checkpoint, runs a three-step smoke job and a full training job, downloads the merge, and converts it to Q4_K_M GGUF. The evaluation jobs and scoring write to `results/acebench/v5/` and `results/when2call/generation/v5/` under the project. Both use the label `sft-v5`.
- The score comparison is saved as `results/acebench/v5/quality_gates.json`. It checks ACEBench and When2Call against the plan. The local OOD confirm, ask, and escalate comparison remains pending.

## Disclosure

V5 includes ACEBench-style text-contract rows. They use the published prompt style with independently written contracts, synthetic tools and dialogues, and code-generated answers. No benchmark test item is used as a template. Candidate rows are screened against BFCL, ACEBench, When2Call, and the local OOD exclusion sets. State this format exposure in the public writeup and model card when reporting ACEBench scores.
