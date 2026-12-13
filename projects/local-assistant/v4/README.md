# v4 SFT data generation

Plan: `../V4_DATA_PLAN.md`. This folder holds the scripts. Large artifacts live in
`/workspace/local-assistant-work/v4/` and on S3 (`s3://gpu-workloads-256604024085-us-west-2/local-assistant/v4/`).
Do not commit datasets, batch I/O, or secrets.

Generation uses the **Mistral Batch API** (`/v1/batch/jobs`, 50% off) with only the open models
`zai-glm-5-3-flash` and `deepseek-v4-1-flash-1017`. Mistral-native models and OpenAI/Codex are
test-only and must not be submitted. GLM replies use `max_tokens=4096` and only the text parts
are kept. Hard spend cap: **$25**.

```bash
# resumable orchestrator (long poll sleeps, state on disk)
nohup /workspace/local-assistant-work/v4/.venv/bin/python -u \
  /workspace/halo-private/projects/local-assistant/v4/orchestrate.py \
  > /workspace/local-assistant-work/v4/orchestrate.stdout \
  2>&1 &
```

`STATE.json` in the work directory records phases, job ids, and spend.
