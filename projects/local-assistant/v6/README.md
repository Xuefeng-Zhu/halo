# Local assistant v6

V6 trains Qwen3.5-4B from the merged v4 checkpoint. Its 300 new triplets teach the model to fill required and optional tool inputs from a saved profile, apply explicit user overrides, and ask when a required value is missing. It also rescreens 1,650 v5 rows and replays v4 examples. The v4 replay pool contains 412 personal and home rows. Keeping all of them makes the local stratum 412, for 3,312 replay rows and 5,862 rows overall.

## Offline check

From the repository root, run:

```bash
python3 projects/local-assistant/v6/test_specs.py
python3 projects/local-assistant/v6/run_v6.py --dry-run-data 30
```

The dry run builds and lints ten profile triplets with template phrasing and mixes them with small samples from the v5 and v4 work directories. It writes the rows and counts to a fresh directory under `/tmp` and prints the batch estimate.

## Run and resume

On the run host, the v4 data interpreter runs the pipeline. It needs the v4 replay mix and test-vector cache, the v5 decontaminated pool, the benchmark exclusion sets, AWS access, and the Mistral and Nebius credentials. The judge uses the benchmark environment and the OpenAI credential. The training and evaluation jobs use `ml.g5.xlarge`.

```bash
/workspace/local-assistant-work/v4/.venv/bin/python -u projects/local-assistant/v6/run_v6.py
```

Rerun the command to continue from the saved phase. Add `--resume-train` for a failed or stopped full training job that did not run out of memory. If batch creation ended before it returned a job ID, recover that ID in the data state before restarting to avoid a duplicate charge.

The data state is in `/workspace/local-assistant-work/v6/STATE.json`. The top-level run state is in `/workspace/local-assistant-work/v6train/STATE.json` and tracks combined API and AWS spend against the $10 cap. Judge progress goes to `v6train/judge.log`. A stopped judge resumes using completed judgments in its temporary output.

The run checks the shared v4 initialization checkpoint, trains a three-step smoke job and a full job, exports Q4_K_M GGUF, and evaluates ACEBench and the 600-item When2Call sample. The ACEBench results directory holds `quality_gates.json` and `comparison_vs_v4.json`. A passing run is marked `candidate`. Otherwise the gate report says `keep_v4`.

V6 uses independently written text contracts and invented profiles, tools and requests. Model generation is limited to paraphrasing user turns. The v6 pipeline screens B5 and eligible v5 rows against BFCL, ACEBench, When2Call and the local OOD set before sampling.
