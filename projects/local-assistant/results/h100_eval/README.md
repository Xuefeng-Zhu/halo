# Matched base vs v4 evaluation on one H100

Run on 2026-12-13. One Modal job on a single NVIDIA H100 80GB (driver 620.70.10, Python 3.12.1 in the container) served the base Qwen3.5-4B Q4_K_M and the v4 Q4_K_M GGUF with llama.cpp b12907 `llama-server` (`--jinja -ngl 99 -c 49152 -np 4 -cram 0 --chat-template-kwargs '{"enable_thinking":false}' -t 4`, the flags of the earlier A10G runs) and evaluated each model three times, with server seeds 0, 1 and 2. Model order alternated by seed. Every run wrote to fresh directories. The GGUFs match `../BASE_GGUF_PROVENANCE.md` (SHA-256 checked inside the job). ACEBench uses the pinned checkout (56dd66c) and `verify_ace.py`, with its coverage check (1,940 turns, 1,700 units) and unchanged grader. When2Call uses the same 600-item sample as before (`build_w2c_items.py` rebuilds it from When2Call commit ecc8d42 and checks the SHA-256), the same `w2c_gen.py` and the Terra judge prompt (test-only judge) from `../when2call/generation/code/judge.py`.

## What is in this directory

| Path | What it is |
|---|---|
| `manifest.json` | The Modal job manifest (GPU, flags, GGUF hashes, six runs) |
| `logs/` | The Modal job log (`job.txt`), per-run ACEBench and When2Call generation logs (`ace_*.txt`, `w2c_*.txt`), and the first 60 lines of each llama-server log (`server_*.head.txt`). Renamed from `.log` because the repository ignores `*.log`. Raw replies (about 29 MB) and full server logs (2.4 MB each) stay outside git |
| `runs/<model>_seed<n>/` | ACEBench category scores (`scores.json`), generation settings (`ace_gen_manifest.json`), the 600 judged When2Call labels (`*.judge-terra.jsonl`) and their metrics |
| `summary.json`, `table.md` | Per-run and aggregate numbers (the table below) |
| `labels_manifest.json` | SHA-256, correct count and total of each run's saved When2Call label file, keyed by model and seed; `summarize.py` checks it so a label file copied from another run is rejected |
| `modal_eval.py` | The Modal launcher that produced these numbers (provenance, needs a Modal account) |
| `rerun_local.py` | The token-free rerun on one local NVIDIA GPU (`run.command` in `competition/submission.yaml`) |
| `summarize.py` | Validates a run set, then computes the table. Recomputes from saved labels with no key |
| `build_w2c_items.py` | Rebuilds the 600-item When2Call sample, shares its code with `../when2call/generation/code/prep.py` through `w2c_sample.py`, checks the SHA-256 |
| `test_h100_eval.py` | Offline tests (no GPU, key or network) |

## Rerun without any token (run.command)

```bash
python3 projects/local-assistant/results/h100_eval/rerun_local.py --dry-run --out "$(mktemp -d)"   # check prerequisites only
python3 projects/local-assistant/results/h100_eval/rerun_local.py --out "$(mktemp -d)"                   # run.command does the same through bash -c
python3 projects/local-assistant/results/h100_eval/rerun_local.py --out "$(mktemp -d)" --judge       # also label When2Call (paid test-only judge, needs OPENAI_API_KEY)
```

Use a fresh output directory for every invocation (`--out` must be new or empty; `mktemp -d` gives one), so running the command twice does not stop on a populated directory. Needs Python 3.12 exactly (checked before any download), one NVIDIA GPU of an allowed type (H100, H200, B200, B300 or RTX 6000 PRO), pandas, openpyxl and tqdm (the ACEBench grader's packages), git, curl, tar, and cmake plus the CUDA toolkit to build llama.cpp (or `--llama-server PATH` for an existing b12907 build). It needs no Modal, AWS or Hugging Face token and installs nothing itself. Steps:

1. Clones the pinned public ACEBench (56dd66c) and When2Call (ecc8d42) into `--work` (default `/tmp/halo_h100_eval`), or uses `--acebench` and `--when2call` checkouts at those commits.
2. Builds llama.cpp b12907 `llama-server` with CUDA (`--cuda-arch` 90 for H100 and H200, the default; 100 for B200 and B300; 120 for RTX 6000 PRO). About 10 to 15 minutes.
3. Downloads `qwen35-4b-v4-Q4_K_M.gguf` from the public Hugging Face repository `frankzhu1994/qwen35-4b-local-assistant-v4`.
4. Gets the base `qwen35-4b-base-Q4_K_M.gguf`: `--base-gguf PATH`, or `--base-gguf-url URL`, or `base/qwen35-4b-base-Q4_K_M.gguf` in the same public repository (uploaded there, SHA-256 `9d0f54c8...`), or it converts the public `Qwen/Qwen3.5-4B` with `convert_hf_to_gguf.py` and `llama-quantize Q4_K_M` from llama.cpp b12907 (needs torch, transformers, numpy, gguf and safetensors in the Python environment; this is the recipe in `../BASE_GGUF_PROVENANCE.md`). Both GGUFs are checked against the SHA-256 values there. A mismatch stops the run unless `ALLOW_SHA_MISMATCH=1`, because then the base model is not the file behind the published numbers (the provenance file notes the Hub revision of Qwen3.5-4B was not pinned). With the override the log says MISMATCH (never "ok") and the manifest records the actual digest, the expected digest and `sha256_override: true`.
5. For seeds 0, 1 and 2 (model order alternating) starts `llama-server` with the flags above plus `--seed <seed>` and runs `verify_ace.py` (ACEBench, zh and en, all 15 non-agent categories) and `w2c_gen.py` (When2Call, 600 items) into fresh directories under `--out`.
6. Runs `summarize.py` with the selected `--seeds`: ACEBench means and standard deviations always. Only with `--judge` are the free-text When2Call replies labelled by the test-only Terra judge (about $2 for six runs, needs `OPENAI_API_KEY`) and its metrics added; a set `OPENAI_API_KEY` alone does not start paid judging. Without `--judge` the raw replies stay in `--out/when2call` and the When2Call part is skipped. `summarize.py` validates every run (labels or raw replies present, sample UUIDs, valid label values) before any paid call. Native tool calls never need the judge.

About 84 minutes of evaluation on an H100 (the Modal job took 5,040 s), plus the build. `--smoke` runs 3 ACEBench items in two categories and 6 When2Call items for one seed and writes no summary. `--cpu` skips CUDA and GPU offload and is only meant for smoke tests. The script was dry-run and smoke-tested on a CPU-only machine with local GGUFs (see the commit message); it has not been run on a GPU other than through the Modal launcher below.

## Check or recompute the table from the saved evidence (no key, no network)

```bash
python3 projects/local-assistant/results/h100_eval/summarize.py projects/local-assistant/results/h100_eval /tmp/h100_check
python3 -m pytest -q projects/local-assistant/results/h100_eval/test_h100_eval.py   # needs pytest, runs offline
```

This reads the 180 saved ACEBench category scores and 3,600 saved When2Call labels, needs no cost file, and writes the same numbers as `summary.json` and the same `table.md`. Before it computes anything it requires exactly the six runs {base-4b, sft-v4} x seeds {0, 1, 2}, with no duplicate or missing pair, all 15 categories for zh and en in every ACEBench file, and every When2Call file to cover each of the 600 sampled question UUIDs exactly once. A run with one complete pair, a repeated or missing UUID, or a failed label stops with an error, and no judge call is made for a run set that fails these checks. It also checks that each saved label file matches `labels_manifest.json` for its model and seed. Fresh judging (`--judge`) needs `OPENAI_API_KEY` and `httpx`, and `judge.py` no longer needs the BFCL packages or a fixed checkout path.

## Provenance: the Modal job behind the numbers

```bash
python3.12 -m venv venv && venv/bin/pip install modal && venv/bin/modal setup
venv/bin/modal run projects/local-assistant/results/h100_eval/modal_eval.py --mode smoke   # 2 minutes, a few items
venv/bin/modal run projects/local-assistant/results/h100_eval/modal_eval.py --mode full --seeds 0,1,2
# download runs/<run_id> from the Modal volume halo-h100-eval, then judge and summarize
# (needs OPENAI_API_KEY for the test-only Terra judge and an interpreter with httpx):
python projects/local-assistant/results/h100_eval/summarize.py <run_dir> <out_dir> --judge
```

The base GGUF must first be uploaded to the volume: `modal volume put halo-h100-eval qwen35-4b-base-Q4_K_M.gguf /gguf/qwen35-4b-base-Q4_K_M.gguf`. The v4 GGUF is downloaded from Hugging Face inside the job. `modal_eval.py` compiles llama.cpp for sm_90 once on a CPU container, then both models and all runs share one GPU job (5,040 s wall clock). It needs a Modal account, so judges should use `rerun_local.py`.

## Results (percent; three runs each, mean ± sample standard deviation)

| metric | base-4b runs | base-4b mean ± std | sft-v4 runs | sft-v4 mean ± std |
|---|---|---:|---|---:|
| acebench.overall | 60.9 / 61.0 / 61.3 | 61.07 ± 0.21 | 73.1 / 73.0 / 73.0 | 73.03 ± 0.06 |
| acebench.zh_overall | 62.9 / 62.5 / 63.3 | 62.9 ± 0.4 | 70.5 / 70.5 / 70.4 | 70.47 ± 0.06 |
| acebench.en_overall | 58.9 / 59.5 / 59.3 | 59.23 ± 0.31 | 75.7 / 75.5 / 75.6 | 75.6 ± 0.1 |
| acebench.zh_special_error_param | 18.0 / 18.0 / 20.0 | 18.67 ± 1.15 | 38.0 / 40.0 / 40.0 | 39.33 ± 1.15 |
| acebench.en_special_error_param | 10.0 / 10.0 / 10.0 | 10.0 ± 0.0 | 44.0 / 44.0 / 40.0 | 42.67 ± 2.31 |
| when2call.accuracy | 59.67 / 60.17 / 61.0 | 60.28 ± 0.67 | 81.33 / 81.5 / 80.83 | 81.22 ± 0.35 |
| when2call.correct | 358 / 361 / 366 | 361.67 ± 4.04 | 488 / 489 / 485 | 487.33 ± 2.08 |
| when2call.recall_request_for_info | 44.0 / 44.0 / 45.0 | 44.33 ± 0.58 | 76.0 / 76.0 / 75.0 | 75.67 ± 0.58 |
| when2call.recall_cannot_answer | 38.0 / 40.0 / 41.0 | 39.67 ± 1.53 | 83.5 / 83.5 / 83.0 | 83.33 ± 0.29 |
| when2call.recall_tool_call | 97.0 / 96.5 / 97.0 | 96.83 ± 0.29 | 84.5 / 85.0 / 84.5 | 84.67 ± 0.29 |

Scores per run are in `summary.json`, per-run ACEBench category scores in `runs/*/scores.json` and judged When2Call labels in `runs/*/*.judge-terra.jsonl`. The raw replies (about 29 MB) stay outside git.

## What the seed does

Generation uses temperature 0, so the server `--seed` does not change the sampling. The runs still differ slightly. Four llama.cpp slots batch requests in a timing-dependent order on the GPU, which is the most likely cause, but we did not isolate it, and the externally judged When2Call text adds judge variation of its own. The three runs measure repeated-evaluation variation of the same weights, not training-seed variance. The standard deviations are small. They do not include variation from the training seed (unknown) or from the choice of benchmark items, and there is no paired confidence interval here.

## Earlier A10G numbers

The first submission reported one greedy run per model in separate SageMaker A10G jobs: ACEBench 61.1 to 72.85, When2Call 61.5 to 81.17. They are kept as historical results (`../acebench/README.md`, `../when2call/`). For the same GGUFs the H100 means differ from those single runs by 0.03 and 0.18 points on ACEBench overall and by 1.2 (base) and 0.05 (v4) points on When2Call accuracy. The When2Call base difference is the largest, 1.2 points on 600 items, and was not investigated further. The White Circle safety numbers are not part of this evaluation: they come from one CPU run (`../safety_whitecircle/README.md`).

## Cost

About 84 minutes on one H100, plus a CPU build container and a short smoke job (Modal list prices, estimated under $10 in total, not read from a bill). Terra judging of the 3,600 When2Call replies cost $2.22.
