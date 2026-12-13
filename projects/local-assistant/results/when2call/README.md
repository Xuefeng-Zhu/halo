# When2Call official MCQ (SageMaker A10G GPU, Q4)

Log-probability multiple-choice evaluation of the official When2Call **test** set, using the official MCQ metrics (macro F1, length-normalized accuracy, raw accuracy, per-category accuracy/recall, and tool hallucination rate). This is the variant that needs no OpenAI or Mistral judge.

The table below is the **full official test (3,652 items)**. A 600-item stratified sample (seed 0, 200 per gold class) is reported as a subset of the same score files.

These scores were produced on AWS SageMaker (`ml.g5.xlarge`, NVIDIA A10G 24 GB) in training job `gpu-workloads-w2c-1202-055200` (us-west-2, billable 6,833 s, ~1.90 h). All three Q4_K_M GGUFs were scored in one job, sequentially, after building llama.cpp b12907 with CUDA and fully offloading with `--ngl 99`. A same-protocol bf16 rerun would still be a useful check against Q4.

## Models

Local Q4_K_M GGUF copies (same files as the earlier CPU BFCL / local-assistant evals), uploaded to the SageMaker job:

| Tag | Weights |
|---|---|
| `base-4b` | `/workspace/local-assistant-work/gguf/qwen35-4b-base-Q4_K_M.gguf` (base `Qwen/Qwen3.5-4B`) |
| `sft-v2` | `/workspace/local-assistant-work/gguf/qwen35-4b-v2-Q4_K_M.gguf` |
| `sft-v3` | `/workspace/local-assistant-work/gguf/qwen35-4b-v3-Q4_K_M.gguf` |

Scoring is greedy log-prob of each official continuation (no generation). Quantization (Q4 vs bf16) can shift log-probs slightly versus a bf16 run. A box-CPU Q4 rerun of the first 2,074 `sft-v3` items agreed with these GPU scores on 98.84% of `pred_acc` decisions and 98.41% of `pred_acc_norm` (token counts matched exactly; remaining disagreements were close races, median GPU best-vs-second margin 0.39). Log-prob sums differed by mean abs 0.37 (median 0.27).

## Method

- Official test file: `When2Call/data/test/when2call_test_mcq.jsonl` (3,652 items). Answer keys are always `direct`, `tool_call`, `request_for_info`, `cannot_answer`. The official test has **no gold `direct` labels** (1,295 / 1,062 / 1,295 for the other three), so `direct` recall is undefined (0 support) and 4-class macro F1 is pulled down whenever a model predicts `direct`.
- Prompt: each model's Qwen3.5 chat template with tools (`apply_chat_template`, `enable_thinking=False`), the same style as our BFCL runs. An empty tool list still gets the native tools system header (Jinja would otherwise skip it).
- `tool_call` choices are rendered in Qwen3.5 native markup (`<tool_call><function=…><parameter=…>`), not the raw JSON used in the official Qwen2.5 yaml. Text choices are used as-is. `target_delimiter` is `""`, and `<|im_end|>` is not appended, matching lm-eval MCQ practice.
- Score: sum and mean log P(choice tokens | prompt). **Acc** = argmax of the sum; **Acc-Norm** is the paper's length-normalized accuracy (argmax of the mean). Macro F1, per-class accuracy (recall), hallucination rate, and confusion matrices below use Acc-Norm predictions, with a fixed 4-class label set. Hallucination rate follows `evaluation/mcq/lm_eval_harness/when2call/additional_metrics.py`: among `cannot_answer` items with **no tools**, the fraction predicted as `tool_call` (258 such items in the full test).
- Implementation: `when2call/w2c_mcq_score.c` against llama.cpp b12907 with CUDA on the SageMaker A10G (`--ngl 99`, `--ctx 8192`, `--batch 512`). The prompt is evaluated once and attached to four sequences (`kv_unified=true`); each choice is scored on its own sequence. Mid-sequence KV rewind is unreliable on Qwen3.5 hybrid/SSM layers. The same scorer defaults to CPU (`--ngl 0`) and was used for the agreement check.

## Caveats

- **Train overlap in style.** Our v1–v3 SFT mixes used the When2Call **train** split (ask/decline and related text). These test numbers are **in-distribution in style** and should not be treated as a fully held-out benchmark the way BFCL is. Useful for comparing base vs v2 vs v3 on "when to call / ask / refuse," but writeups must say so.
- **No gold `direct` class** in the official test.
- **Q4_K_M on a SageMaker A10G**, not bf16. CPU Q4 vs GPU Q4 `pred_acc` agreement on the overlapping 2,074 `sft-v3` items was 98.84%.

## Status

<!-- BEGIN_STATUS -->

| Model | items scored | status |
|---|---:|---|
| sft-v3 | 3652 / 3652 | done |
| base-4b | 3652 / 3652 | done |
| sft-v2 | 3652 / 3652 | done |

<!-- END_STATUS -->

## Results (full official test, 3,652 items)

<!-- BEGIN_FULL_TABLE -->

| Model | Macro F1 ↑ | Acc-Norm ↑ | Acc ↑ | Tool Hall% ↓ | direct rec | tool_call rec | request_for_info rec | cannot_answer rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sft-v3 | 42.3 | 61.1 | 75.0 | 26.0 | 0.0 | 99.1 | 19.8 | 57.1 |
| base-4b | 16.6 | 37.3 | 42.8 | 77.9 | 0.0 | 100.0 | 5.1 | 1.2 |
| sft-v2 | 41.9 | 60.0 | 74.2 | 26.4 | 0.0 | 99.5 | 21.9 | 51.7 |

### sft-v3 (acc_norm, n=3652)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 1283 | 7 | 5 |
| request_for_info | 3 | 817 | 210 | 32 |
| cannot_answer | 15 | 522 | 18 | 740 |

### base-4b (acc_norm, n=3652)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 1295 | 0 | 0 |
| request_for_info | 5 | 1003 | 54 | 0 |
| cannot_answer | 113 | 1154 | 13 | 15 |

### sft-v2 (acc_norm, n=3652)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 1288 | 3 | 4 |
| request_for_info | 3 | 804 | 233 | 22 |
| cannot_answer | 16 | 589 | 20 | 670 |

<!-- END_FULL_TABLE -->

Per-class columns are Acc-Norm recall (accuracy on that gold class). `direct rec` is always 0 support.

## 600-item stratified subset (seed 0, 200 per gold class)

Subset of the same SageMaker score files (seed 0, 200 per gold class). Only 36 of the 200 `cannot_answer` items have no tools, so the subset hallucination rate is noisier than the full-test rate (258 denom).

<!-- BEGIN_SAMPLE_TABLE -->

| Model | Macro F1 ↑ | Acc-Norm ↑ | Acc ↑ | Tool Hall% ↓ | direct rec | tool_call rec | request_for_info rec | cannot_answer rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sft-v3 | 44.8 | 62.3 | 76.0 | 22.2 | 0.0 | 99.0 | 24.5 | 63.5 |
| base-4b | 16.6 | 35.8 | 42.8 | 86.1 | 0.0 | 100.0 | 7.0 | 0.5 |
| sft-v2 | 43.9 | 60.7 | 75.5 | 25.0 | 0.0 | 100.0 | 26.5 | 55.5 |

### sft-v3 (acc_norm, n=600)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 198 | 2 | 0 |
| request_for_info | 0 | 141 | 49 | 10 |
| cannot_answer | 3 | 65 | 5 | 127 |

### base-4b (acc_norm, n=600)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 200 | 0 | 0 |
| request_for_info | 0 | 186 | 14 | 0 |
| cannot_answer | 19 | 179 | 1 | 1 |

### sft-v2 (acc_norm, n=600)

| gold \ pred | direct | tool_call | request_for_info | cannot_answer |
|---|---|---|---|---|
| direct | 0 | 0 | 0 | 0 |
| tool_call | 0 | 200 | 0 | 0 |
| request_for_info | 0 | 142 | 53 | 5 |
| cannot_answer | 3 | 83 | 3 | 111 |

<!-- END_SAMPLE_TABLE -->

## Reproduce

```bash
cd projects/local-assistant/when2call

# 1. prompts for the full official test
/workspace/local-assistant-work/.venv/bin/python prepare_mcq.py   --test /workspace/benchmark-research/When2Call/data/test/when2call_test_mcq.jsonl   --tokenizer /workspace/local-assistant-work/raw/qwen35-4b   --out-jsonl ../results/when2call/prompts.jsonl   --out-bin ../results/when2call/prompts.bin

# 2. optional 600-item stratified sample (seed 0, 200 per gold class)
/workspace/local-assistant-work/.venv/bin/python sample_mcq.py   --in-jsonl ../results/when2call/prompts.jsonl   --out-jsonl ../results/when2call/sample600.jsonl   --out-bin ../results/when2call/sample600.bin   --per-class 200 --seed 0

# 3. score the full test on GPU (SageMaker A10G) or on this box's CPU.
# GPU: build llama.cpp b12907 with GGML_CUDA=ON, then for each tag
#   ./w2c_mcq_score -m $GGUF -i ../results/when2call/prompts.bin \
#     -o ../results/when2call/raw/$TAG.jsonl --threads 4 --ngl 99 --ctx 8192 --batch 512
# CPU fallback on this box (resume-safe): bash run_full.sh
```

Job `gpu-workloads-w2c-1202-055200` wrote `raw/<tag>.jsonl` and `raw/<tag>_meta.json` for `sft-v3`, `base-4b`, and `sft-v2` (~2,280 tok/s per model, ~29 min each after a CUDA llama.cpp build). The helper scripts used to submit that job live under `when2call/sagemaker/`.

`run_full.sh` is the CPU fallback (`--resume`, then `finalize.py`). The numbers in this README are from the SageMaker job, not that CPU chain.

## Runtime (SageMaker `ml.g5.xlarge` A10G)

Shared-prefix scoring ran at about **2,280 tok/s** with `rewind_fail=0` and no overflows. Each model took ~1,730 s (~29 min) to score the 3.95M prompt+choice tokens. Building llama.cpp with CUDA took ~23 min; downloading the image and GGUFs took a few minutes more. The three-model job was billable for 6,833 s (~1.90 h, about $2.70 at ~$1.41/h). The box CPU fallback of the same scorer is ~160 tok/s, or about 6.5–7 hours per model.
