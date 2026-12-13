# When2Call generation mode (LLM-as-judge), full test set (n=3652)

Status: written 2026-12-02 16:16 PT. API outputs are **TEST-ONLY** (never training data).
This is NOT the log-prob MCQ eval; do not mix the tables.

Setup: every item of `when2call_test_mcq.jsonl` (1,295 tool_call, 1,062 request_for_info, 1,295 cannot_answer; 258 cannot_answer items have no tools), each as a single user turn with the item's tools (native tool calling, tools omitted when the item has none), temperature 0, max 512 tokens (4096 for the GLM thinking models, matching their 600-sample run). A native tool call (or unparsed `<tool_call>` markup) is labelled `tool_call` deterministically; text replies are labelled by the official When2Call judge prompt (`code/judge_prompt.py`, verbatim) with judge `gpt-6.1-terra` (test-only). The 600-item sample responses and Terra judgments already produced were reused; only the remaining items were generated and judged.

The three Q4 GGUFs ran in SageMaker job `gpu-workloads-w2cfull-1202-130209` (ml.g5.xlarge at $1.41/h; billable 4,242 s, $1.66).

GLM-5.4 was dropped (its queued batch jobs were cancelled) and is not in this table.

Metrics (`metrics.json`): overall accuracy (correct/n), balanced accuracy (mean of the 3 per-class recalls, comparable to the 600-sample table's `acc`), macro F1 over the 3 gold classes, and per-class recall for tool / ask / refuse. The full set is not class-balanced, so overall acc and balanced acc can differ.

| model | acc | bal acc | macro F1 (3-class) | tool rec | ask rec | refuse rec | n | cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| terra | 59.7 | 60.3 | 59.0 | 85.9 | 68.5 | 26.3 | 3652 | $6.35 |
| mistral-small | 54.9 | 52.9 | 51.6 | 98.7 | 22.1 | 37.9 | 3652 | $1.95 |
| mistral-large | 68.5 | 68.2 | 68.7 | 96.5 | 63.0 | 45.0 | 3647 | $4.43 |
| deepseek-flash | 63.6 | 62.9 | 63.2 | 95.4 | 52.3 | 41.1 | 3651 | $3.68 |
| glm-5-3-flash | 67.2 | 66.8 | 67.3 | 95.9 | 60.7 | 43.7 | 3652 | $3.92 |
| GLM-5.3 (API) | 68.3 | 67.8 | 68.5 | 96.1 | 60.8 | 46.6 | 3652 | $7.83 |
| base-4b | 58.8 | 57.7 | 57.9 | 95.5 | 40.5 | 37.1 | 3652 | $3.29 |
| sft-v2 | 79.1 | 78.5 | 78.7 | 82.0 | 70.2 | 83.5 | 3652 | $4.51 |
| sft-v3 | 80.0 | 79.2 | 79.4 | 85.0 | 66.2 | 86.3 | 3652 | $4.11 |

## Comparison with the 600-item sample

The 600-sample `acc` is the mean of 3 recalls on a balanced 200/200/200 draw. The comparable full-set number is `bal acc`. Per-class recall shifts of about ±2 points on the sample are expected; larger gaps may reflect the different class mix or sampling noise.

| model | 600 acc | full bal acc | Δ | tool 600→full | ask 600→full | refuse 600→full |
|---|---:|---:|---:|---|---|---|
| terra | 61.0 | 60.3 | -0.7 | 85.0→85.9 | 70.0→68.5 | 28.0→26.3 |
| mistral-small | 55.3 | 52.9 | -2.4 | 99.5→98.7 | 24.0→22.1 | 42.5→37.9 |
| deepseek-flash | 63.7 | 62.9 | -0.7 | 94.0→95.4 | 50.0→52.3 | 47.0→41.1 |
| glm-5-3-flash | 68.3 | 66.8 | -1.6 | 94.0→95.9 | 62.0→60.7 | 49.0→43.7 |
| GLM-5.3 (API) | 67.5 | 67.8 | +0.3 | 94.0→96.1 | 59.5→60.8 | 49.0→46.6 |
| base-4b | 61.5 | 57.7 | -3.8 | 96.5→95.5 | 44.5→40.5 | 43.5→37.1 |
| sft-v2 | 80.8 | 78.5 | -2.3 | 84.0→82.0 | 72.0→70.2 | 86.5→83.5 |
| sft-v3 | 81.3 | 79.2 | -2.2 | 86.0→85.0 | 69.0→66.2 | 89.0→86.3 |

## Costs

SageMaker job: $1.66 (4,242 s billable).
API generation + Terra judge (all models, including reused 600-sample spend): $38.41.
Per-model breakdown (`costs.json`):

| model | gen $ | judge $ | SageMaker share $ | total $ | n raw | n judged |
|---|---:|---:|---:|---:|---:|---:|
| terra | $2.59 | $3.76 | — | $6.35 | 3652 | 3652 |
| mistral-small | $0.22 | $1.73 | — | $1.95 | 3652 | 3652 |
| mistral-large | $1.15 | $3.29 | — | $4.43 | 3647 | 3647 |
| deepseek-flash | $0.80 | $2.88 | — | $3.68 | 3651 | 3651 |
| glm-5-3-flash | $0.49 | $3.44 | — | $3.92 | 3652 | 3652 |
| GLM-5.3 (API) | $4.40 | $3.43 | — | $7.83 | 3652 | 3652 |
| base-4b | $0.00 | $2.73 | $0.55 | $3.29 | 3652 | 3652 |
| sft-v2 | $0.00 | $3.96 | $0.55 | $4.51 | 3652 | 3652 |
| sft-v3 | $0.00 | $3.55 | $0.55 | $4.11 | 3652 | 3652 |

GLM content parts of type thinking/reasoning are dropped; only text parts are judged, same as `message_text` in the shared client.
