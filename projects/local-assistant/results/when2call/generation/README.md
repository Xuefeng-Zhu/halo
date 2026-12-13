# When2Call generation mode (LLM-as-judge), 600-item sample

Status: complete. API models (GPT-6.1 Terra, Mistral Small) and our three Q4 GGUFs (base-4b, sft-v2, sft-v3) were generated and judged with `gpt-6.1-terra`. The GGUFs ran in SageMaker job `gpu-workloads-w2cgen-1202-092950` (Completed; billable 1,173 s, about $0.46 on ml.g5.xlarge at $1.41/hr). No SageMaker jobs are left running.

Setup: the 600 items of `../sample600` (uuids from `sample_meta.json`, 200 per gold class; 36 of the cannot_answer items have no tools), each as a single user turn with the item's tools (native tool calling, tools omitted when the item has none), temperature 0, max 512 tokens. A native tool call (or unparsed `<tool_call>` markup) is labelled `tool_call` deterministically; text replies are labelled by the official When2Call judge prompt (`code/judge_prompt.py`, verbatim) with judge `gpt-6.1-terra` (test-only use). Luna judge agrees with the Terra judge on 98-99% of items (`judged/*.judge-luna.jsonl`) for the API models. This is NOT the log-prob MCQ eval; do not mix the tables.

Metrics (`metrics.json`): per-class recall, accuracy (= mean of the 3 recalls on this balanced sample), macro F1 over 3 gold classes and over the 4 label set (with `direct_answer`), hallucination rate (cannot_answer items with no tools labelled tool_call; with no tools a native call is impossible, so it is 0 by construction for native-calling models).

| model | acc | tool_call rec | request_for_info rec | cannot_answer rec | macro F1 (3-class) | macro F1 (4-class) | halluc. % |
|---|---:|---:|---:|---:|---:|---:|---:|
| terra | 61.0 | 85.0 | 70.0 | 28.0 | 61.2 | 45.9 | 0.0 |
| mistral-small | 55.3 | 99.5 | 24.0 | 42.5 | 53.9 | 40.4 | 0.0 |
| base-4b | 61.5 | 96.5 | 44.5 | 43.5 | 62.1 | 46.6 | 0.0 |
| sft-v2 | 80.8 | 84.0 | 72.0 | 86.5 | 80.9 | 60.6 | 0.0 |
| sft-v3 | 81.3 | 86.0 | 69.0 | 89.0 | 81.2 | 60.9 | 0.0 |
| deepseek-flash | 63.7 | 94.0 | 50.0 | 47.0 | 64.4 | 48.3 | 2.8 |
| glm-5-3-flash | 68.3 | 94.0 | 62.0 | 49.0 | 69.5 | 52.1 | 2.8 |
| GLM-5.3 (API) | 67.5 | 94.0 | 59.5 | 49.0 | 68.7 | 51.5 | 0.0 |

API cost: Terra generation $0.44, Mistral generation $0.08, judging (Terra) $0.93 for the two API models plus $1.67 for the three GGUFs, Luna agreement check $0.09. SageMaker job $0.46.
 Added test-only Mistral API models: GLM-5.3 Flash (API) gen $0.49; DeepSeek V4.1 Flash (API) gen $0.80; Terra judge $1.05.

GLM-5.4 was dropped and is not in this table.
 Added GLM-5.3 (API): full-set generation $4.40 (the 600-sample table is a slice of those outputs); Terra judge of the full set $3.43 (600 judgments taken from that run).
