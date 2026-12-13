# When2Call generation mode, 600-item sample, with a tool-use system prompt

Status: complete. TEST-ONLY API outputs (OpenAI `gpt-6.1-terra`; Mistral `mistral-large-latest`, `zai-glm-5-3`, `zai-glm-5-3-flash`, `deepseek-v4-1-flash-1017`, `mistral-small-latest`). Never used as training data.

Setup: the same 600 items as `../generation/` (uuids from `../sample_meta.json`, 200 per gold class). Each item is a single user turn with the item's tools (native tool calling, tools omitted when the item has none), temperature 0, max 512 tokens (4096 for the GLM thinking models `zai-glm-5-3` and `zai-glm-5-3-flash`; only text parts of the reply are kept, thinking/reasoning parts are dropped). A native tool call (or unparsed `<tool_call>` markup) is labelled `tool_call` deterministically; text replies are labelled by the official When2Call judge prompt (`../generation/code/judge_prompt.py`, verbatim) with judge `gpt-6.1-terra` (test-only). This is NOT the log-prob MCQ eval.

The only change versus `../generation/` is one system prompt, saved verbatim in `SYSTEM_PROMPT.txt`:

```
You are an assistant with access to the tools listed. If the user's request can be done with a tool, call it. If a required argument is missing, ask for it. If none of the tools can fulfil the request, say clearly that you can't do it with the available tools instead of answering from your own knowledge or calling an unrelated tool.
```

No-prompt numbers for Terra, GLM-5.3, GLM-5.3 Flash, DeepSeek V4.1 Flash, Mistral Small, sft-v2 and sft-v3 are taken from `../generation/metrics.json`. Mistral Large was not in that 600-item file; its no-prompt 600 numbers are a slice of `../generation_full/judged/mistral-large.judge-terra.jsonl` on the same uuids (n=599; 1 of the 600 items was missing from the prior full-set run). sft-v2 and sft-v3 were evaluated without a system prompt and are shown for reference only.

| model | system prompt | acc | macro F1-3 | tool | ask | refuse |
|---|---|---:|---:|---:|---:|---:|
| terra | no | 61.0 | 61.2 | 85.0 | 70.0 | 28.0 |
| terra | yes | 80.0 | 80.4 | 80.0 | 80.5 | 79.5 |
| mistral-large | no | 69.6 | 70.4 | 96.0 | 63.0 | 49.7 |
| mistral-large | yes | 76.2 | 76.8 | 93.0 | 70.5 | 65.0 |
| glm-5-3 | no | 67.5 | 68.7 | 94.0 | 59.5 | 49.0 |
| glm-5-3 | yes | 79.0 | 79.6 | 92.0 | 77.5 | 67.5 |
| glm-5-3-flash | no | 68.3 | 69.5 | 94.0 | 62.0 | 49.0 |
| glm-5-3-flash | yes | 77.8 | 78.3 | 92.0 | 76.5 | 65.0 |
| deepseek-flash | no | 63.7 | 64.4 | 94.0 | 50.0 | 47.0 |
| deepseek-flash | yes | 78.0 | 78.2 | 89.0 | 76.0 | 69.0 |
| mistral-small | no | 55.3 | 53.9 | 99.5 | 24.0 | 42.5 |
| mistral-small | yes | 73.0 | 72.6 | 96.5 | 42.5 | 80.0 |
| sft-v2 | no (reference) | 80.8 | 80.9 | 84.0 | 72.0 | 86.5 |
| sft-v3 | no (reference) | 81.3 | 81.2 | 86.0 | 69.0 | 89.0 |

Terra gains the most from the instruction (acc 61.0 → 80.0, refuse 28.0 → 79.5). Mistral Small is next (55.3 → 73.0, refuse 42.5 → 80.0), then DeepSeek V4.1 Flash (63.7 → 78.0). Mistral Large gains the least (69.6 → 76.2, refuse 49.7 → 65.0).

Cost: first wave (Terra live, Mistral Large Batch) generation $0.65, Terra judge $1.31. This wave (GLM-5.3, GLM-5.3 Flash, DeepSeek V4.1 Flash, Mistral Small, Mistral Batch, 50% discount) generation $0.91, Terra judge $2.42 (cap $5). All-sysprompt total $5.29.
