# Eval findings (Dec 2, 2026)

All API outputs here are TEST-ONLY and never used as training data. Earlier no-system-prompt results are kept in place; the system-prompt rerun lives separately in `when2call/generation_sysprompt/`.

## When2Call generation mode, full 3,652 items (`when2call/generation_full/`)

| model | acc | tool | ask | refuse |
|---|---:|---:|---:|---:|
| sft-v3 (Q4) | 80.0 | 85.0 | 66.2 | 86.3 |
| sft-v2 (Q4) | 79.1 | 82.0 | 70.2 | 83.5 |
| Mistral Large | 68.5 | 96.5 | 63.0 | 45.0 |
| GLM-5.3 | 68.3 | 96.1 | 60.8 | 46.6 |
| GLM-5.3 Flash | 67.2 | 95.9 | 60.7 | 43.7 |
| DeepSeek V4.1 Flash | 63.6 | 95.4 | 52.3 | 41.1 |
| GPT-6.1 Terra | 59.7 | 85.9 | 68.5 | 26.3 |
| base-4b (Q4) | 58.8 | 95.5 | 40.5 | 37.1 |
| Mistral Small | 54.9 | 98.7 | 22.1 | 37.9 |

GLM-5.4 was dropped (batch jobs cancelled, no results).

## ACEBench, 15 non-agent categories, zh+en overall (`acebench/`)

Mistral Large 85.5, GLM-5.3 Flash 85.2, GLM-5.3 84.9, DeepSeek V4.1 Flash 84.5, Luna 83.9, Terra 83.3, Mistral Small 76.9, sft-v2 69.9, sft-v3 64.9, base-4b 61.1. This is not comparable with the leaderboard because the agent categories are skipped.

## Why API models score low on When2Call

When no tool fits the request, general assistants either ask a follow-up question, answer from their own knowledge, or call an unrelated tool, instead of saying they can't do it. Terra's full-set confusion on the 1,295 should-refuse items: 340 refused, 503 asked, 248 answered directly, 204 called a tool.

## System-prompt check (600-item sample, `when2call/generation_sysprompt/`)

One neutral instruction (in `SYSTEM_PROMPT.txt`) helps some models much more than others:

| model | system prompt | acc | tool | ask | refuse |
|---|---|---:|---:|---:|---:|
| Terra | no | 61.0 | 85.0 | 70.0 | 28.0 |
| Terra | yes | 80.0 | 80.0 | 80.5 | 79.5 |
| Mistral Large | no | 69.6 | 96.0 | 63.0 | 49.7 |
| Mistral Large | yes | 76.2 | 93.0 | 70.5 | 65.0 |
| GLM-5.3 | no | 67.5 | 94.0 | 59.5 | 49.0 |
| GLM-5.3 | yes | 79.0 | 92.0 | 77.5 | 67.5 |
| GLM-5.3 Flash | no | 68.3 | 94.0 | 62.0 | 49.0 |
| GLM-5.3 Flash | yes | 77.8 | 92.0 | 76.5 | 65.0 |
| DeepSeek V4.1 Flash | no | 63.7 | 94.0 | 50.0 | 47.0 |
| DeepSeek V4.1 Flash | yes | 78.0 | 89.0 | 76.0 | 69.0 |
| Mistral Small | no | 55.3 | 99.5 | 24.0 | 42.5 |
| Mistral Small | yes | 73.0 | 96.5 | 42.5 | 80.0 |
| sft-v2 | no | 80.8 | 84.0 | 72.0 | 86.5 |
| sft-v3 | no | 81.3 | 86.0 | 69.0 | 89.0 |

Terra gains the most from the instruction (acc 61.0 → 80.0, refuse 28.0 → 79.5). Mistral Small is next (55.3 → 73.0, refuse 42.5 → 80.0), then DeepSeek V4.1 Flash (63.7 → 78.0). Mistral Large gains the least (69.6 → 76.2, refuse 49.7 → 65.0).

## Takeaways for the writeup

- The advantage belongs to the fine-tuned small model, not small models in general: base 4B is 58.8 / 61.5. SFT teaches when to call, ask or refuse.
- The behavior is trained in, so no system prompt is needed. On device that means a shorter context, faster responses, and no API cost.
- Weak spots: ACEBench multi-turn and error_param (12-18), where large models are far ahead. Those cases should go through escalate_to_cloud.
