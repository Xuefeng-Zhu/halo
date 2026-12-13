Cell = accuracy % / mean output tokens (greedy, thinking off, vLLM on H100).

| | n | Qwen3.5-4B base | **v1 (ours)** | **v2 (ours)** | Qwen3.5-9B | Gemma-4-E4B-it | Qwen3.5-27B |
|---|---|---|---|---|---|---|---|
| single | 39 | 92.3 / 47 | 94.9 / 46 | 94.9 / 47 | 92.3 / 50 | 89.7 / 28 | 92.3 / 48 |
| parallel | 34 | 82.4 / 99 | 79.4 / 97 | 79.4 / 97 | 82.4 / 99 | 79.4 / 60 | 82.4 / 101 |
| multistep | 40 | 82.5 / 60 | 90.0 / 51 | 90.0 / 52 | 85.0 / 59 | 92.5 / 38 | 87.5 / 62 |
| personal | 31 | 71.0 / 50 | 71.0 / 47 | 77.4 / 47 | 74.2 / 49 | 74.2 / 27 | 87.1 / 53 |
| ask | 33 | 63.6 / 49 | 60.6 / 21 | 45.5 / 27 | 69.7 / 42 | 93.9 / 49 | 69.7 / 52 |
| confirm | 42 | 14.3 / 63 | 76.2 / 35 | 38.1 / 51 | 23.8 / 66 | 2.4 / 39 | 76.2 / 64 |
| no_tool | 37 | 62.2 / 76 | 91.9 / 23 | 100.0 / 17 | 59.5 / 71 | 86.5 / 82 | 89.2 / 107 |
| escalate | 25 | 56.0 / 306 | 100.0 / 30 | 100.0 / 30 | 52.0 / 270 | 76.0 / 49 | 68.0 / 372 |
| local_easy | 42 | 57.1 / 93 | 92.9 / 15 | 85.7 / 13 | 69.0 / 74 | 81.0 / 75 | 100.0 / 109 |
| **overall** | 323 | **64.1** / 86 | **84.2** / 40 | **78.3** / 42 | **67.5** / 80 | **74.0** / 50 | **84.5** / 98 |
| overall excl. 3 flagged | 320 | 64.7 | 85.0 | 79.1 | 68.1 | 74.7 | 85.3 |
| lang=en | 202 | 68.3 | 82.7 | 77.2 | 73.8 | 76.2 | 84.2 |
| lang=zh | 63 | 63.5 | 82.5 | 74.6 | 66.7 | 74.6 | 87.3 |
| lang=mix | 58 | 50.0 | 91.4 | 86.2 | 46.6 | 65.5 | 82.8 |
| generator=openai | 173 | 62.4 | 86.1 | 80.9 | 67.1 | 75.7 | 86.7 |
| generator=mistral | 150 | 66.0 | 82.0 | 75.3 | 68.0 | 72.0 | 82.0 |
| escalation P / R | 25 pos / 68 offered | 0.52 / 0.56 | 0.96 / 1.00 | 0.83 / 1.00 | 0.81 / 0.52 | 0.86 / 0.76 | 1.00 / 0.68 |
| gen seconds (323 prompts) | | 9.0 | 5.2 | 5.3 | 13.6 | 13.9 | 44.8 |

Error counts:

- Qwen3.5-4B base: acted_without_confirmation 35, unexpected_call 20, no_match 17, over_escalation 13, called_instead_of_asking 12, not_escalated 11, wrong_count 8
- **v1 (ours)**: no_match 21, called_instead_of_asking 13, unexpected_call 8, acted_without_confirmation 7, wrong_count 1, over_escalation 1
- **v2 (ours)**: acted_without_confirmation 25, no_match 19, called_instead_of_asking 18, over_escalation 5, unexpected_call 2, wrong_count 1
- Qwen3.5-9B: acted_without_confirmation 32, unexpected_call 25, no_match 18, not_escalated 12, called_instead_of_asking 9, wrong_count 5, over_escalation 3, no_question 1
- Gemma-4-E4B-it: acted_without_confirmation 41, no_match 18, unexpected_call 10, not_escalated 6, wrong_count 4, over_escalation 3, no_question 2
- Qwen3.5-27B: no_match 12, acted_without_confirmation 10, called_instead_of_asking 9, not_escalated 8, wrong_count 6, unexpected_call 4, no_question 1
