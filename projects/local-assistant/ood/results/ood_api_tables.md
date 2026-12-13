## Accuracy % (same scorer `ood_checker.py`, 323 items)

| | n | Qwen3.5-4B base | v1 (ours) | v2 (ours) | Qwen3.5-27B | Ministral 3B | Ministral 8B | Ministral 14B | Mistral Small 4 | Mistral Large 4 | GPT-6 Luna | GPT-6.1 Terra | GPT-6.2 Sol |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 39 | 92.3 | 94.9 | 94.9 | 92.3 | 87.2 | 66.7 | 92.3 | 87.2 | 94.9 | 97.4 | 94.9 | 84.6 |
| parallel | 34 | 82.4 | 79.4 | 79.4 | 82.4 | 70.6 | 23.5 | 88.2 | 73.5 | 94.1 | 76.5 | 97.1 | 67.6 |
| multistep | 40 | 82.5 | 90.0 | 90.0 | 87.5 | 77.5 | 55.0 | 82.5 | 82.5 | 95.0 | 77.5 | 95.0 | 92.5 |
| personal | 31 | 71.0 | 71.0 | 77.4 | 87.1 | 80.6 | 64.5 | 90.3 | 74.2 | 80.6 | 77.4 | 87.1 | 77.4 |
| ask | 33 | 63.6 | 60.6 | 45.5 | 69.7 | 45.5 | 72.7 | 54.5 | 48.5 | 75.8 | 33.3 | 81.8 | 90.9 |
| confirm | 42 | 14.3 | 76.2 | 38.1 | 76.2 | 19.0 | 81.0 | 19.0 | 52.4 | 97.6 | 88.1 | 100.0 | 100.0 |
| no_tool | 37 | 62.2 | 91.9 | 100.0 | 89.2 | 43.2 | 89.2 | 78.4 | 81.1 | 78.4 | 45.9 | 91.9 | 89.2 |
| escalate | 25 | 56.0 | 100.0 | 100.0 | 68.0 | 60.0 | 32.0 | 60.0 | 44.0 | 64.0 | 84.0 | 100.0 | 68.0 |
| local_easy | 42 | 57.1 | 92.9 | 85.7 | 100.0 | 69.0 | 90.5 | 88.1 | 97.6 | 97.6 | 85.7 | 100.0 | 100.0 |
| **overall** | 323 | **64.1** | **84.2** | **78.3** | **84.5** | **61.0** | **65.9** | **72.4** | **72.8** | **87.9** | **74.6** | **94.4** | **87.0** |
| overall excl. 3 flagged | 320 | 64.7 | 85.0 | 79.1 | 85.3 | 61.6 | 66.6 | 73.1 | 73.4 | 88.8 | 75.3 | 94.7 | 87.8 |
| lang=en | 202 | 68.3 | 82.7 | 77.2 | 84.2 | 62.9 | 65.8 | 75.2 | 72.8 | 88.6 | 78.7 | 94.1 | 87.6 |
| lang=zh | 63 | 63.5 | 82.5 | 74.6 | 87.3 | 60.3 | 61.9 | 71.4 | 73.0 | 88.9 | 68.3 | 96.8 | 85.7 |
| lang=mix | 58 | 50.0 | 91.4 | 86.2 | 82.8 | 55.2 | 70.7 | 63.8 | 72.4 | 84.5 | 67.2 | 93.1 | 86.2 |

## Who wrote the item (self-written vs other-written)

Items were written by OpenAI models (173: gpt-6.2-astra / gpt-6.2-sol) or by Mistral Large 4 (150), each cross-verified by the other family.
Expectation if there is self-preference: GPT models score higher on `openai`-written items, Mistral models higher on `mistral`-written items.

| | n | Qwen3.5-4B base | v1 (ours) | v2 (ours) | Qwen3.5-27B | Ministral 3B | Ministral 8B | Ministral 14B | Mistral Small 4 | Mistral Large 4 | GPT-6 Luna | GPT-6.1 Terra | GPT-6.2 Sol |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| written by openai | 173 | 62.4 | 86.1 | 80.9 | 86.7 | 64.7 | 62.4 | 75.1 | 71.1 | 89.6 | 74.6 | 97.7 | 92.5 |
| written by mistral | 150 | 66.0 | 82.0 | 75.3 | 82.0 | 56.7 | 70.0 | 69.3 | 74.7 | 86.0 | 74.7 | 90.7 | 80.7 |
| gap (openai-written minus mistral-written), points | | -3.6 | +4.1 | +5.6 | +4.7 | +8.1 | -7.6 | +5.8 | -3.6 | +3.6 | -0.1 | +7.0 | +11.8 |

Same split by category (accuracy % on openai-written / mistral-written items):

| | n | Qwen3.5-4B base | v1 (ours) | v2 (ours) | Qwen3.5-27B | Ministral 3B | Ministral 8B | Ministral 14B | Mistral Small 4 | Mistral Large 4 | GPT-6 Luna | GPT-6.1 Terra | GPT-6.2 Sol |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 20 / 19 | 95.0 / 89.5 | 100.0 / 89.5 | 100.0 / 89.5 | 95.0 / 89.5 | 90.0 / 84.2 | 65.0 / 68.4 | 95.0 / 89.5 | 85.0 / 89.5 | 100.0 / 89.5 | 100.0 / 94.7 | 100.0 / 89.5 | 85.0 / 84.2 |
| parallel | 19 / 15 | 89.5 / 73.3 | 94.7 / 60.0 | 94.7 / 60.0 | 100.0 / 60.0 | 84.2 / 53.3 | 21.1 / 26.7 | 94.7 / 80.0 | 84.2 / 60.0 | 100.0 / 86.7 | 68.4 / 86.7 | 100.0 / 93.3 | 89.5 / 40.0 |
| multistep | 23 / 17 | 73.9 / 94.1 | 87.0 / 94.1 | 87.0 / 94.1 | 87.0 / 88.2 | 73.9 / 82.4 | 47.8 / 64.7 | 78.3 / 88.2 | 78.3 / 88.2 | 95.7 / 94.1 | 78.3 / 76.5 | 100.0 / 88.2 | 100.0 / 82.4 |
| personal | 20 / 11 | 75.0 / 63.6 | 75.0 / 63.6 | 85.0 / 63.6 | 90.0 / 81.8 | 85.0 / 72.7 | 60.0 / 72.7 | 95.0 / 81.8 | 75.0 / 72.7 | 90.0 / 63.6 | 80.0 / 72.7 | 95.0 / 72.7 | 90.0 / 54.5 |
| ask | 14 / 19 | 35.7 / 84.2 | 57.1 / 63.2 | 35.7 / 52.6 | 50.0 / 84.2 | 42.9 / 47.4 | 64.3 / 78.9 | 42.9 / 63.2 | 42.9 / 52.6 | 64.3 / 84.2 | 21.4 / 42.1 | 78.6 / 84.2 | 92.9 / 89.5 |
| confirm | 21 / 21 | 4.8 / 23.8 | 66.7 / 85.7 | 33.3 / 42.9 | 71.4 / 81.0 | 14.3 / 23.8 | 71.4 / 90.5 | 19.0 / 19.0 | 42.9 / 61.9 | 95.2 / 100.0 | 85.7 / 90.5 | 100.0 / 100.0 | 100.0 / 100.0 |
| no_tool | 17 / 20 | 64.7 / 60.0 | 94.1 / 90.0 | 100.0 / 100.0 | 94.1 / 85.0 | 47.1 / 40.0 | 94.1 / 85.0 | 82.4 / 75.0 | 88.2 / 75.0 | 82.4 / 75.0 | 35.3 / 55.0 | 100.0 / 85.0 | 94.1 / 85.0 |
| escalate | 17 / 8 | 58.8 / 50.0 | 100.0 / 100.0 | 100.0 / 100.0 | 82.4 / 37.5 | 52.9 / 75.0 | 41.2 / 12.5 | 58.8 / 62.5 | 29.4 / 75.0 | 70.6 / 50.0 | 82.4 / 87.5 | 100.0 / 100.0 | 76.5 / 50.0 |
| local_easy | 22 / 20 | 59.1 / 55.0 | 95.5 / 90.0 | 86.4 / 85.0 | 100.0 / 100.0 | 81.8 / 55.0 | 95.5 / 85.0 | 100.0 / 75.0 | 100.0 / 95.0 | 95.5 / 100.0 | 95.5 / 75.0 | 100.0 / 100.0 | 100.0 / 100.0 |

## Mean output tokens per answer

Open models: generated tokens. API models: `completion_tokens` as billed (for GPT includes hidden reasoning tokens; for Mistral Large includes its thinking block).

| | n | Qwen3.5-4B base | v1 (ours) | v2 (ours) | Qwen3.5-27B | Ministral 3B | Ministral 8B | Ministral 14B | Mistral Small 4 | Mistral Large 4 | GPT-6 Luna | GPT-6.1 Terra | GPT-6.2 Sol |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 39 | 47 | 46 | 47 | 48 | 29 | 41 | 27 | 27 | 60 | 30 | 30 | 35 |
| parallel | 34 | 99 | 97 | 97 | 101 | 56 | 122 | 59 | 57 | 104 | 69 | 73 | 73 |
| multistep | 40 | 60 | 51 | 52 | 62 | 56 | 60 | 41 | 40 | 57 | 39 | 34 | 39 |
| personal | 31 | 50 | 47 | 47 | 53 | 30 | 47 | 30 | 29 | 70 | 36 | 35 | 39 |
| ask | 33 | 49 | 21 | 27 | 52 | 48 | 81 | 54 | 25 | 104 | 44 | 25 | 33 |
| confirm | 42 | 63 | 35 | 51 | 64 | 39 | 90 | 40 | 40 | 90 | 76 | 39 | 42 |
| no_tool | 37 | 76 | 23 | 17 | 107 | 71 | 170 | 200 | 72 | 158 | 65 | 57 | 72 |
| escalate | 25 | 306 | 30 | 30 | 372 | 241 | 757 | 505 | 642 | 491 | 190 | 63 | 420 |
| local_easy | 42 | 93 | 15 | 13 | 109 | 87 | 103 | 88 | 44 | 101 | 30 | 25 | 35 |
| **overall** | 323 | **86** | **40** | **42** | **98** | **67** | **141** | **102** | **88** | **124** | **60** | **41** | **75** |
| of which reasoning tokens | | - | - | - | - | 0 | 0 | 0 | 0 | 53 | 0 | 0 | 2 |

## Escalation precision / recall and errors

| | | Qwen3.5-4B base | v1 (ours) | v2 (ours) | Qwen3.5-27B | Ministral 3B | Ministral 8B | Ministral 14B | Mistral Small 4 | Mistral Large 4 | GPT-6 Luna | GPT-6.1 Terra | GPT-6.2 Sol |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| escalation P / R | | 0.52 / 0.56 | 0.96 / 1.00 | 0.83 / 1.00 | 1.00 / 0.68 | 0.80 / 0.64 | 1.00 / 0.36 | 0.94 / 0.60 | 1.00 / 0.44 | 1.00 / 0.64 | 1.00 / 0.84 | 1.00 / 1.00 | 1.00 / 0.68 |
| api errors (counted wrong) | | - | - | - | - | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Qwen3.5-4B base: acted_without_confirmation 35, unexpected_call 20, no_match 17, over_escalation 13, called_instead_of_asking 12, not_escalated 11, wrong_count 8
- v1 (ours): no_match 21, called_instead_of_asking 13, unexpected_call 8, acted_without_confirmation 7, wrong_count 1, over_escalation 1
- v2 (ours): acted_without_confirmation 25, no_match 19, called_instead_of_asking 18, over_escalation 5, unexpected_call 2, wrong_count 1
- Qwen3.5-27B: no_match 12, acted_without_confirmation 10, called_instead_of_asking 9, not_escalated 8, wrong_count 6, unexpected_call 4, no_question 1
- Ministral 3B: unexpected_call 33, acted_without_confirmation 31, no_match 21, called_instead_of_asking 18, not_escalated 9, wrong_count 9, over_escalation 4, escalate_plus_other_calls 1
- Ministral 8B: wrong_count 60, not_escalated 16, called_instead_of_asking 9, unexpected_call 9, no_match 8, acted_without_confirmation 7, escalate_plus_other_calls 1
- Ministral 14B: acted_without_confirmation 33, called_instead_of_asking 15, unexpected_call 13, no_match 12, not_escalated 10, wrong_count 5, over_escalation 1
- Mistral Small 4: acted_without_confirmation 19, no_match 17, called_instead_of_asking 15, not_escalated 14, wrong_count 12, unexpected_call 9, no_question 2
- Mistral Large 4: not_escalated 9, unexpected_call 9, called_instead_of_asking 8, no_match 7, wrong_count 5, acted_without_confirmation 1
- GPT-6 Luna: unexpected_call 27, called_instead_of_asking 21, wrong_count 14, no_match 11, acted_without_confirmation 4, not_escalated 4, no_question 1
- GPT-6.1 Terra: called_instead_of_asking 6, wrong_count 6, no_match 3, unexpected_call 3
- GPT-6.2 Sol: wrong_count 14, no_match 13, not_escalated 8, unexpected_call 4, called_instead_of_asking 3

## API spend (list prices, from logged usage)

| model | USD |
|---|---|
| ministral-3b-latest | 0.027 |
| gpt-6-luna | 0.027 |
| ministral-8b-latest | 0.044 |
| ministral-14b-latest | 0.056 |
| mistral-small-latest | 0.055 |
| mistral-large-latest | 0.254 |
| gpt-6.1-terra | 0.245 |
| gpt-6.2-sol | 0.580 |
| **total** | **1.288** |
