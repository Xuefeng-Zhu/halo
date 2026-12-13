## Accuracy (%), BFCL v4 multi-turn, official checker, 200 items per category

| model | base | miss_param | miss_func | long_context | overall | ctx overflow | 200-item subset |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B base (bf16) | 58.5 | 38.5 | 17.0 | 33.0 | 36.8 | 42 | 32.5 (n=200) |
| SFT v2 (bf16) | 44.0 | 26.0 | 12.0 | 25.0 | 26.8 | 33 | 27.5 (n=200) |
| SFT v3 (bf16) | 38.5 | 25.0 | 12.5 | 23.5 | 24.9 | 28 | 27.5 (n=200) |
| Qwen3.5-27B (bf16) | 74.0 | 51.0 | 48.0 | 47.0 | 55.0 | 43 | 50.5 (n=200) |
| mistral-small-latest (API) | 57.5 | 35.0 | 25.0 | 50.5 | 42.0 | 0 | 44.5 (n=200) |
| gpt-6.1-terra (API, effort none) | 49.0 | 40.5 | 50.0 | 41.5 | 45.2 | 0 | 44.0 (n=200) |

## Behaviour (all 800)

| model | out tok/step | out tok/entry | steps/entry | steps/turn | force-quit | ctx overflow | truncated steps | wall (min) | spend ($) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B base (bf16) | 87.9 | 1080 | 12.29 | 3.11 | 79 | 42 | 20 | 11.1 | 0.73 |
| SFT v2 (bf16) | 49.6 | 529 | 10.67 | 2.70 | 73 | 33 | 25 | 6.7 | 0.44 |
| SFT v3 (bf16) | 49.1 | 525 | 10.68 | 2.68 | 69 | 28 | 29 | 7.3 | 0.48 |
| Qwen3.5-27B (bf16) | 93.8 | 1097 | 11.69 | 2.91 | 52 | 43 | 17 | 72.4 | 4.77 |
| mistral-small-latest (API) | 73.2 | 904 | 12.35 | 2.99 | 16 | 0 | 17 | 132.3 | 2.18 |
| gpt-6.1-terra (API, effort none) | 38.4 | 405 | 10.53 | 2.53 | 0 | 0 | 4 | 43.8 | 9.70 |

## Failure types (count of failed entries)

- **Qwen3.5-4B base (bf16)**: instance_state_mismatch 214, empty_turn_model_response 160, execution_response_mismatch 53, force_terminated:overflow 42, force_terminated 37
- **SFT v2 (bf16)**: instance_state_mismatch 241, empty_turn_model_response 140, execution_response_mismatch 132, force_terminated 40, force_terminated:overflow 33
- **SFT v3 (bf16)**: instance_state_mismatch 261, execution_response_mismatch 148, empty_turn_model_response 123, force_terminated 41, force_terminated:overflow 28
- **Qwen3.5-27B (bf16)**: instance_state_mismatch 177, empty_turn_model_response 87, execution_response_mismatch 44, force_terminated:overflow 43, force_terminated 9
- **mistral-small-latest (API)**: instance_state_mismatch 244, empty_turn_model_response 103, execution_response_mismatch 101, force_terminated 16
- **gpt-6.1-terra (API, effort none)**: instance_state_mismatch 290, empty_turn_model_response 83, execution_response_mismatch 65
