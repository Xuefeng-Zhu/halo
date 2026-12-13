# BFCL v4 AST (non-live): Mistral API models and GPT-6.2 Sol / GPT-6 Luna / GPT-6.1 Terra

Offline comparison against the same 1,390-item BFCL AST subset, prompts, and official `bfcl-eval` checker used for our Qwen3.5 / Gemma runs (`projects/ft-hf-efficient/eval_tools_modal.py`). String parameters stay strings (the schema-typed parser). Greedy decoding where the API allows it (`temperature=0`). `max_tokens=1024`.

**Not run on the OOD set** (Mistral Large 4 generated half of those items). OpenAI / Mistral outputs here are **evaluation only** and must not be used as training data.

Script: [`../eval_bfcl_mistral.py`](../eval_bfcl_mistral.py). Raw generations and per-run metrics: [`bfcl_mistral_runs/`](bfcl_mistral_runs/) and [`bfcl_gpt_runs/`](bfcl_gpt_runs/).

## Modes

| mode | how tools are given | how calls are parsed |
|---|---|---|
| **text** | Tools are written into the prompt; the model must emit the same `<tool_call>` XML our open models produce via their chat template. This is the apples-to-apples comparison. | Same `parse_qwen_tool_calls` (schema-typed), with a fallback for `[TOOL_CALLS]` / JSON only when XML is absent. |
| **native** | Tools are passed to the API (`tools` on Mistral chat completions; OpenAI GPT-6.2 Sol **requires** the Responses API for function tools). `tool_choice=auto`, parallel tool calls on. | Structured `tool_calls` / Responses `function_call` items, converted to the same `[{name: args}, …]` AST. |

## Compact comparison

Accuracy % and mean output tokens (API `completion_tokens` / `output_tokens`, including reasoning when the model cannot turn it off). Spend is actual API usage at list prices, not a quote.

| model | mode | overall | parallel | irrelevance | mean tok | spend |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B base | chat-template (vLLM) | 84.75 | 74.50 | 91.67 | 119.7 | — |
| Qwen3.5-4B SFT **v1** | chat-template (vLLM) | 90.36 | 93.00 | 84.58 | 79.6 | — |
| Qwen3.5-4B SFT **v2** | chat-template (vLLM) | **91.58** | **93.50** | 91.25 | 78.1 | — |
| Qwen3.5-27B | chat-template (vLLM) | 90.65 | 92.50 | 89.58 | 107.3 | — |
| Qwen3.5-9B | chat-template (vLLM) | 87.34 | 87.00 | 85.42 | 109.9 | — |
| Gemma-4-E4B-it | chat-template (vLLM) | 87.19 | 89.00 | 90.00 | 83.3 | — |
| Mistral Large 4 (`mistral-large-latest`) | text XML | 86.04 | 89.00 | 81.25 | 151.7 | $0.95 |
| Mistral Large 4 | native FC | 85.83 | 90.50 | 81.67 | 139.8 | $0.73 |
| Mistral Small 4 (`mistral-small-latest`) | text XML | 88.49 | 91.50 | 82.92 | 80.2 | $0.14 |
| Mistral Small 4 | native FC | **89.06** | 92.50 | 86.25 | 71.9 | $0.12 |
| Ministral 3 14B (`ministral-14b-latest`) | text XML | 81.37 | 85.50 | 82.92 | 97.5 | $0.12 |
| Ministral 3 14B | native FC | 86.91 | 89.00 | 90.83 | 77.2 | $0.10 |
| Ministral 3 8B (`ministral-8b-latest`) | text XML | 80.72 | 84.50 | 85.42 | 114.4 | $0.09 |
| Ministral 3 8B | native FC | 86.40 | 88.00 | 88.33 | 74.8 | $0.08 |
| Ministral 3 3B (`ministral-3b-latest`) | text XML | 73.96 | 80.50 | 75.42 | 101.4 | $0.06 |
| Ministral 3 3B | native FC | 83.74 | 88.50 | 85.00 | 73.6 | $0.05 |
| GPT-6.2 Sol (`gpt-6.2-sol`) | text XML | 69.64 | 63.50 | 95.42 | 83.1 | $2.60 |
| GPT-6.2 Sol | native FC (Responses API) | 73.88 | 78.00 | 87.50 | 65.0 | $1.62 |
| GPT-6 Luna (`gpt-6-luna`) | text XML | 22.66 | 1.50 | 100.00 | 56.1 | $0.11 |
| GPT-6 Luna | native FC (Responses API) | 75.04 | 86.50 | 40.83 | 56.5 | $0.07 |
| GPT-6.1 Terra (`gpt-6.1-terra`) | text XML | 81.01 | 85.00 | 93.75 | 72.0 | $1.21 |
| GPT-6.1 Terra | native FC (Responses API) | 82.81 | 88.50 | 85.42 | 57.6 | $0.74 |

**Spend totals:** Mistral API **$2.44**; OpenAI GPT-6.2 Sol **$4.24** (earlier cap $5); GPT-6 Luna + GPT-6.1 Terra **$2.14** (pilot of 35 items/mode then the rest; cap $5). There are **no** `gpt-6.2-luna` or `gpt-6.2-terra` IDs on the key (those names 404). The current IDs are `gpt-6-luna` and `gpt-6.1-terra`. List prices per million input/output tokens: Sol $2 / $10, Terra $1 / $5, Luna $0.10 / $0.50 ([OpenAI pricing](https://developers.openai.com/api/docs/pricing) and [changelog](https://developers.openai.com/api/docs/changelog), 2026). Mistral list prices are from [docs.mistral.ai/inference/pricing](https://docs.mistral.ai/inference/pricing) on 2026-12-01 (Large 4 $0.70 / $2.10; Small 4 $0.15 / $0.60; Ministral 14B/8B/3B $0.20 / $0.15 / $0.10).

## Full category table

Accuracy % (mean output tokens in parentheses). All runs are 1,390 items unless noted.

| model | mode | overall | simple_python | simple_java | simple_javascript | multiple | parallel | parallel_multiple | irrelevance | mean tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B base | vLLM | 84.75 | 89.00 (63) | 62.00 (62) | 56.00 (70) | 93.50 (58) | 74.50 (190) | 88.00 (167) | 91.67 (202) | 119.7 |
| Qwen3.5-4B SFT v1 | vLLM | 90.36 | 96.50 (55) | 66.00 (58) | 78.00 (56) | 96.50 (53) | 93.00 (147) | 91.50 (161) | 84.58 (33) | 79.6 |
| Qwen3.5-4B SFT v2 | vLLM | **91.58** | 96.00 (55) | 66.00 (59) | 80.00 (55) | 96.50 (54) | 93.50 (147) | 92.00 (160) | 91.25 (25) | 78.1 |
| Qwen3.5-27B | vLLM | 90.65 | 96.75 (56) | 66.00 (72) | 72.00 (64) | 94.00 (56) | 92.50 (158) | 91.50 (163) | 89.58 (172) | 107.3 |
| Qwen3.5-9B | vLLM | 87.34 | 93.50 (57) | 64.00 (82) | 62.00 (67) | 93.50 (55) | 87.00 (154) | 89.50 (166) | 85.42 (181) | 109.9 |
| Gemma-4-E4B-it | vLLM | 87.19 | 91.75 (33) | 57.00 (54) | 64.00 (73) | 93.50 (32) | 89.00 (83) | 87.50 (94) | 90.00 (216) | 83.3 |
| Mistral Large 4 | text | 86.04 | 93.50 (109) | 62.00 (133) | 70.00 (142) | 92.00 (110) | 89.00 (181) | 84.00 (211) | 81.25 (193) | 151.7 |
| Mistral Large 4 | native | 85.83 | 94.25 (96) | 59.00 (129) | 48.00 (136) | 91.50 (98) | 90.50 (165) | 86.50 (190) | 81.67 (192) | 139.8 |
| Mistral Small 4 | text | 88.49 | 96.00 (46) | 64.00 (59) | 76.00 (52) | 94.00 (41) | 91.50 (104) | 87.00 (103) | 82.92 (147) | 80.2 |
| Mistral Small 4 | native | **89.06** | 94.75 (31) | 64.00 (36) | 72.00 (34) | 92.50 (31) | 92.50 (83) | 91.00 (89) | 86.25 (174) | 71.9 |
| Ministral 3 14B | text | 81.37 | 86.00 (55) | 57.00 (67) | 56.00 (68) | 86.00 (53) | 85.50 (131) | 80.00 (134) | 82.92 (166) | 97.5 |
| Ministral 3 14B | native | 86.91 | 92.75 (33) | 53.00 (52) | 48.00 (51) | 94.00 (32) | 89.00 (86) | 88.00 (90) | 90.83 (187) | 77.2 |
| Ministral 3 8B | text | 80.72 | 87.75 (55) | 47.00 (92) | 40.00 (99) | 87.50 (56) | 84.50 (138) | 77.50 (157) | 85.42 (221) | 114.4 |
| Ministral 3 8B | native | 86.40 | 92.00 (33) | 57.00 (42) | 60.00 (52) | 92.00 (34) | 88.00 (82) | 87.00 (93) | 88.33 (177) | 74.8 |
| Ministral 3 3B | text | 73.96 | 83.25 (53) | 37.00 (81) | 28.00 (95) | 80.50 (55) | 80.50 (132) | 70.50 (150) | 75.42 (165) | 101.4 |
| Ministral 3 3B | native | 83.74 | 90.25 (32) | 56.00 (52) | 30.00 (54) | 92.50 (31) | 88.50 (81) | 83.00 (88) | 85.00 (173) | 73.6 |
| GPT-6.2 Sol | text | 69.64 | 67.25 (57) | 52.00 (66) | 56.00 (58) | 66.50 (55) | 63.50 (122) | 65.00 (133) | 95.42 (90) | 83.1 |
| GPT-6.2 Sol | native | 73.88 | 75.00 (37) | 60.00 (41) | 44.00 (54) | 77.00 (34) | 78.00 (94) | 62.50 (99) | 87.50 (97) | 65.0 |
| GPT-6 Luna | text | 22.66 | 2.75 (45) | 32.00 (50) | 26.00 (44) | 5.50 (38) | 1.50 (75) | 2.50 (70) | 100.00 (67) | 56.1 |
| GPT-6 Luna | native | 75.04 | 88.25 (34) | 63.00 (38) | 74.00 (36) | 90.00 (33) | 86.50 (93) | 69.50 (104) | 40.83 (56) | 56.5 |
| GPT-6.1 Terra | text | 81.01 | 81.00 (50) | 61.00 (57) | 68.00 (50) | 81.50 (51) | 85.00 (116) | 74.50 (125) | 93.75 (56) | 72.0 |
| GPT-6.1 Terra | native | 82.81 | 88.00 (34) | 68.00 (38) | 74.00 (36) | 86.50 (34) | 88.50 (95) | 69.50 (101) | 85.42 (61) | 57.6 |

## What this shows

- **Our SFT v2 (91.58) still leads** this subset, ahead of 27B (90.65) and of every API model we scored. v1 (90.36) also beats all of them.
- **Best Mistral result is Small 4 with native function calling (89.06)** — close to v1, behind v2 and 27B. In the apples-to-apples **text XML** mode it scores 88.49. Small 4 beat Large 4 on this set (86.04 text / 85.83 native).
- **Native FC helps the on-device Ministral 3 models a lot**, and is the fairer number if the question is “what can this model do with its own tool interface”: 14B 81.37 → 86.91, 8B 80.72 → 86.40, 3B 73.96 → 83.74. The 3B native score (83.74) is just under our untuned 4B base (84.75).
- **Large 4 is not a strong irrelevance model here** (~81%). It also cannot disable reasoning; `reasoning_effort=low` still adds ~78 reasoning tokens per item, which is why its mean tok is 140–152 while the visible answer is only ~62–74 tokens (similar to v2).
- **GPT-6.2 Sol is weak on this AST subset**, even with native function calling (73.88 overall, 78.00 parallel). Text XML is worse (69.64): 447 / 1,390 items emitted no parseable tool call, which inflates irrelevance (95.42) and depresses every call category. Two caveats: the API **rejects `temperature=0`** (only the default 1 is allowed, so this is not a greedy run), and reasoning cannot be set to `none` (we used `low`; almost no reasoning tokens were billed). These numbers are still a valid “can we use this API as a teacher / ceiling on BFCL AST?” check — on this harness, no.
- **GPT-6.1 Terra is the strongest of the three GPT models here** (82.81 native / 81.01 text, parallel 88.50 native) but still well behind v2 (91.58) and Mistral Small 4 (89.06). Luna and Terra accept `temperature=0` and `reasoning_effort=none`.
- **GPT-6 Luna’s text XML score (22.66) is not a fair measure of the model:** 1,286 / 1,390 items emitted no parseable tool call (irrelevance 100%). Its native score is 75.04, with strong simple_python / multiple / parallel (88.25 / 90.00 / 86.50) but a collapse on irrelevance (40.83) — it over-calls.

## Sol’s parallel score is a model issue, not a harness bug

We re-read Sol’s saved `parallel` and `parallel_multiple` generations (text and native) and compared misses to official gold. **No parser fix was needed; Sol was not rescored.**

- In **text** mode, 55 of 73 `parallel` misses have **zero** parsed calls. None of those 55 contain `<tool_call>`, `<function=`, `[TOOL_CALLS]`, or JSON `name`/`arguments`. The model wrote prose answers (confidence intervals, ROI, physics) instead of calling tools. There were no “extra `<function=` tags that we dropped” cases among the one-call misses.
- In **native** mode, structured `function_call` items are captured (175 / 200 `parallel_multiple` items have two or more calls). The 7 zero-call `parallel` misses are also prose (past dates, missing addresses, schema complaints). One-call misses are real under-calling against gold: e.g. `parallel_9` gold is two `find_movie_showing` calls (one per movie); Sol issued a single call with `movie: ["Tenet", "No Time To Die"]`. Other one-call misses omit a second required tool or a second argument set (circumference of four radii, travel times to three stars, etc.). Multi-call misses are `wrong_count` / `cannot_find_match` on arguments, not dropped calls.
- So Sol’s 78.00 native / 63.50 text parallel scores stand. Terra native parallel is 88.50 on the same harness.

## Method notes

- Dataset: official BFCL v4 categories `simple_python` (400), `simple_java` (100), `simple_javascript` (50), `multiple` (200), `parallel` (200), `parallel_multiple` (200), `irrelevance` (240). Prompts use `load_dataset_entry` with language-specific type hints, same as `eval_tools_modal.generate`. Scoring uses the official AST checker and irrelevance rule, with dummy model id `gpt-4o-2024-11-20-FC` so `underscore_to_dot=True`.
- Mistral Small 4, GPT-6 Luna, and GPT-6.1 Terra were run with `reasoning_effort=none` and `temperature=0`. Ministral 3 models are not reasoning models. Large 4 and GPT-6.2 Sol only accept a minimum of `reasoning_effort=low`. Sol also rejects `temperature=0`.
- Native Mistral requests sanitize BFCL `float` (and similar) types to JSON Schema `number`. One `parallel_multiple` item was originally rejected by the API for an unsanitized `float` schema and was retried after the fix; every reported row above is a complete 1,390-item run.
- OpenAI native calls go to `POST /v1/responses`. Chat Completions rejects function tools on GPT-6.2 Sol unless `reasoning_effort=none`, which that model also rejects. Luna and Terra native FC also used the Responses API for consistency.
- Keys are read from `MISTRAL_API_KEY` / `OPENAI_API_KEY` and are never printed.

## Reproduce

```bash
# Mistral (text + native). Requires MISTRAL_API_KEY.
python eval_bfcl_mistral.py --provider mistral \
  --models mistral-large-latest,mistral-small-latest,ministral-14b-latest,ministral-8b-latest,ministral-3b-latest \
  --modes text,native --out-dir results/bfcl_mistral_runs --budget 4.75

# GPT models. Requires OPENAI_API_KEY. Outputs are test-only; do not train on them.
# There is no gpt-6.2-luna or gpt-6.2-terra; use gpt-6-luna and gpt-6.1-terra.
python eval_bfcl_mistral.py --provider openai \
  --models gpt-6.2-sol,gpt-6-luna,gpt-6.1-terra \
  --modes text,native --out-dir results/bfcl_gpt_runs --budget 5.00

# Rescore saved generations with the official checker (no API calls).
python eval_bfcl_mistral.py --score-only --provider mistral \
  --models mistral-large-latest,mistral-small-latest,ministral-14b-latest,ministral-8b-latest,ministral-3b-latest \
  --modes text,native --out-dir results/bfcl_mistral_runs
```
