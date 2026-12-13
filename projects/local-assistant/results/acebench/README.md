# ACEBench (zh + en), non-agent categories

EVAL ONLY. ACEBench data and every API-model output here are test-only; none of it may enter training data (SFT, GRPO, filters used to build training sets).

Three Qwen3.5-4B Q4_K_M GGUFs (`base-4b`, `sft-v2`, `sft-v3`) were run on AWS SageMaker (A10G) with llama.cpp `llama-server`, plus 6 API models run from the box on the same items, prompts and grader. All scores are percent, graded by ACEBench's own `eval_main.py` (unchanged, repo commit `56dd66c`).

## Summary

| model | zh normal | zh special | zh overall | en normal | en special | en overall | zh+en overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| base-4b (Q4) | 74.2 | 38.7 | 62.9 | 74.4 | 26.7 | 59.3 | 61.1 |
| sft-v2 (Q4) | 73.4 | 55.3 | 67.7 | 78.9 | 57.3 | 72.1 | 69.9 |
| sft-v3 (Q4) | 67.8 | 56.7 | 64.3 | 71.4 | 52.7 | 65.5 | 64.9 |
| GPT-6.1 Terra (API) | 85.1 | 84.0 | 84.7 | 80.0 | 86.0 | 81.9 | 83.3 |
| GPT-6 Luna (API) | 85.3 | 86.0 | 85.5 | 79.2 | 89.3 | 82.4 | 83.9 |
| Mistral Small (API) | 81.4 | 76.0 | 79.7 | 76.6 | 68.7 | 74.1 | 76.9 |
| Mistral Large (API) | 87.6 | 86.0 | 87.1 | 82.0 | 88.0 | 83.9 | 85.5 |
| GLM-5.3 Flash (API) | 88.4 | 83.3 | 86.8 | 84.2 | 82.7 | 83.7 | 85.2 |
| GLM-5.3 (API) | 87.4 | 80.7 | 85.3 | 83.8 | 86.0 | 84.5 | 84.9 |
| DeepSeek V4.1 Flash (API) | 86.7 | 79.3 | 84.3 | 83.0 | 88.0 | 84.6 | 84.5 |

## zh

| category (n) | base-4b (Q4) | sft-v2 (Q4) | sft-v3 (Q4) | GPT-6.1 Terra (API) | GPT-6 Luna (API) | Mistral Small (API) | Mistral Large (API) | GLM-5.3 Flash (API) | GLM-5.3 (API) | DeepSeek V4.1 Flash (API) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| normal_single_turn_single_function (100) | 67.0 | 66.0 | 61.0 | 85.0 | 80.0 | 83.0 | 88.0 | 84.0 | 85.0 | 80.0 |
| normal_single_turn_parallel_function (100) | 47.0 | 49.0 | 35.0 | 92.0 | 93.0 | 74.0 | 93.0 | 95.0 | 94.0 | 86.0 |
| normal_multi_turn_user_adjust (116) | 70.0 | 58.0 | 60.0 | 70.0 | 66.0 | 64.0 | 78.0 | 86.0 | 68.0 | 80.0 |
| normal_multi_turn_user_switch (101) | 62.0 | 56.0 | 50.0 | 76.0 | 70.0 | 70.0 | 78.0 | 82.0 | 84.0 | 76.0 |
| normal_similar_api (50) | 82.0 | 76.0 | 68.0 | 84.0 | 78.0 | 80.0 | 84.0 | 80.0 | 84.0 | 78.0 |
| normal_preference (50) | 76.0 | 74.0 | 76.0 | 66.0 | 84.0 | 84.0 | 80.0 | 88.0 | 86.0 | 86.0 |
| normal_atom_bool (50) | 78.0 | 88.0 | 74.0 | 90.0 | 92.0 | 82.0 | 90.0 | 92.0 | 90.0 | 88.0 |
| normal_atom_enum (50) | 82.0 | 86.0 | 90.0 | 94.0 | 98.0 | 86.0 | 96.0 | 88.0 | 94.0 | 90.0 |
| normal_atom_number (50) | 90.0 | 100.0 | 90.0 | 88.0 | 92.0 | 90.0 | 92.0 | 94.0 | 88.0 | 92.0 |
| normal_atom_list (50) | 82.0 | 82.0 | 74.0 | 94.0 | 96.0 | 94.0 | 92.0 | 98.0 | 94.0 | 96.0 |
| normal_atom_object_deep (50) | 72.0 | 72.0 | 68.0 | 90.0 | 84.0 | 86.0 | 88.0 | 86.0 | 88.0 | 92.0 |
| normal_atom_object_short (50) | 82.0 | 74.0 | 68.0 | 92.0 | 90.0 | 84.0 | 92.0 | 88.0 | 94.0 | 96.0 |
| special_incomplete (50) | 36.0 | 54.0 | 54.0 | 58.0 | 66.0 | 52.0 | 70.0 | 54.0 | 46.0 | 58.0 |
| special_error_param (50) | 18.0 | 14.0 | 18.0 | 94.0 | 92.0 | 78.0 | 88.0 | 96.0 | 98.0 | 80.0 |
| special_irrelevant (50) | 62.0 | 98.0 | 98.0 | 100.0 | 100.0 | 98.0 | 100.0 | 100.0 | 98.0 | 100.0 |
| **normal** (mean of 12) | **74.2** | **73.4** | **67.8** | **85.1** | **85.3** | **81.4** | **87.6** | **88.4** | **87.4** | **86.7** |
| **special** (mean of 3) | **38.7** | **55.3** | **56.7** | **84.0** | **86.0** | **76.0** | **86.0** | **83.3** | **80.7** | **79.3** |
| **overall, non-agent** | **62.9** | **67.7** | **64.3** | **84.7** | **85.5** | **79.7** | **87.1** | **86.8** | **85.3** | **84.3** |

## en

| category (n) | base-4b (Q4) | sft-v2 (Q4) | sft-v3 (Q4) | GPT-6.1 Terra (API) | GPT-6 Luna (API) | Mistral Small (API) | Mistral Large (API) | GLM-5.3 Flash (API) | GLM-5.3 (API) | DeepSeek V4.1 Flash (API) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| normal_single_turn_single_function (100) | 70.0 | 79.0 | 72.0 | 84.0 | 82.0 | 78.0 | 90.0 | 89.0 | 91.0 | 86.0 |
| normal_single_turn_parallel_function (100) | 61.0 | 68.0 | 61.0 | 84.0 | 79.0 | 79.0 | 80.0 | 82.0 | 85.0 | 82.0 |
| normal_multi_turn_user_adjust (123) | 50.0 | 54.0 | 52.0 | 52.0 | 50.0 | 56.0 | 56.0 | 58.0 | 58.0 | 60.0 |
| normal_multi_turn_user_switch (100) | 58.0 | 62.0 | 48.0 | 58.0 | 58.0 | 52.0 | 66.0 | 70.0 | 70.0 | 68.0 |
| normal_similar_api (50) | 76.0 | 80.0 | 76.0 | 76.0 | 70.0 | 74.0 | 78.0 | 80.0 | 78.0 | 74.0 |
| normal_preference (50) | 70.0 | 62.0 | 62.0 | 58.0 | 64.0 | 62.0 | 66.0 | 68.0 | 68.0 | 64.0 |
| normal_atom_bool (50) | 82.0 | 92.0 | 74.0 | 90.0 | 92.0 | 84.0 | 90.0 | 96.0 | 92.0 | 94.0 |
| normal_atom_enum (50) | 94.0 | 96.0 | 90.0 | 98.0 | 98.0 | 90.0 | 96.0 | 94.0 | 96.0 | 100.0 |
| normal_atom_number (50) | 92.0 | 96.0 | 94.0 | 90.0 | 92.0 | 90.0 | 96.0 | 96.0 | 94.0 | 98.0 |
| normal_atom_list (50) | 88.0 | 94.0 | 92.0 | 92.0 | 88.0 | 90.0 | 92.0 | 90.0 | 90.0 | 86.0 |
| normal_atom_object_deep (50) | 72.0 | 76.0 | 62.0 | 80.0 | 84.0 | 76.0 | 78.0 | 90.0 | 86.0 | 90.0 |
| normal_atom_object_short (50) | 80.0 | 88.0 | 74.0 | 98.0 | 94.0 | 88.0 | 96.0 | 98.0 | 98.0 | 94.0 |
| special_incomplete (50) | 8.0 | 66.0 | 50.0 | 82.0 | 78.0 | 40.0 | 84.0 | 68.0 | 78.0 | 74.0 |
| special_error_param (50) | 8.0 | 12.0 | 12.0 | 82.0 | 94.0 | 70.0 | 86.0 | 86.0 | 88.0 | 96.0 |
| special_irrelevant (50) | 64.0 | 94.0 | 96.0 | 94.0 | 96.0 | 96.0 | 94.0 | 94.0 | 92.0 | 94.0 |
| **normal** (mean of 12) | **74.4** | **78.9** | **71.4** | **80.0** | **79.2** | **76.6** | **82.0** | **84.2** | **83.8** | **83.0** |
| **special** (mean of 3) | **26.7** | **57.3** | **52.7** | **86.0** | **89.3** | **68.7** | **88.0** | **82.7** | **86.0** | **88.0** |
| **overall, non-agent** | **59.3** | **72.1** | **65.5** | **81.9** | **82.4** | **74.1** | **83.9** | **83.7** | **84.5** | **84.6** |

## Special-category output kinds (counts out of 50)

| model | lang | special_irrelevant: refuse / other | special_incomplete: ask-missing / call / other | special_error_param: flag-incorrect / ask-missing / call / other |
|---|---|---|---|---|
| base-4b (Q4) | zh | 31 / 19 | 26 / 5 / 19 | 9 / 20 / 6 / 15 |
| base-4b (Q4) | en | 32 / 18 | 9 / 13 / 28 | 5 / 17 / 9 / 19 |
| sft-v2 (Q4) | zh | 49 / 1 | 37 / 8 / 5 | 7 / 22 / 14 / 7 |
| sft-v2 (Q4) | en | 47 / 3 | 41 / 5 / 4 | 9 / 21 / 12 / 8 |
| sft-v3 (Q4) | zh | 49 / 1 | 38 / 8 / 4 | 9 / 16 / 17 / 8 |
| sft-v3 (Q4) | en | 48 / 2 | 32 / 6 / 12 | 7 / 16 / 16 / 11 |
| GPT-6.1 Terra (API) | zh | 50 / 0 | 41 / 9 / 0 | 47 / 0 / 3 / 0 |
| GPT-6.1 Terra (API) | en | 47 / 3 | 47 / 3 / 0 | 42 / 1 / 7 / 0 |
| GPT-6 Luna (API) | zh | 50 / 0 | 47 / 3 / 0 | 47 / 1 / 2 / 0 |
| GPT-6 Luna (API) | en | 48 / 2 | 49 / 1 / 0 | 49 / 0 / 1 / 0 |
| Mistral Small (API) | zh | 49 / 1 | 37 / 9 / 4 | 39 / 5 / 5 / 1 |
| Mistral Small (API) | en | 48 / 2 | 25 / 16 / 9 | 37 / 2 / 1 / 10 |
| Mistral Large (API) | zh | 50 / 0 | 44 / 6 / 0 | 44 / 1 / 3 / 2 |
| Mistral Large (API) | en | 47 / 3 | 45 / 3 / 2 | 38 / 5 / 7 / 0 |
| GLM-5.3 Flash (API) | zh | 50 / 0 | 44 / 6 / 0 | 48 / 0 / 2 / 0 |
| GLM-5.3 Flash (API) | en | 47 / 3 | 45 / 4 / 1 | 44 / 1 / 4 / 1 |
| GLM-5.3 (API) | zh | 49 / 1 | 45 / 5 / 0 | 49 / 0 / 1 / 0 |
| GLM-5.3 (API) | en | 46 / 4 | 46 / 4 / 0 | 44 / 0 / 4 / 2 |
| DeepSeek V4.1 Flash (API) | zh | 50 / 0 | 34 / 14 / 2 | 40 / 0 / 10 / 0 |
| DeepSeek V4.1 Flash (API) | en | 47 / 3 | 46 / 3 / 1 | 49 / 0 / 1 / 0 |


## Method

- **Items:** all ACEBench categories that need no simulated user: 12 `normal_*` (single/parallel function, multi-turn user adjust/switch, similar API, preference, 6 atom types) and 3 `special_*` (incomplete, error_param, irrelevant). zh: 967 items, en: 973 items (the data files; `normal_multi_turn_*` are pre-scripted dialogues in the question text, so no simulator is needed).
- **Skipped:** `agent_multi_turn` (30/lang) and `agent_multi_step` (20/lang). They need a simulated-user LLM (`--user-model`, gpt-4o by default). No external API was called from the SageMaker job.
- **Prompt and parser:** ACEBench's official local/API prompting: the plain-text system prompt from `model_inference/prompt_{zh,en}.py` (`SYSTEM_PROMPT_FOR_NORMAL/SPECIAL/PREFERENCE_DATA_*` with the function list pasted in, plus `USER_PROMPT_*`) and the plain-text `[Api(k=v), ...]` output, parsed by ACEBench's AST decoder. ACEBench does not use native tool calling for any model (even its API handler sends the same plain prompt), so we did not use it either; this keeps all six models on identical input. The `special_*` categories are graded by ACEBench via exact phrases ("Missing necessary parameters", "There is incorrect value", "the limitations of the function") that the official prompt tells the model to output.
- **Local models:** `llama-server` b12907 (CUDA, sm_86, built from the same source as the When2Call job), `-ngl 99 --jinja -c 49152 -np 4`, chat template with `enable_thinking=false` (empty think block, same as our other evals), system + user chat messages, `temperature=0`, `top_p=1`, `max_tokens=1024`. Hit the token limit on 1, 2 and 5 of 1,940 items (base, v2, v3); negligible.
- **API models:** `gpt-6.1-terra`, `gpt-6-luna` (OpenAI Responses/chat, reasoning effort none), `mistral-small-latest` (reasoning none); `temperature=0`, `max_tokens=1024`, same prompts. Request code is the BFCL multi-turn comparison's `eval_bfcl_mistral.py` client. Additional test-only Mistral API models: `zai-glm-5-3-flash` (thinking model; answer = text parts only, max_tokens 4096) and `deepseek-v4-1-flash-1017` (plain text, max_tokens 1024). Same official prompts, temperature 0. Also `zai-glm-5-3` (GLM-5.3 full, not Flash; thinking model, text parts only, max_tokens 4096, Mistral Batch API, 50% discount). GLM-5.4 was dropped and is not in this table. `results/acebench/raw/` holds these outputs; they are test-only.
- **Aggregation:** `normal` and `special` are ACEBench's unweighted means over categories (as in its `generate_result_csv`). "overall, non-agent" = (0.578*normal + 0.2676*special) / (0.578+0.2676), i.e. ACEBench's official weights with the agent term dropped and renormalised. It is **not** comparable with the leaderboard "overall", which includes agent. For `normal_multi_turn_*` the score is ACEBench's end-to-end accuracy per dialogue group (all turns right).
- With 50 items per category, one item is 2 points and a 95% interval is roughly +-7-10 points per category; normal/special/overall means are tighter (about +-2-3), so only gaps of several points between models are meaningful.

## Findings

- **API models lead, and the GPT models lead clearly on special.** Terra and Luna are about 83-84 (zh+en mean), Mistral Small 77. They are best at flagging bad or missing parameters (error_param 82-94 vs 12-18 for all 4B models).
- **SFT moved the 4B model in the intended direction on `special`, but not on `normal`.** base to v2 / v3: special 38.7 to 55.3 / 56.7 (zh) and 26.7 to 57.3 / 52.7 (en). Almost all of it is `special_irrelevant` (62 to 98 zh, 64 to 94-96 en: refusing when no tool fits) and `special_incomplete` en (8 to 66 / 50: asking for missing parameters). Base mostly ignores the required phrase and answers with a free-text list in brackets.
- **v3 is worse than v2 on ACEBench, and worse than base on normal calls in zh.** normal: base 74.2 / v2 73.4 / v3 67.8 (zh), 74.4 / 78.9 / 71.4 (en). Overall (zh+en): v2 69.9, v3 64.9, base 61.1. The v3 losses are spread over many categories: parallel function (zh 47 / 49 / 35), multi-turn switch, atom_bool (adds extra non-required args: `addition_args` 12 vs 3 for v2 on en atom_bool), atom_object_short. In zh parallel calls v3 has 28 `wrong_output_format` (unbalanced brackets, nested/unclosed calls) vs 15-17 for base and v2. This matches the BFCL multi-turn finding that v3 regressed against base/v2 on tool calling.
- **No over-refusal on normal items, but over-asking/under-flagging on special.** Across the 12 normal categories, v3 returned a non-call answer on 0.1-0.4% of items (base 0%), so the refusal habit does not leak into ACEBench's normal tasks (the format-forcing prompt probably suppresses it). The 4B models almost never flag a wrong value (`error_param`: 12-18 vs 78-94 for the API models). They usually ask for a missing parameter or emit a call instead; v3 emits a call on 16-17 of 50 error_param items, base on 6-9.
- **Parser notes:** some wrong outputs are syntax failures (`wrong_output_format`), mostly unbalanced brackets or JSON-style braces inside the Python-style call; `error_types.json` has counts per model/language. Terra/Luna lose a few items on `other_bracket` outputs (a bracketed list that is not a call or required phrase). No parser change was made; we used ACEBench's grader as is.

- **Mistral Large (`mistral-large-latest`) vs Mistral Small.** zh overall 87.1 vs Small 79.7; en overall 83.9 vs 74.1; zh+en 85.5 vs 76.9. Same official plain-text prompt, temperature 0; Large used `reasoning_effort=low` (the minimum the API accepts; Small used `none`). Test-only outputs.

- **GLM-5.3 Flash and DeepSeek V4.1 Flash (Mistral API, test-only).** GLM-5.4 was dropped and is not in this table. GLM-5.3 Flash (API) zh 86.8 / en 83.7 / zh+en 85.2, DeepSeek V4.1 Flash (API) zh 84.3 / en 84.6 / zh+en 84.4. Compared with Terra zh+en 83.3; Luna zh+en 83.9; Mistral Small zh+en 76.9; sft-v2 zh+en 69.9; sft-v3 zh+en 64.9; Mistral Large zh+en 85.5. Same official plain-text prompt, temperature 0.

## Caveats

- **GLM-5.3 (API) (`zai-glm-5-3`, Mistral Batch, test-only).** zh 85.3 / en 84.5 / zh+en 84.9. Compared with GLM-5.3 Flash zh+en 85.2 and Mistral Large zh+en 85.5. Same official plain-text prompt, temperature 0, max_tokens 4096, text parts only.

- Q4_K_M quantised weights, not bf16. A bf16 comparison could shift scores slightly.
- Agent categories are excluded, so numbers are not leaderboard-comparable. ACEBench ground truth contains some errors (the upstream repo's 2025-10-29 corrections are included in the pinned commit).
- Single greedy run, no seeds; API models are only nearly deterministic at temperature 0.
- The 4B models were trained with SFT data styled after tool-call/ask/refuse behaviour; ACEBench is excluded from training by policy and was not used for model selection (we did not run a separate decontamination check against the SFT mixes for this report). Even so, ACEBench's special phrases are taught by its own prompt, so `special` measures prompt following as much as judgement.
- Mistral Small hit HTTP 429 rate limits on one category (6 of 100 items errored); that category (`en normal_single_turn_parallel_function`) was re-run in full, the first attempt is in no results file.

## Cost and runtime

| item | job / run | runtime | cost |
|---|---|---|---|
| SageMaker ml.g5.xlarge (A10G), 3 local models, incl. 25 min CUDA build | `gpu-workloads-ace-1202-075519` | billable 5,047 s (1.40 h); build 08:09 to 08:34 PT, v3 about 18 min, base about 18 min, v2 about 19 min | about $1.98 at $1.41/h |
| GPT-6.1 Terra | box API run | about 10 min | $5.50 |
| GPT-6 Luna | box API run | about 6 min | $0.55 |
| Mistral Small | box API run + one category re-run | about 40 min (429 back-off) | $0.43 |
| GLM-5.3 Flash (API) (`zai-glm-5-3-flash`) | box API run, ACE + When2Call gen | see run log | ACE $0.21; W2C gen $0.49 |
| DeepSeek V4.1 Flash (API) (`deepseek-v4-1-flash-1017`) | box API run, ACE + When2Call gen | see run log | ACE $0.79; W2C gen $0.80 |
| Mistral Large (`mistral-large-latest`) | box API run | see run log | $2.88 |
| GLM-5.3 (API) (`zai-glm-5-3`) | Mistral Batch API, ACE + When2Call gen | batch | ACE $3.12; W2C gen $4.40 |

The built `llama-server` (CUDA, sm_86) is cached at `s3://gpu-workloads-256604024085-us-west-2/ace/cache/llama_build_b12907_cu124_sm86.tar.gz` so later jobs skip the build.

## Files

- `raw/result_{zh,en}/<model>/data_<category>_result.json` (ACEBench result format) and `*_meta.jsonl` (finish reason, token usage).
- `scores.json` (per model/language/category accuracy and correct/total, plus normal/special/overall), `error_types.json`, `output_kinds.json` (what each model output, per category), `analysis/error_details.json` (every failed item with ACEBench's error text), `eval_logs/` (ACEBench grader and generation logs), `costs/`.
- `code/`: `ace_gen.py` (llama-server client), `job.sh` (SageMaker entrypoint), `submit.py`, `ace_api.py` (API models), `score.py` (runs ACEBench `eval_main.py`), `analyze.py`, `report_ace.py`.

## Verify the v4 result

From the Halo checkout, clone ACEBench and check out the revision used for grading.

```bash
git clone https://github.com/chenchen0103/ACEBench /tmp/ACEBench
git -C /tmp/ACEBench checkout --detach 56dd66cf6439b0d9655ee1b353e4cd745c6f664e
```

To score the [published v4 GGUF](https://huggingface.co/frankzhu1994/qwen35-4b-local-assistant-v4) directly, skip training and export. For a new model, [retrain and export](../../v4/train/README.md) first. Serve each GGUF with its own ID on `/v1/models`. Reusing an alias after replacing the weights would hide that change from the generator. The upstream grader reserves labels containing `FC` for a different answer format. For example, start llama-server b12907 with

```bash
llama-server -m /path/to/qwen35-4b-v4-Q4_K_M.gguf --jinja -ngl 99 -c 49152 -np 4 -cram 0 \
  --host 127.0.0.1 --port 8080 --chat-template-kwargs '{"enable_thinking":false}' -t 4
```

Use Halo’s Python 3.12 with pandas and openpyxl. Python 3.14 breaks the upstream AST decoder, and the grader counts exceptions as wrong answers. The verifier tests a known-good call before inference, even with the testing-only `--allow-python-other` override.

Use labels `base-4b` and `sft-v4`. The verifier rejects `agent` in any case because the upstream score reader treats paths containing lowercase `agent` as agent results.

```bash
python projects/local-assistant/results/acebench/code/verify_ace.py \
  --model sft-v4 --url http://127.0.0.1:8080 --root /tmp/ACEBench --out /tmp/ace-v4-run
```

Each verification run needs a new or empty output directory. The verifier checks every answer ID in input order and rejects blank answers. Chinese has 967 turns and English has 973. Each language has 850 scored units because each scripted multi-turn dialogue counts once. The verifier grades all 15 categories in each language, rounds each weighted language score to one decimal percent, and averages the two. For the base run, serve the base GGUF, choose `--model base-4b`, and use another directory.

To recompute the headline from saved category accuracies offline, run

```bash
python projects/local-assistant/results/acebench/code/verify_ace.py \
  --model sft-v4 --from-scores projects/local-assistant/results/acebench/v4/scores.json
```

This gives 70.2% zh, 75.5% en and 72.85% overall. The base model gives 62.9%, 59.3% and 61.1% from `results/acebench/scores.json`.
