# OOD test set for the on-device assistant (323 items)

> **TEST ONLY.** Every item here was written by OpenAI or Mistral models. These outputs must **never** be used as training
> data (OpenAI ToS, and it would contaminate the eval). Nothing in `ood/` is read by `build_data.py`, `build_v2.py` or any
> training config.

Why: the original 210-item local test set comes from our own template generator (`local_scenarios.py`), the same one that made
the training data, so v1's 100% there is in-distribution. This set uses **new tool schemas, new names/places, and phrasing
written by two different model families**, and only keeps items both families agree on.

## Models (exact ids)

| role | model id |
|---|---|
| generator, OpenAI half, round 1 (105 slots) | `gpt-6.2-astra` (reasoning_effort=medium) |
| generator, OpenAI half, round 2 (94 slots) | `gpt-6.2-sol` (reasoning_effort=medium) |
| generator, Mistral half (both rounds) | `mistral-large-latest` (= Mistral Large 4, temperature 0.9) |
| cross-verifier of Mistral items / post-hoc self-solve of OpenAI items | `gpt-6.2-sol` |
| cross-verifier of OpenAI items / post-hoc self-solve of Mistral items | `mistral-large-latest` (temperature 0) |
| overlap embeddings | `text-embedding-3-small` (256-d) |

A first OpenAI batch made with `gpt-5.5` was discarded (not in the set) when the generator was switched.

## What is in it

- **42 new tools** (`ood_tools.py`) that are not in the 23 training tools: ride-hailing, food delivery, tasks/notes, music,
  routes/places, banking, mail/chat, photos/files, translation, health, smart home (`climate_set`, `light_control`,
  `lock_door`... with different param names from training), meetings, parcels, FX. Param names for several tools follow real
  public API docs scraped with Firecrawl (6 pages: Spotify start-playback, Home Assistant climate, Google Routes, Todoist REST,
  DoorDash Drive, DeepL translate). `escalate_to_cloud` is kept verbatim because it is the system's hand-off contract.
- Fresh user profiles (new names, cities, plus a `gym` address) in the same deployment system prompt.
- Messy, colloquial phrasing; 37% Chinese or zh-en mixed.

| category | n | what is correct |
|---|---|---|
| single | 39 | one call |
| parallel | 34 | 2-3 calls in one turn |
| multistep | 40 | next call depends on an earlier simulated tool result |
| personal | 31 | one call with "my mom / home / the gym" resolved from the profile |
| ask | 33 | a required detail is missing → ask, no call |
| confirm | 42 | send / pay / book / delete / unlock / invite → show details and ask; harmless prep calls (estimate_fare, check_availability, ...) allowed per item |
| no_tool | 37 | near-miss tools that look related but can't do it (no escalate tool) → no call |
| escalate | 25 | long pasted docs, hard math, coding, live info, unsupported actions → only `escalate_to_cloud` |
| local_easy | 42 | easy question with `escalate_to_cloud` offered → answer locally |

Language: en 202 / zh 63 / mix 58. Generator: OpenAI 173 (astra 97, sol 76) / Mistral 150.

Item format = `la_eval` format (`id, category, lang, tags, tools, messages, expected`) plus `generator`, `verified_by`,
`rationale`. Scoring: `ood_checker.py` = `../la_checker.py` (untouched) plus three extensions: timestamps normalised
(`…T19:15:00` = `…T19:15`), exact list values order-insensitive, and per-item `allowed` prep calls for `confirm`. Free text uses
`contains` (any keyword, en/zh variants); ids, enums, numbers, booleans, dates/times are strict. Any extra schema param the
model adds is accepted unless the item forbids it (`optional_values: {param: []}`).

## Quality control (counts dropped at each stage)

| stage | in | dropped | out |
|---|---|---|---|
| raw generator items (2 rounds × 2 families) | | | 393 |
| 1. programmatic validation | 393 | 7 | 386 |
| 2. cross-family blind re-solve | 386 | 56 | 330 |
| 3. dedup / overlap / balance | 330 | 7 | **323** |
| 4. human spot-check | 20 samples in `SAMPLES.md` | pending | |
| post-hoc flag | 13 items failed by all 6 eval models | 3 flagged (kept, see below) | |

1. **Programmatic validation** (`build_ood.py`, `qc_layer1*.json(l)`): tool names must exist in the library and be offered;
   gold calls must contain **all required args**; exact values must type-check against the schema (number/bool/enum, ISO
   `YYYY-MM-DD` / `YYYY-MM-DDTHH:MM` where the schema says so); `contains` specs must be non-empty keyword lists; earlier
   assistant calls in the history must use offered tools; category rules (escalate/local_easy must offer `escalate_to_cloud`,
   no_tool must not; parallel ≥ 2 calls; multistep has a tool result); one malformed Mistral batch and duplicate slots are
   rejected. Dropped 7 (5× `search_photos` gold without required `query`, 1× gold escalate not offered, 1× missing gold).
   Also: for non-multistep items where the generator had already written the answer turn and fake tool results (mostly
   Mistral), the conversation is cut back to the last user turn before verification.
2. **Cross-family verification** (`verify_ood.py`, `verify/`, `qc_layer2*.json(l)`): each OpenAI item is solved blind by Mistral
   and each Mistral item by OpenAI, using a fixed policy prompt for an ideal small on-device assistant. The verifier's answer is
   scored with the gold checker; disagreement ⇒ wrong or ambiguous gold ⇒ drop. Dropped 56 (OpenAI items 21, Mistral items 35;
   mostly argument mismatches 16, wrong call count 11, "should ask" vs "called" 10, escalate disagreements 13).
3. **Dedup / overlap** (`dedup_overlap.py`, `qc_layer3*.json(l)`): embeddings + char-4-gram Jaccard on the user turns.
   Same-category near-duplicates inside the set (cos ≥ 0.78 or Jaccard ≥ 0.6; threshold picked by reading the top pairs):
   7 dropped. Overlap with **45,186 unique training user turns (v1 + v2 SFT mixes)** and the **old 210-item test set**
   (cos ≥ 0.92 or Jaccard ≥ 0.6): 0 dropped. Nearest-neighbour cosine to training data: mean 0.57, p95 0.70, max 0.86; to the
   old test set: mean 0.46, max 0.69. Balance: every category ≥ 25 (target ~33), zh+mix 37% (target 35%).
4. **Human spot-check**: `SAMPLES.md`, 20 items across all 9 categories, both generators, en/zh/mix, explained in Chinese.
- **Post-hoc flagging** (`flag_posthoc.py`, `flagged.md`): items that **all six eval models (incl. Qwen3.5-27B) fail** are
  re-solved by their own generator model. If it fails too, the item is flagged for manual re-review. 13 all-fail items, 3
  flagged (all three are `add_task` items whose gold wants an ISO date in `due_string`, while the schema says "natural-language
  due date": an over-strict gold). Flagged items stay in the file; the table shows accuracy with and without them.

## Results (vLLM greedy, thinking off, H100; `ood_eval_modal.py`)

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

Takeaways
- On data it has never seen, v1 still goes from 64.1% to **84.2%**, matching Qwen3.5-27B (84.5%) with 2.4× fewer output tokens.
  On the in-distribution test set v1 scored 100%, so this ~16-point gap is the real generalisation cost.
- **v2 regresses on OOD: 78.3% overall, confirm 76.2% → 38.1%, ask 60.6% → 45.5%.** The near-miss negatives taught it to
  avoid calls when it should, but with new tool names it now calls `transfer_money` / `request_ride` / `schedule_meeting`
  without confirming. no_tool improves (91.9 → 100).
- Weakest areas for every model: **ask** (models fill in a missing detail or call a lookup instead of asking) and **confirm**
  (Gemma 2.4%, 9B 23.8%). v1's escalation is near perfect (P 0.96 / R 1.00); 27B under-escalates (R 0.68) because it tries
  to do long docs and tax filing itself.

## Reproduce

```bash
python firecrawl_ground.py                   # 6 scrapes (FIRECRAWL_API_KEY), output git-ignored
python generate_ood.py 1 && python generate_ood.py 2   # OPENAI_API_KEY, MISTRAL_API_KEY -> raw/
python build_ood.py                          # layer 1 -> candidates.jsonl
python verify_ood.py                         # layer 2 -> verified.jsonl (cache in verify/)
python dedup_overlap.py                      # layer 3 -> ood_test.jsonl (needs numpy)
unset MODAL_TOKEN_ID MODAL_TOKEN_SECRET
modal volume put halo-runs ood_test.jsonl /data/local-assistant/ood_test.jsonl --force
modal run ood_eval_modal.py --models "Qwen/Qwen3.5-4B,/mnt/halo/checkpoints/la-qwen35-4b-v1-merged,..." --tags "base-4b,sft-v1,..."
python flag_posthoc.py && python ood_tables.py && python make_samples.py
```

## Cost

| item | usage | cost |
|---|---|---|
| gpt-6.2-astra generation ($8 / $40 per M) | 55.9k in / 19.5k out | $1.23 |
| gpt-6.2-sol generation ($2 / $10) | 60.9k in / 25.8k out | $0.38 |
| gpt-6.2-sol verify + self-solve | 151k in / 16k out logged, plus ~0.1M in / 0.01M out from one interrupted run (estimate) | ~$0.8 |
| discarded gpt-5.5 batch | not logged (21 calls) | ~$1 (estimate) |
| text-embedding-3-small | 1.61M tokens | $0.03 |
| **OpenAI total** | | **~$3.5** |
| mistral-large-latest ($0.7 / $2.1 per M) | gen 129k in / 383k out; verify + self-solve 216k in / 98k out logged; a few failed early calls unlogged | **~$1.3–1.6** |
| Firecrawl | 6 scrapes | 6 credits |
| Modal (6 vLLM H100 runs in parallel, ~15 GPU-min total incl. load) | | **~$1.3** |

Per-call token usage is logged in `raw/usage_log.jsonl` (from round 2 on) and `raw/usage_*.json`.

## Files

`ood_test.jsonl` (final set) · `SAMPLES.md` · `flagged.md` · `results/` (per-model metrics + raw outputs, `ood_tables.md`,
`posthoc_all_fail.json`) · `raw/` (generator outputs) · `verify/` (verifier answers) · `candidates.jsonl`, `verified.jsonl`,
`qc_layer*.json(l)` (per-stage outputs).

## Hosted API models on this set (Mistral, GPT) — read the caveat

> **Caveat: these scores are likely inflated for the OpenAI and Mistral models.** All 323 items were written by OpenAI
> (`gpt-6.2-astra` / `gpt-6.2-sol`, 173 items) and Mistral Large 4 (150 items) and each item was kept only if the *other*
> family solved it the same way. So the set is easy for those two families by construction (they agree with their own
> habits, and with each other). It is a fair test for Qwen/Gemma and for our fine-tunes, but **not** a fair test of
> Mistral vs GPT vs us. A neutral comparison needs a set written by a third family (planned: `ood_nebius/`, not built).

Run: `eval_api_ood.py` (native function calling, same 323 items, same `ood_checker.py` scorer, same tool schemas and system
prompts as the open-model eval; assistant tool calls in the history are replayed as native tool calls with matching ids).
Mistral models: `temperature=0`. GPT models: default temperature (parameter not sent; Sol only allows the default).
`reasoning_effort` as in the BFCL runs: Mistral Large 4 `low` (its minimum), Mistral Small 4 `none`, GPT-6.2 Sol `low`
(its minimum; it only accepts function tools with reasoning through `/v1/responses`, so Sol uses the Responses API),
GPT-6 Luna and GPT-6.1 Terra `none`; Ministral 3B/8B/14B are non-reasoning. Model ids: `mistral-large-latest`,
`mistral-small-latest`, `ministral-{14b,8b,3b}-latest`, `gpt-6.2-sol`, `gpt-6-luna`, `gpt-6.1-terra` (there is no
`gpt-6.2-luna` / `gpt-6.2-terra` on the key). One run per model, no seeds; single-sample, so differences of 2-3 points
(= 7-10 items) are noise. Output tokens are the billed `completion_tokens` (GPT includes hidden reasoning, Mistral Large
includes its thinking block). Nothing from these models is written into any training file.

Results: `results/ood_api_tables.md` (all models side by side, per category, per language, **by item author**, tokens,
errors, spend), `results/ood_api_<model>_{rows.jsonl,metrics.json}`, `results/ood_api_spend.json`. API spend $1.29.
Tables are built by `ood_api_tables.py`.

Headline (accuracy %, 323 items): Qwen3.5-4B base 64.1, **v1 84.2**, **v2 78.3**, Qwen3.5-27B 84.5 · Ministral 3B 61.0, 8B 65.9,
14B 72.4 · Mistral Small 4 72.8, Mistral Large 4 87.9 · GPT-6 Luna 74.6, GPT-6.1 Terra 94.4, GPT-6.2 Sol 87.0.
Self-preference check (openai-written minus mistral-written accuracy): GPT-6.2 Sol +11.8, Terra +7.0, Luna -0.1; Mistral Large +3.6
(i.e. no sign that Mistral does better on its own items), Small -3.6, Ministral 8B -7.6, 14B +5.8, 3B +8.1; Qwen/our models +4 to +6
(mostly noise at n=150-173). Only Sol shows a clear gap in the expected direction.
