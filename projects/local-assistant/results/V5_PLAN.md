# v5 plan: where v4 fails and a small targeted data mix

Written 6 December 2026 (PT) for the Halo competition, ft-hf track (cutoff 10 December 2026, 14:59 PT).
Scope: failure review of v4 (Qwen3.5-4B LoRA SFT, continued from merged v2) and a proposed v5 mix. **Nothing here has been generated, trained or evaluated.** The failure review was done by reading the saved eval outputs (the heavy per-item pass was run with Codex CLI; its output is analysis only and is not training data). Test items are described by pattern only. No test item text appears here, and v5 data must not be written from test items.

## 0. Summary

| # | cause | evidence (v4) | proposed fix | new rows |
|---|---|---|---|---:|
| 1 | The multi-turn training rows are in a different format from the ACEBench test | all 4,000 v4 multi-turn rows are native chat (2 user turns, 1 native tool call per turn, flat args). ACEBench sends a plain-text API spec plus the whole dialogue flattened into one user message and expects only `[Api(k=v)]` text. Zero rows in the whole 29,525-row mix use the bracket-text output form. 64 of 108 failing multi-turn probes are the first probe of a dialogue (no history to lose). | add flattened-transcript, text-contract next-step rows | 800 |
| 2 | Refusal vs ask boundary (When2Call refuse 89 → 84) | 26 of 32 refuse misses are "tool in the same domain but cannot do what the user wants". 13 items v3 got right v4 got wrong (11 became asks, 2 calls). | applicability triplets (refuse / ask / call from one intent) | 900 |
| 3 | `error_param` still 40 (v2 13) | 38 of 60 misses use the missing-parameter template, 17 emit a call anyway. 46 of 60 involve pattern-constrained strings (dates, ids). Training rows end in prose and never use a fixed "incorrect value" answer form. | invalid / missing / valid contrasts | 450 |
| 4 | Small regressions vs v2 on single-turn structure | zh parallel 37 format or count misses; extra optional args in bool atoms (7); value errors in object atoms | typed structured controls | 450 |
| | **Total new** | | | **2,600** |

Evaluation caveat: ACEBench multi-turn has about 100 dialogues per slice, so one slice moves about ±5 points from sampling noise alone. v4 vs v2 differences on user_adjust / user_switch (−2 to +0 per slice) are noise. The honest statement is "multi-turn did not improve", not "multi-turn got worse".

## Disclosure (approved 7 December 2026, PT)

The owner approved this full plan, including the text-contract rows (bucket B2, about 800 rows, plus the text-contract halves of B3 and B4). These rows copy only the published *style* of ACEBench prompting: a plain-text API spec in the system message, the dialogue as one flattened transcript, and a bracketed `[Name(k=v)]` answer. The contracts are written independently (several wordings, none copied from ACEBench's prompt files or its fixed answer sentences). All tools, domains, dialogues and values are synthetic, and no ACEBench, BFCL, When2Call or OOD test item is used as a template. All rows pass the same four decontamination gates as v4. **The writeup and model card must state that v5 includes ACEBench-style text-contract training rows**, so v5's ACEBench scores are not a fully format-blind held-out measurement.

## 1. ACEBench multi-turn (user_adjust, user_switch)

Scoring: a dialogue passes only if every probe in it passes. Per-slice dialogue accuracy v2 / v3 / v4: zh adjust 58 / 60 / 56, zh switch 56 / 50 / 50, en adjust 54 / 52 / 54, en switch 62 / 48 / 60.

Failing probes (not dialogues), one primary cause each, v4 only (108 probes in total; counts from the saved evaluator output plus a manual read):

| primary cause | zh adjust | zh switch | en adjust | en switch | total |
|---|---:|---:|---:|---:|---:|
| value representation mismatch (translated Chinese values to English, number types, nested numeric forms) | 10 | 11 | 2 | 4 | 27 |
| unparseable output (unclosed bracket, quote broken at an apostrophe) | 4 | 8 | 2 | 7 | 21 |
| replayed history or added extra call (e.g. a status or lookup call, or the previous call again) | 7 | 3 | 2 | 1 | 13 |
| invented value or added optional field | 0 | 2 | 4 | 2 | 8 |
| dropped details of the current request | 0 | 0 | 5 | 0 | 5 |
| wrong field / missing field / wrong nesting | 1 | 4 | 0 | 0 | 5 |
| wrong function | 3 | 1 | 0 | 0 | 4 |
| kept an old value after the user changed it | 1 | 0 | 0 | 0 | 1 |
| lost an earlier field that should carry over | 0 | 0 | 2 | 0 | 2 |
| other incorrect concrete value | 0 | 0 | 1 | 1 | 2 |
| evaluator or gold issue (arguable gold, grading quirk) | 0 | 2 | 9 | 9 | 20 |
| asked a question or refused instead of calling | 0 | 0 | 0 | 0 | 0 |

The cause is not "lost the constraint" (2 cases) and not "asked unnecessarily" (0). It is serialization of the next call, value fidelity and calling too much.

Scoring quirk (do not train around it): ACEBench's multi-turn grader removes all whitespace from the whole response, including inside quoted strings, before parsing. A replay of the existing checker with whitespace preserved passes at least 19 of the 108 failing probes (a verified lower bound). These are an evaluator artifact, not model behavior. We should not teach the model to drop spaces. We report the official score, and may report the diagnostic beside it.

Why about 4,000 new multi-turn rows did not help (checked on 30-row samples per category and a scan of the full mix):

1. Format mismatch. Training: system prompt + native tool schema + real chat turns + a native tool call. Test: a plain-text API spec, one flattened transcript in which earlier assistant calls and tool results show up as text lines, output only `[Name(k=v, ...)]`. No row in the v2 replay (20,244) or the new data (9,281) has an assistant answer that starts with `[` and contains `(`. So the exact test serialization was never trained, and it has to be generalized from native calls.
2. Too easy and too narrow. Every row has exactly 2 user turns, one flat call per turn and invented tool names. In the sample: 0/30 rows have a nested argument, and 0/30 start with a clarification exchange before the first call, while 251 of 440 test probes have more than two user lines, 342 of 440 have a nested argument in gold, and most test dialogues begin with the assistant asking for details. user_adjust rows always change exactly one field of the previous call (30/30), which teaches "copy the previous call and edit", but the test needs only the new next call from a transcript.
3. The first probe of a dialogue carries no history, and 64 of 108 misses are first probes: failures there are about reading the transcript, picking literal values and syntax, not about adjusting.
4. All-probes-must-pass scoring amplifies small per-probe errors, so a cleaner second turn rarely flips a whole dialogue.

## 2. When2Call refusal drop (600-item sample, 200 per class)

| gold cannot_answer (200) | v2 | v3 | v4 |
|---|---:|---:|---:|
| correct refusals | 173 | 178 | 168 |
| predicted ask | 17 | 12 | 24 |
| predicted tool call | 10 | 10 | 8 |
| of the misses: same-domain capability gap | 21 | 16 | 26 |
| of the misses: no relevant offered tool | 1 | 1 | 1 |
| of the misses: arguable label | 5 | 5 | 5 |

v3 right and v4 wrong: 13 items (11 became asks, 2 became calls). v4 right and v3 wrong: 3. This is a real but modest shift (McNemar p about 0.02 on 13 vs 3), and sampling noise on 200 items is about ±3 points.

What v4 did instead: the offered tools were in the right domain but could not do what was asked (for example only a buy / reserve / request-payment tool offered while the user wants to search, find or send money). v4 picked the wrong-operation tool and asked a generic "could you specify ..." question, or listed that tool's required fields. In other words: tool applicability error, then a sensible missing-field check on the wrong tool. v3 said it cannot do this with the tools it has.

Other W2C moves: ask recall improved (v3 69 → v4 75; premature calls on ask items 47 → 29, but 23 of those 29 still contain at least one argument value not literally in the request, so partly slot filling). 21 gold-ask items became refusals (all had tools; several dismissed a plausible search without asking which target).

Training-data evidence (v4 mix): `w2c_decline` (3,017) and `nearmiss_drop/swap` (3,400) teach "unsupported request", but not specifically "same domain, wrong operation". `v3_no_tool` has only 93 rows, 40 of them with a question mark. The new `error_param` bucket (2,196 rows) ends in prose with no call, 968 containing a question mark, and teaches "valid operation, bad argument, say so or ask". It plausibly pushed the model toward asking when it has already picked the wrong tool. This is a hypothesis; only an ablation would prove it.

## 3. ACEBench `special_error_param` (40 zh / 40 en; v2 14 / 12)

| v4 failure behavior (50 items per language, 30 misses each) | zh | en |
|---|---:|---:|
| used the missing-parameter template | 17 | 21 |
| (of those, named a field that was actually supplied) | 9 | 15 |
| emitted an API call anyway | 12 | 5 |
| generic limitation reply | 1 | 2 |
| used the invalid-value form but dropped or altered a literal | 0 | 2 |

By constraint type on the gold-flagged field: pattern or format strings (dates, times, ids) 46 of 60 misses; enum 5 (en only; 5 of 5 en enum items missed); numeric bounds 3 of 7 (en); other 6.
Training rows: 2,196 native rows, prose answer without a call, none using a fixed "incorrect value for field" answer form (972 id, 530 type, 275 date, 264 range, 159 enum corruptions). The model learned that bad values exist, but not to separate "present but invalid" from "absent", and not to quote the full invalid literal.

## 4. Other categories vs v2 (non-multi-turn)

v4 is at or above v2 on most categories (special_incomplete 62/74 vs 54/66, irrelevant 100/96, preference 78/70, enum, similar_api). Categories below v2 by 2 points or more:

| category | v2 → v4 | v4 failure types |
|---|---|---|
| zh parallel | 49 → 47 | 19 format, 18 call count, 12 value |
| zh atom bool | 88 → 78 | 6 value (doubled), 2 extra args |
| zh atom list | 82 → 76 | 6 format (was 1), 4 value |
| zh atom object short | 74 → 72 | 8 value, 3 count |
| en single function | 79 → 74 | 15 value, 5 format, 3 count |
| en parallel | 68 → 66 | 14 value, 8 checker, 5 count, 4 format |
| en atom bool | 92 → 88 | 5 extra optional args |
| en atom object deep | 76 → 72 | value errors 4 → 10 |
| en atom object short | 88 → 84 | 1 extra arg, 1 count miss |

These are mostly 2 to 6 points on n = 50 to 100 (noise level of about ±5). The consistent pieces: extra optional arguments, serialization of lists and nested objects, and call count in parallel prompts. Same fix as bucket 4.

## 5. Proposed v5 mix

Principle: small, targeted, programmatic gold. The decision label (call / ask / refuse / invalid) comes from code that owns the tool schemas and capabilities. An open model only writes user phrasing and refusal wording, and a checker rejects phrasing that changes facts. v4 showed that more rows of the same kind do not help, so v5 changes the shape of the data rather than its size.

| bucket | rows | what the rows look like |
|---|---:|---|
| B1 applicability triplets | 900 (300 triplets) | One user intent rendered three ways: (a) tools in the same domain but without the needed operation → short refusal that names the gap, no question mark; (b) tool supports it but one required field is absent → ask for exactly that field; (c) tool supports it and the request is complete → call, no optional fields the user did not give. Include read/write, list/get, search/book, quote/execute, request/send distinctions. Reject any distractor set that accidentally satisfies the intent. Native chat. About 55% en, 25% zh, 20% mixed. Original invented domains and API names; no BFCL-live style names. |
| B2 flattened next-step rows | 800 | System message with a plain-text API spec and a stated output contract (`[Name(k=v), ...]`, nothing else). One user message holding the dialogue transcript (3 to 6 lines). Cases: first call after a clarification exchange (40%), adjust a prior call (25%, emit the full corrected call, keep untouched fields), switch task (25%, emit only the new task's call), genuinely parallel next actions (10%). Prior calls and tool results appear as transcript text and must NOT be replayed. 30% nested objects or lists, 10% quotes and apostrophes, values copied literally in the user's language (zh stays zh), optional fields only if stated. About 45% en, 40% zh, 15% mixed. Gold rendered by code from tracked dialogue state. At least 4 independently written contract wordings so the model learns to follow a stated contract rather than one template. |
| B3 invalid / missing / valid contrasts | 450 (150 triplets) | Same schema three ways: value present but violates the schema (reply states the full invalid literal and its field, no call), field absent (ask for that named field), value valid (call). Constraint mix: 50% pattern (date, time, id, string format), 15% enum, 12% range, 8% type, 15% other. Half native (concise natural-language reply), half text-contract (the stated answer form, with 3 or more wordings of the contract). en and zh. |
| B4 structured controls | 450 | Single-turn typed-schema calls: parallel lists (zh and en), bool / list / nested-object atoms, call-count controls (one, two, three calls), no unrequested optional arguments. Half native, half text-contract. Programmatic from `tools_lib.py` types. |
| **new total** | **2,600** | |

Replay (about 2,400 rows, deterministic stratified sample of the v4 mix, to protect existing behavior): w2c_decline 400, nearmiss 400, v3 behaviors (confirm / ask / escalate / local / no_tool) 500, xlam + toolace 500, local 200, native multi-turn 150, error_param 150, parallel_clean 100. About 5,000 rows in all.

Generators (allowed only): GLM-5.3 Flash and DeepSeek V4.1 Flash through the Mistral Batch API (same as v4), for phrasing and refusal wording only. Everything else programmatic. No OpenAI or Mistral-own model output. No Gemma-3. Gold never comes from a model.

Decontamination: keep the v4 pipeline (`v4/decon.py`: n-gram / exact match plus embedding similarity ≥ 0.85, near-duplicate pass) against BFCL, ACEBench, When2Call and the OOD set, and add flattened and translated variants of the ACEBench dialogues to the exclusion set. Author domains, schemas and scenarios independently. Test items and their outputs are exclusion sets only, never templates.

## 6. Training and evaluation plan

- Start from the merged v4 checkpoint (not from v2), LoRA r 64 / alpha 128, same target modules, 1 epoch, cosine, lr 3e-5 (v4 used 5e-5), warmup 5 steps, 16 packed sequences per step. Reason: v4 is the best model so far, the new mix is small, and the replay keeps the old behavior. Restarting from v2 with the whole v4 mix plus new data would be about 6.5 hours again.
- Size: about 5,000 rows, 70 to 100 steps (the text-contract rows are longer than v4's average). At about 51 s per step on ml.g5.xlarge that is about 1.0 to 1.4 hours of training.
- Gates for a "v5 beats v4" claim, using the same harnesses: ACEBench overall ≥ 72.9 with no category more than 3 points below v4; error_param ≥ 45; multi-turn dialogue accuracy at least as good as v4 on all four slices (read noise as ±5); When2Call 600: refuse ≥ 87, ask ≥ 75, accuracy ≥ 81; OOD local confirm / ask / escalate no worse than v4. If the gates fail, v4 stays the submission.

Cost and time (rough):

| item | estimate |
|---|---|
| data generation (phrasing and wording only, Mistral Batch) | about $0.5 to 1.5 (v4's whole generation was $1.14); cap $3 |
| decontamination embeddings (Nebius) | about $0.05 |
| SageMaker training, about 1.0 to 1.4 h + merge, GGUF, upload and setup about 0.5 h at $1.41/h | about $2.2 to 2.7 |
| ACEBench eval job (about 22 min) + When2Call job (about 9 min) | about $0.75 |
| Terra judge for When2Call 600 | about $0.5 to 1 |
| **total** | **about $4 to 7** |

Time after a go: spec and generator code about 2 to 3 h, batch generation plus lint plus decontamination about 1 to 2 h, then training, conversion and both evals about 2.5 to 3 h. Results about 7 to 10 h after go, so well before Dec 10. A second short round (v5.1) is still possible if one bucket needs fixing. Only one g5 job can run at a time on this account.

## 7. Risks

1. Teaching to the test harness. B2 and B3 text-contract rows imitate the style of ACEBench's published prompting (plain-text spec, bracket output). They use independently written contracts and synthetic content, but a reader could call this adapting to the benchmark. It should be disclosed in the writeup. The exact ACEBench prompt text and its fixed answer sentences must not be copied into training data.
2. Transfer is not guaranteed. The model has to learn to follow a stated output contract, not memorize one template. Expected gain (a guess): multi-turn +0 to +6 per slice, error_param +5 to +10, When2Call refuse back to 87 to 90. ACEBench overall +1 to +3. It could also come out flat.
3. Refusal vs ask is a trade-off. Pushing refusal up can cost ask recall (75) or bring back premature calls on ask items, since v4 cut those from 47 to 29. The triplets are built to teach the boundary, and the gate checks both.
4. Noise. Multi-turn slices and 200-item W2C classes move ±3 to ±5 points by chance. Do not read small differences as wins. Run the full 3,652-item When2Call generation or MCQ set for the final candidate if time allows.
5. Continuing from a merged checkpoint stacks LoRA merges in bf16, and v5 would use a lower LR and replay to limit drift. Q4_K_M quantization after merging can shift scores by about 1 point.
6. The 19+ ACEBench probes that fail because of whitespace stripping are not fixable by training and should not be chased.

## 8. Decisions needed from the owner

1. Go or no-go on v5 (about $4 to 7, about 7 to 10 h, v4 stays the fallback).
2. Whether to allow the text-contract rows (B2, B3 text half, B4 text half). Recommended yes with disclosure. If no, the v5 mix is B1 plus the native halves only, about 1,300 new rows, and the expected multi-turn and error_param gains are smaller.
3. Whether ACEBench is a metric we want to tune toward at all, or whether we should prioritize When2Call plus the OOD behaviors and report ACEBench as a held-out measure.
