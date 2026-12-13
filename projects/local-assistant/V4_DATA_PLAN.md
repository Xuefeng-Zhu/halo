# v4 SFT data plan and cost estimate

Written 2 December 2026, America/Los_Angeles (PT). Competition cutoff is **10 December 2026, 14:59 PT** (11:59 PM CET / 10:59 PM UTC).
This plan was approved the same evening; generation scripts live in `v4/` and the mix is built by `v4/orchestrate.py`.

Target: continue LoRA from the merged **v2** checkpoint of `Qwen/Qwen3.5-4B` (text tower), not from v3. The v2 mix is the base. New data targets ACEBench multi-turn and `error_param`, plus a format-validation fix for the Chinese parallel-call regression that appeared in v3. When2Call tool / ask / refuse behavior, short outputs, confirm-before-acting, and `escalate_to_cloud` must be preserved.

All generator and verifier text for training comes from **open models only**. No Gemma-3. No OpenAI outputs and no Mistral-native model outputs (Small, Large, etc.) in the mix; those remain test-only, including judges. Do not read, copy, or paraphrase test items from BFCL, ACEBench, When2Call, or our OOD set.

---

## Update — 2 December 2026, PT: generation moved to Mistral-hosted open models

At the user's request, v4 **generation** no longer uses Nebius Token Factory chat completions. It uses the **Mistral Batch API** (`/v1/batch/jobs`, 50% off) with only these open models:

- `zai-glm-5-3-flash` (primary secondary generator, ~40%)
- `deepseek-v4-1-flash-1017` (primary generator, ~60%)
- `zai-glm-5-3` is allowed if quality requires it, but is not the default (list price $1.40 / $4.40 per 1M, 10× Flash)

Mistral's own models and any OpenAI or Codex output stay test-only and are never submitted as generators. GLM models think: requests use `max_tokens=4096`, and only the text parts of the reply are kept (thinking/reasoning parts and `<think>` blocks are dropped).

Scripts: `projects/local-assistant/v4/`. The nohup orchestrator writes state under `/workspace/local-assistant-work/v4/` (not git) and uploads the mix to `s3://gpu-workloads-256604024085-us-west-2/local-assistant/v4/`. Hard spend cap for generation: **$25**.

**Revised generation cost (Mistral Batch, 50% off).** List prices are unchanged from the Flash rows below; batch halves them. Tools, `error_param`, and format-clean parallel are programmatic (no generation spend). Multi-turn user wording is the main API cost. A pre-submit estimate for 7,200 raw slots is about **$3–5**. Decontamination embeddings still use Nebius `Qwen/Qwen3-Embedding-8B` only (not training text), about **$0.05–0.20**. Mid total for generation + decon: **about $4–8**, range **$3–12**, still hard-capped at $25. Training and eval GPU costs in §8.2–8.3 are unchanged. Mid all-in (data + one train + one eval) is now about **$10–18**, or **$20–30** with a v4.1 retry.

---

## 1. Why v4, and why v2 is the base

On ACEBench (15 non-agent categories, zh+en overall) v2 is our best local model: **69.9**, vs v3 **64.9** and base **61.1**. API models sit at 83–85. v3 did what it was designed to do: OOD confirm/ask recovered (confirm 38.1 → 95.2, ask 45.5 → 93.9) and When2Call generation-mode refuse stayed high (full set: v3 86.3, v2 83.5). It paid for that on ACEBench, especially Chinese parallel calls and schema-precise atom categories.

| weakness | v2 | v3 | best API (range) | what goes wrong |
|---|---:|---:|---|---|
| ACEBench overall | 69.9 | 64.9 | 83–85 | gap is multi-turn, `error_param`, and (in v3) format / extra args |
| zh parallel function (n=100) | 49 | 35 | 86–95 | v3 format decode failures almost doubled (see §4) |
| en parallel function | 68 | 61 | 80–85 | same pattern, milder |
| zh user_adjust (n=116) | 58 | 60 | 70–86 | often worse than base (70); wrong values or wrong call count after the user changes the request |
| en user_adjust (n=123) | 54 | 52 | 52–60 | even API models are only mid-50s; value errors dominate |
| zh user_switch (n=101) | 56 | 50 | 70–84 | v3 dropped; value errors and leftover format issues |
| en user_switch (n=100) | 62 | 48 | 58–70 | v3 addition_args jumped (7 vs 1) |
| zh / en error_param (n=50 each) | 14 / 12 | 18 / 12 | 80–98 | we almost never *flag the bad argument*; we ask as if it were missing, or we call anyway |

v1/v2/v3 training is mostly single-turn or two-step confirm/ask. ToolACE multi-turn in the v2 mix is only 179 rows. That is why user_adjust / user_switch did not improve, and why zh user_adjust is below the untuned base. v4 adds those trajectories, and `error_param` samples, on top of the **full v2 mix**, rather than repeating v3's mistake of shrinking the v2 replay to 9,000 rows and letting 5,000 new confirm/ask rows dominate.

v3 should not be the init checkpoint: it is the one that added extra arguments on atom_* tasks (zh `addition_args` 4 → 27 overall; en 11 → 40, including 12 on atom_bool alone) and broke Chinese parallel packaging. A **small, re-linted slice** of v3 confirm/ask/escalate rows can still be replayed so OOD confirm/ask does not collapse the way it did from v1 to v2.

Training starts from `/mnt/halo/checkpoints/la-qwen35-4b-v2-merged` (or the local copy of that merge). Hyperparameters stay as in v2/v3: LoRA r=64, α=128, same target modules, lr 5e-5, cosine, warmup 10, 1 packed epoch, `max_length` 4096, packing on, batch 4 × accum 4 when memory allows.

---

## 2. Proposed mix

Counts below are **kept rows after filtering**. Generate more than this (see §6) so lint and decontamination can drop items.

### 2.1 Replay (unchanged text, already decontaminated)

| bucket | kept rows | role |
|---|---:|---|
| **Full v2 mix** (`sft_mix_v2.jsonl`) | **20,244** | Foundation: xLAM 7,000 (single 3,137 / parallel 1,390 / parallel_multiple 2,473) + ToolACE 3,000 + local 3,000 (confirm, confirmed, ask, escalate, parallel, personal, …) + When2Call 1,000 in the replay, plus v2's extra When2Call declines (2,500) and near-miss negatives (drop 1,700 / swap 1,700 / local zh+mix 344). See `results/data_stats_v2.json`. |
| **Filtered v3 behavior slice** | **2,200** | From the existing Nebius-generated v3 rows only (DeepSeek / GLM / Kimi). Re-run the new format lint (§4). Prefer rows that already carry a `verified` flag or that an open-model cross-check agrees with. Keep confirm, confirmed-yes, ask, escalate, local_easy, no_tool; drop rows with unknown params, invented args, or failed AST/XML round-trip. Do **not** bring in Mistral or GPT text (those were filter-only and must stay out of the mix). |

The full v2 mix already contains the When2Call regression set (3,017 decline + 483 ask in the 20,244, plus 3,744 near-miss no-call rows). That is 7,244 explicit “do not call the obvious wrong tool” rows, ~36% of v2. After adding new data, “no-call” rows stay around 30% because `error_param` gold is also no-call (see §2.2).

### 2.2 New data (zh + en + mix)

Language target for new rows: **en 55% / zh 25% / mix 20%**. Slightly more Chinese than v3 (which was 18% zh in the new rows) because the format bug showed up hardest on zh parallel.

| bucket | kept rows | gold behavior | how it is built |
|---|---:|---|---|
| `mt_user_adjust` | **2,200** | After a first successful call and a tool result, the user changes a constraint (time, place, quantity, one argument, “actually make it X”). The model issues a **new** call with the updated arguments, not the old ones. 2–4 user turns. Some turns are parallel. | Fresh tools (new `v4/tools_v4.json`, same style as `v3/gen_tools.py`) plus our 23 local phone tools. LLM writes the user utterances and harmless synthetic tool results; the calls themselves are schema-checked and, where possible, filled from a programmatic skeleton so format is clean. |
| `mt_user_switch` | **1,800** | After the first task (or mid-task), the user switches topic or tool (“forget that, now do Y”, “also, different thing”). The model must not reuse the previous tool or arguments. | Same generator family. Include a slice where the new request is incomplete (ask) or not covered (short refuse / `escalate_to_cloud` / no_tool), so switch does not teach “always call”. |
| `error_param` | **2,200** | The user gives a **complete** request, but one (sometimes two) arguments violate the schema: bad enum, wrong type, out-of-range number, malformed id or date, mutually exclusive options, or a value the tool cannot accept. Gold: **one or two short sentences that name the bad argument and why**, and **no tool call**. This is not “ask” (a required field is missing) and not “refuse” (no tool fits). | **Mostly programmatic:** start from a valid call on our tools or new v4 tools, corrupt one field in a controlled way, and attach a short flag template in en/zh/mix. Optional LLM paraphrase of the flag text only, then re-lint. A smaller LLM-authored tail (~20%) adds variety, under the same lint. |
| `parallel_clean` | **1,000** | Two or more independent calls in one turn, especially with Chinese values, nested objects, and lists. Gold is strictly valid Qwen XML that also round-trips through an ACEBench-style AST parse. | **Mostly programmatic** (extend `local_scenarios.py` and/or template over new v4 tools). LLM may propose surface phrasing, not the call markup. |

**v4 mix total: about 29,600 rows** (20,244 + 2,200 + 2,200 + 1,800 + 2,200 + 1,000).

Share of new + filtered-v3 rows is about 31%. “No-call” rows after the add: 7,244 from v2 + 2,200 error_param + leftover v3 no_tool ≈ 9,500 / 29,600 ≈ 32%, close to v2. Multi-turn new rows are ~13.5% of the mix, enough to move ACEBench user_adjust / user_switch without washing out When2Call.

Do not add GRPO in this pass. If v4 evals are clean and time remains after a possible v4.1 SFT fix, GRPO can be considered later; it is optional and risky this close to the cutoff.

---

## 3. Multi-turn design (user_adjust and user_switch)

Trajectory shape (OpenAI-style `messages` + `tools`, same row format as v1–v3):

1. System prompt: on-device assistant, local time, a small profile, confirm-before-acting for send / delete / pay / share-location. Same policy as `local_scenarios.py` / v3.
2. User requests task A (complete enough to call).
3. Assistant calls the right tool(s), **no preamble**, Qwen tool-call format.
4. Tool role returns a short, synthetic, self-contained result (never a real API, never a test-set result).
5. User either **adjusts** A or **switches** to B.
6. Assistant responds to the *latest* user turn: updated call, ask, confirm, flag, refuse, or escalate as appropriate.

Constraints:

- 2–4 user turns. A minority (about 20%) has three or four user turns (adjust, then switch, or two adjustments).
- Adjustments must change a value that appears in the next call. If the user changes the date, the new call's date param must change; a copy of the first call is a lint failure.
- Switch items must change tool or task family. Re-calling the previous tool for the new request is a lint failure unless the same tool truly still applies (rare; those are labelled adjust, not switch).
- Consequential tools still require confirm before the first execution, including after a switch to a payment or send.
- Keep gold assistant text short (see §5). Empty `<think></think>` only, consistent with `enable_thinking=False`.
- Domains are everyday device and app tasks (calendar, travel, food, home, payments, messages, files, health appointments, and the new v4 tool families). **Invent tool names and schemas.** Do not use ACEBench, BFCL, When2Call, or OOD tool names, and do not use their prompts as few-shot examples.

This is aimed at ACEBench `normal_multi_turn_user_adjust` and `normal_multi_turn_user_switch` (zh and en). Failures there for v2/v3 are mostly `value_error` (the new constraints were not applied) and `wrong functions number` / `function_mismatch` (old call repeated, or the new topic missed). Format errors are secondary on these categories except zh user_switch for v2 (10 `wrong_output_format`).

---

## 4. v3 Chinese parallel format errors, and the fix

### 4.1 Diagnosis (from `results/acebench/analysis/error_details.json` and `error_types.json`)

On zh `normal_single_turn_parallel_function` (100 items) v2 scored 49, v3 scored 35. Failures: 51 vs 65. The model still *tries* to call (output_kinds: 97–98 “call” out of 100); the drop is not “it refused to call”.

| error type (zh parallel) | v2 | v3 | notes |
|---|---:|---:|---|
| `wrong_output_format` | 15 | **28** | the regression that matters |
| of which AST-decode failures with a raw call string | 13 | **20** | ACEBench could not parse the packaged calls |
| of which no parse at all (no raw, no `model_result`) | 2 | **8** | empty or completely unusable packaging |
| `wrong functions number` | 14 | 15 | roughly unchanged |
| `value_error` (incl. string) | 16 | 15 | roughly unchanged |

The 20 v3 AST-decode failures look like a Python-call list such as `[fn(arg=...)]` that does not parse. Generalized reasons (no item text): mismatched `]` vs `(`, `)` vs `{`, `}` vs `[` or `(`, generic `compile` failures (8 in v3 vs 2 in v2), one leading-zero integer literal, one unterminated string. Several strings also have unbalanced parentheses or braces. A few wrap a Python call inside a JSON object (`[{"fn(...)}]`), which is the wrong packaging.

English parallel shows the same bug, milder: `wrong_output_format` 4 (v2) → 10 (v3).

This is consistent with v3's mix: xLAM / ToolACE parallel replay shrank (v2 has 7k xLAM including 3,863 parallel-ish rows; v3 replayed only 3,151 xLAM), and new v3 rows were almost all confirm/ask/direct text-and-single-call. Lint kept 4,457 of 5,360 raw v3 scenarios but did **not** require that tool calls survive an AST/XML round-trip, and the Mistral verifier truncated (~2,630 verdicts became `action=None`), so **all 4,443 lint+decon scenarios were trained on**. Loose or slightly broken call markup in that pool is a plausible teacher for the format regression. The `addition_args` jump on atom_* tasks is the same story: the lint dropped only 9 `unknown_param` rows, and extra keys still leaked into training.

### 4.2 Validation and filtering (apply to every new or replayed-v3 row that contains a tool call)

Extend `v3/build_v3.py` lint (do not weaken it) with a dedicated format gate:

1. **XML / structured parse.** Assistant tool calls must parse as Qwen `<tool_call><function=name><parameter=key>value</parameter>…</function></tool_call>` (one or more `function` blocks) or as well-typed `tool_calls` in the messages JSON. Unbalanced tags, extra text inside the call block, markdown fences, or fullwidth punctuation in JSON values fail.
2. **Schema gate.** Tool name is in the offered set; every required arg is present; **no unknown args** (this is the `addition_args` fix); types and enums match; string params stay strings (same rule as the BFCL parser fix in METHODS §4.1); no invented `*_id` values; dates resolve against the stated “now”.
3. **AST / JSON round-trip.** Arguments must `json.loads`/`json.dumps` cleanly. A Python-AST packaging of the call list, in the style ACEBench's grader expects, must `ast.parse` successfully. Reject leading-zero unquoted integers, unquoted NaN/Infinity, and trailing commas.
4. **Parallel packing.** If gold has N>1 calls, the rendered form must contain N function blocks, not one mashed call and not a JSON-wrapped Python call. Independent calls stay independent.
5. **Policy gate.** `error_param` and When2Call-style refuse/ask rows must contain **zero** tool calls. Confirm rows must ask and restate a detail, no call. After “yes”, the call must match the confirmed details.
6. **Multi-turn gate.** The last assistant turn must reflect the last user turn (adjusted args, or a new tool after a switch). Copying the previous call is a drop.
7. **Length.** No preamble before a call. Flag / ask / confirm / refuse gold is at most two short sentences. `escalate_to_cloud` carries only `reason`.
8. **Language.** en / zh / mix labels must match the user text (same checks as v3).

Drop, do not repair, model-written call markup that fails (1)–(4). Programmatic skeletons can be auto-repaired before they are written. Keep a `lint_stats` JSON in the same shape as v3.

---

## 5. Behaviors that must not regress

| behavior | how v4 keeps it | eval gate |
|---|---|---|
| When2Call refuse ~85%, plus ask and tool | Full v2 mix (3,017 declines, 3,744 near-miss, 483 ask) plus 2,200 error_param no-call rows | Generation-mode 600-item slice and full MCQ. Refuse should stay near v2/v3 (v3 full-set 86.3 / 600-set 89.0; v2 83.5 / 86.5). A drop of more than about 3 points on refuse or overall acc is a v4.1 trigger. |
| Confirm-before-acting | v2 local confirm/confirmed + 2,200 filtered v3 confirm rows | Local 210 + OOD confirm |
| Ask when required args are missing | v2 ask + v3 ask slice; keep this **distinct** from error_param (missing vs invalid) | Local ask, ACEBench `special_incomplete`, When2Call ask |
| `escalate_to_cloud` only when needed | v2 escalate + local_easy, plus filtered v3 | Local escalate P/R, OOD, ACEBench is not the test for this |
| Short outputs | Gold has no preamble; length cap in lint | Mean tokens on local / BFCL / When2Call should stay in the v2/v3 range (~34 local, ~78 BFCL, short When2Call replies) |

error_param training must not teach the model to “flag” ordinary missing-argument cases, or to refuse when a valid tool exists. Contrast items already exist in the v2 mix (direct / ask / decline). Lint will drop any error_param row whose user text simply omits a required field.

---

## 6. Generators, oversampling, and the pipeline

### 6.1 Models (Mistral-hosted open models, Batch API)

Updated 2 December 2026, PT. Chat generation uses the Mistral Batch API. Prices are official Mistral list rates in USD per 1M tokens (input / output / cached input); **batch is 50% off**.

| model | input | output | cached in | role |
|---|---:|---:|---:|---|
| `deepseek-v4-1-flash-1017` | $0.30 | $1.20 | $0.007 | Primary generator (~60%) |
| `zai-glm-5-3-flash` | $0.15 | $0.50 | $0.03 | Secondary generator (~40%); `max_tokens` 4096, text parts only |
| `zai-glm-5-3` | $1.40 | $4.40 | $0.14 | Allowed if Flash quality is poor; not the default |
| `Qwen/Qwen3-Embedding-8B` (Nebius) | $0.01 | — | — | Decontamination embeddings only, not training text |

Do not use Gemma-3. Do not use OpenAI or Mistral-native models (Small, Large, etc.) for generation, paraphrase, or verification of training items. After the 50% batch discount, blended Flash generation is about **$0.12 / 1M input and $0.46 / 1M output** at a 60/40 DeepSeek/GLM mix.

For programmatic `error_param` and `parallel_clean` rows, the gold calls and most flag sentences are written by code. An optional GLM/DeepSeek pass may paraphrase the flag or the user wording; the call markup stays code-owned.

### 6.2 Pipeline

Reuse the v3 stages, with a wider decontamination set and the new format gate. Tentative layout: `projects/local-assistant/v4/` (`gen_tools.py`, `gen_items.py`, `build_v4.py`, `nebius.py`).

1. **Tools.** ~200 new tools across fresh domains, names not in v1 local tools, v3 tools, OOD, BFCL, or ACEBench; param-name Jaccard < 0.6 vs OOD (same as v3).
2. **Generate** oversampled slots (see table). Never put test prompts in the generator context.
3. **Lint + format gate** (§4.2).
4. **Decontaminate** (§7).
5. **Cross-check** LLM-authored policy rows: the other Flash model, blind, JSON verdict only (agree / disagree + reason). Its text is a filter, never a training target. Programmatic rows get the lint only, plus a 10% audit by the other model. **Keep agrees; drop disagrees.** Do not repeat v3's “keep everything because the verifier truncated”.
6. **Render** to `sft_mix_v4.jsonl` (v2 full + filtered v3 + new), write `results/data_stats_v4.json`.
7. **Spot-check** ~40 rows by hand (adjust, switch, error_param, parallel zh, confirm) before training.

### 6.3 Oversample (raw slots → expected kept)

v3 lint kept 83% (4,457 / 5,360) before a weak verifier. Multi-turn and a hard format gate will keep less. Assume **~55% keep** on LLM multi-turn after lint + decon + agree, **~70%** on LLM error_param tails, and **~85%** on programmatic rows.

| bucket | raw slots to generate | expected kept |
|---|---:|---:|
| mt_user_adjust | 4,000 | 2,200 |
| mt_user_switch | 3,200 | 1,800 |
| error_param (programmatic + paraphrase) | 2,600 | 2,000 |
| error_param (LLM tail) | 400 | 200 |
| parallel_clean (programmatic) | 1,200 | 1,000 |
| filtered v3 (from 4,443 existing scenarios) | — | 2,200 |
| **new generation total** | **~11,400** | **~7,200 new + 2,200 v3 slice** |

If keep rates are worse, generate a second wave rather than loosening the gate.

---

## 7. Contamination check

Extend `Decon` in `build_data.py` (v3 already does BFCL 8-gram + OOD embedding). v4 must also index **ACEBench** (zh and en, every category on disk, including agent if present), the official **When2Call test** (MCQ and generation prompts), and our **OOD** user turns.

A candidate user turn (and, for multi-turn, every user turn in the row) is dropped if any of these hit:

1. Exact stripped match against any test prompt.
2. Normalised (`[a-z0-9]+`, as in METHODS §2.3) match, with at least four tokens.
3. Shared word **8-gram overlap ≥ 50%** with any test prompt (existing BFCL rule, now applied to all four test sources).
4. Embedding cosine **≥ 0.85** vs any OOD, ACEBench, or When2Call test user turn (Qwen3-Embedding-8B, same threshold as v3 OOD). Log mean / p95 / max as in `decon_stats.json`.
5. Tool-name collision with OOD, ACEBench, or BFCL tools, or a param-name Jaccard ≥ 0.6 vs an OOD tool (already used when *designing* tools; apply again at item level).

Also drop near-duplicates inside the new pool (normalised user turns + sorted tool names), as v1 did.

**Never** use test items as few-shot examples, paraphrases, or “style” seeds. Generator prompts may describe the *behavior* (adjust, switch, flag an invalid argument) in our own words.

---

## 8. Cost and time

All dollar figures are estimates. Generation prices are Token Factory list prices. GPU prices use the repo's documented **ml.g5.xlarge ≈ $1.41/h** in us-west-2, and public SageMaker on-demand rates (us-east-1 list, November 2026; us-west-2 is typically similar): **ml.g6.xlarge ≈ $1.13/h** (L4 24 GB), **ml.g6e.xlarge ≈ $2.61/h** (L40S 48 GB, listed for reference). The current SageMaker IAM user can submit training jobs **only on `ml.g5.xlarge` or `ml.g6.xlarge`**. Modal credits are gone. Prefer **ml.g6.xlarge** for cost if the 4B LoRA fits; otherwise ml.g5.xlarge (already used for ACEBench and When2Call).

### 8.1 Generation and filtering (Mistral Batch, updated 2 December 2026, PT)

Blended Flash price **after the 50% batch discount**, 60% DeepSeek / 40% GLM: **$0.12 / 1M input, $0.46 / 1M output**.

| step | notes | cost |
|---|---|---:|
| New tool schemas (~200) | programmatic, no API | $0 |
| Multi-turn generation, 7,200 raw slots (user wording only; calls are skeletons) | pre-submit estimate ~$3–5 | **~$3–5** |
| error_param + format-clean parallel | programmatic gold, no API | $0 |
| Filtered v3 slice | existing Nebius rows, re-linted, no new generation | $0 |
| Embeddings for decon (Nebius Qwen3-Embedding-8B) | ~15–40k short texts at $0.01 / 1M | **$0.05–0.20** |
| Retry / second-wave buffer, if keep rate is low | only if under the $25 cap | **~$2–4** |
| **Generation + filter total** | hard cap **$25** | **~$4–8** mid (range **$3–12**) |

Kimi is not in this budget. A full Flash-vs-Flash policy re-check is optional and only runs if spend is still well under the cap after generation; the default path is programmatic gold + the format gate + decontamination.

### 8.2 Training (SageMaker g5/g6 or EC2; merged checkout)

The work branch already contains the Hopper workaround (**merge `a6ee27a3`, tip `db5cca3f2`** — FLA gated backward runs in PyTorch where Triton 3.4–3.7 is unsafe on H100/H200). **Training must use this merged checkout.** On g5/g6 (Ampere/Ada 24 GB) the Hopper Triton bug may not apply, but FLA backward still has to run; do a **one-step smoke job** before the full epoch.

v2 was 20,244 rows, 222 steps, ~18 minutes train+merge on 1×H100 (Modal, ≈ $2–2.5 plus evals). v4 at ~29,600 rows, with longer multi-turn rows, is about **27–30M packed tokens ≈ 410–450 steps**. On H100 at 5.2 s/step that is ~35–40 minutes plus merge. On a 24 GB A10G/L4, expect roughly 3–4× that, and a possible batch cut (4 → 2 or 1, accum raised to keep ~16 packed sequences/step).

| item | time (estimate) | cost |
|---|---|---|
| Smoke train (few steps, OOM check) on ml.g6 or ml.g5 | 15–25 min incl. image start | $0.30–0.60 |
| Full v4 train + merge, one epoch | 2–4 h on 24 GB; ~1 h if a single H100 EC2 box is available | **$2.50–5.50** on g5/g6; an 8×H100 `p5` box is not worth it for this job |
| GGUF Q4_K_M export (CPU or the same job) | 15–30 min | included or +$0.30 |
| **One training cycle** | | **~$3–6** |
| Optional v4.1 retrain | same again | **+$3–6** |

Memory risk: v1–v3 trained on 80 GB H100. A 4B LoRA at seq 4096, batch 4, with GatedDeltaNet, may OOM on 24 GB. If it does, drop `per_device_train_batch_size` and raise `gradient_accumulation_steps`. If an EC2 H100/H200 is used instead, it must be the merged checkout.

### 8.3 Eval plan for v4 (and GPU cost)

Eval v4 only; v2/v3/base numbers are already in the repo. Same prompts and graders as before. API model outputs stay test-only.

| eval | what | GPU time (cached llama.cpp build) | GPU $ | other $ |
|---|---|---|---:|---:|
| When2Call MCQ **full** (3,652) | official log-prob MCQ, no judge | ~29 min score + start, ≈ 40–50 min | $0.80–1.20 | 0 |
| When2Call generation **600** | same 200/200/200 slice as the existing table | ~7–10 min (one GGUF) | $0.15–0.25 | Terra judge, test-only, ~$0.50–0.70 |
| ACEBench 15 non-agent cats, zh+en | official `eval_main.py` | ~18–20 min | $0.45–0.70 | 0 |
| Regression: local 210, OOD 323, BFCL AST (optional but recommended) | same harness as METHODS | ~30–45 min | $0.50–1.00 | 0 |
| **One eval cycle** | | ~2–3 h wall if sequential on one box | **~$2.00–3.20** | **~$0.60** judge |

Do not wait on a full 3,652 When2Call generation-mode run to decide on v4; the 600-slice was a stable ranking. A full generation run can follow if time remains (~$0.55 GPU + ~$1–2 judge).

Pass criteria vs v2 (must not break the headline story):

- When2Call gen-600 overall acc ≥ ~79, refuse ≥ ~83.
- ACEBench zh+en overall **strictly above v2's 69.9**, with visible lifts on error_param (target mid-40s or better; 80 is the API ceiling, not a 4B promise) and user_adjust / user_switch (at least back to base on zh adjust, and a clear gain on switch).
- zh parallel at least back to v2 (49), hopefully higher; `wrong_output_format` should fall.
- Local 210 stays at or near 100; OOD confirm/ask should stay far above v2 (38 / 45), even if below v3's 95 / 94.

If When2Call drops or zh parallel stays broken, ship a **v4.1** with more v2/When2Call replay or a tighter format filter, not a bigger new-data dump.

### 8.4 Total

| | mid estimate | with v4.1 + buffer |
|---|---:|---:|
| Generation + decon (Mistral Batch + Nebius embeddings) | $6 | $12 |
| Train (+ smoke, GGUF) | $4 | $10 |
| Eval + Terra judge | $3 | $7 |
| **Total** | **~$13** | **~$25–30** |

---

## 9. Timeline to 10 December 2026, 14:59 PT

Times are America/Los_Angeles. This plan is the 2 December deliverable; generation starts only after we agree to follow it.

| when | work | buffer |
|---|---|---|
| **2–3 Dec** (tonight / Wednesday) | Implement `v4/` tools, generators, format lint, decon against all four test sources. No training data written until the scripts and a dry-run lint on fixtures look right. | If this slips, start generation first thing 3 Dec. |
| **3–4 Dec** | Generate, lint, decon, cross-check, render `sft_mix_v4.jsonl`, hand spot-check. Smoke train on ml.g6 or ml.g5. | Second-wave generation if keep rate is low. |
| **4–5 Dec** | Full train from v2-merged, merge, Q4 GGUF, push checkpoint to the usual volume / S3 (do not commit weights). | OOM fallback: smaller batch, restart. |
| **5–6 Dec** | Eval suite: When2Call MCQ full, W2C gen 600, ACEBench, plus local/OOD/BFCL if the first three look good. | Overnight SageMaker jobs. |
| **6–7 Dec** | Read results. If a gate fails, v4.1 mix tweak and one retrain + re-eval. If it passes, freeze the checkpoint. | Do not start a third train after 7 Dec. |
| **8–10 Dec** | **Submission window, leave this clear.** Writeup (FINDINGS + METHODS update, HF Space or equivalent), `competition/SUBMISSION.md` + `submission.yaml` (correct model id `Qwen/Qwen3.5-4B`, numbers only from runs we can point to), upload model + dataset to HuggingFace, GGUF, public fork on branch `work`, X post if required, `base_commit` / artifact checks from AGENTS.md. Cutoff **10 Dec 14:59 PT**. Nothing pushed after that counts. | Aim to have the public fork content in by the **9 Dec** evening so the 10th is only fixes. |

---

## 10. Main risks

1. **24 GB training OOM or very slow GatedDeltaNet backward** on ml.g5/g6. Mitigate with a smoke job, smaller batch, and the merged checkout if we move to H100/H200 EC2.
2. **When2Call refuse drops** if new multi-turn “always call” data outweighs declines. Mitigate by keeping the full v2 mix, adding error_param no-call rows, and holding a v4.1 replay boost in reserve.
3. **OOD confirm/ask regresses** if the filtered v3 slice is too small or too aggressively dropped. Watch the OOD eval before freezing.
4. **error_param confuses “ask” and “flag”.** Contrast with missing-arg items and lint the distinction.
5. **Contamination** if a generator invents something too close to ACEBench. The expanded decon is mandatory; do not put test items in prompts.
6. **Verifier quality without Mistral/GPT.** Flash-vs-Flash plus a hard programmatic gate is the policy-compliant substitute; it will drop more rows, which is acceptable.
7. **Calendar.** Eight days, one of which must stay empty for the submission. One failed train or a late SageMaker queue eats the v4.1 day.

---

## 11. What this document is not

This is not permission to start training or to spend beyond the $25 generation cap. Generation of the mix was approved on 2 December 2026, PT, on Mistral-hosted open models via Batch. No test item text is reproduced here. No secrets are included.
