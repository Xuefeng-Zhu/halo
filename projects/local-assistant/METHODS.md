# Experiment methods — on-device personal assistant (Halo ft-hf)

This document describes every experiment method used for the Halo competition **ft-hf** track work in `projects/local-assistant/`. Claims below are taken from the code, configs, and committed files under `results/`. Paths are relative to this directory unless noted. Training and GPU evaluation run on **Modal 1×H100** with Halo / `whitehalo` **1.3.0**. The base model is **Qwen/Qwen3.5-4B** (hybrid GatedDeltaNet; text tower only).

A companion overview and the v1 result tables also live in [README.md](README.md). Regenerate those tables from `results/` with `python make_tables.py`.

---

## 1. Goal and capabilities

The target is an **on-device personal assistant**: a 4B model that stays on the phone, calls local tools accurately, and stays concise.

Capabilities trained and tested:

- **Accurate tool calls** — correct tool name, required arguments, and types; several independent calls in one turn when needed (parallel).
- **Confirm before consequential actions** — `send_email`, `send_message`, `delete_file`, `make_payment`, and `share_location` must not be executed until the user has confirmed. The assistant should show the details and ask. After a “yes”, it should make the call (`confirmed`).
- **Ask when arguments are missing** — a short clarifying question, no tool call.
- **Multi-step tasks** — look something up first (calendar, contacts, files, weather), then act on the tool result, including conditional follow-ups.
- **Chinese, English, and mixed zh–en** — about 30% of local synthetic items are Chinese or mixed (`lang` is `en` with probability 0.70, `zh` with 0.18, `mix` with 0.12).
- **Personal context** — resolve “my mom”, “home”, etc. from a small profile in the system prompt (mom, dad, wife/partner, boss, sister; home and work addresses; current local time).
- **Know when to ask for help** — call `escalate_to_cloud` (with a `reason` enum: `long_document`, `complex_reasoning`, `coding`, `fresh_information`, `no_local_tool`) only when the task is beyond a 4B on-device model or its tools. Easy items that offer the same tool must be handled locally (the `local_easy` / over-escalation check).
- **Token efficiency** — training targets have no preamble before calls; `escalate_to_cloud` carries only `reason` (an optional `note` exists in the schema but is not used in gold). We report mean output tokens on every eval.

Competition-oriented targets (see README): beat **Qwen3.5-9B** on BFCL AST overall, **parallel ≥ 85%**, **irrelevance ≥ 90%**, and short outputs. A 27B run is a ceiling, not a deployable candidate. **Gemma-4-E4B-it** is a same-size competitor baseline.

---

## 2. Training data

Builder: `build_data.py`. Output (Modal volume `halo-runs`, `/mnt/halo/data/local-assistant/`, also built locally under `/workspace/local-assistant-work/data/`): `sft_mix.jsonl`, `local_assistant_test.jsonl`, `data_stats.json` (copied to `results/data_stats.json`).

Row format: `{"messages": [...OpenAI tool-call shape, arguments as JSON text...], "tools": "<JSON list>", "source", "category"}`. Halo parses arguments into the mapping the Qwen3.5 chat template needs. The hub template renders tools as XML and writes an empty `<think></think>` before each reply after the last user turn, which is what evaluation with `enable_thinking=False` continues from.

### 2.1 Sources

Nothing from BFCL is trained on. **APIGen-MT is not used** (non-commercial licence).

| source | licence | raw in `data_stats.json` | BFCL-contaminated dropped | near-duplicate dropped | clean | in the mix |
|---|---|---|---|---|---|---|
| [xLAM-60k](https://huggingface.co) function-calling (`xlam_function_calling_60k.json`) | cc-by-4.0 | 60,000 | 152 | 440 | 59,408 | 24,000 (55% multi-call) |
| ToolACE (`ToolACE/data.json`) | apache-2.0 | 10,364 | 4 | 3 | 10,357 | 10,357 |
| When2Call SFT (`When2Call/train/when2call_train_sft.jsonl`) | cc-by-4.0 | 15,000 | 3 | 163 | 14,834 | 3,500 (1,788 decline / 1,712 ask) |
| local synthetic (`local_scenarios.py`, `generate(8000, "train", seed=1234)`) | this project | 8,000 | 0 | 2 | 7,998 | 7,998 |
| **total in mix** | | | | | | **45,855 rows** |

ToolACE’s 10,364 “raw” count is after the loader already dropped unparseable or overly long (>1,500 character) assistant turns (the README notes 936 such drops). xLAM rows are labelled `xlam_single` / `xlam_parallel` / `xlam_parallel_multiple`. The mix **keeps every multi-call xLAM row first** (parallel was the 4B’s weak spot), then fills with singles so that 55% of the 24,000 xLAM rows are multi-call (`n_multi = min(len(multi), int(n_xlam * 0.55))`). When2Call is classified as `w2c_ask` if the assistant text contains `?`, otherwise `w2c_decline`.

Rendered size is **~35M tokens**: packing uses `max_length=4096` and 16 packed rows per optimizer step, and one epoch is 540 steps, so \(540 \times 16 \times 4096 = 35{,}389{,}440\) tokens.

Local synthetic categories in the mix: single 1,547, multistep 998, parallel 1,194, confirm 780, personal 688, confirmed 587, local_easy 523, escalate 469, ask 421, home 400, no_tool 391. Languages in the 7,998 clean local train rows: en 5,568 / zh 1,459 / mix 971.

### 2.2 Local template generator (`local_scenarios.py`)

23 phone tools: `create_calendar_event`, `list_calendar_events`, `create_reminder`, `set_alarm`, `set_timer`, `create_note`, `search_email`, `draft_email`, `send_email`, `send_message`, `make_phone_call`, `get_contact`, `search_files`, `delete_file`, `get_weather`, `play_music`, `make_payment`, `get_current_location`, `navigate_to`, `share_location`, `set_device_state`, `set_thermostat`, `escalate_to_cloud`.

The system prompt states that the assistant runs on the device, gives local time and the user profile, and requires confirmation before send / delete / pay / share-location.

**25% template hold-out.** Every phrasing list (and small pool) is split by index: `hold = max(1, round(k / 4))` if `k >= 4` else 1. The train split samples indices `[0, k - hold)`; the test split samples `[k - hold, k)`. Test prompts therefore never share a surface template with training prompts, but they use the **same tool schemas and style** (see §8).

Train category weights (`TRAIN_W`): single 0.20, parallel 0.15, multistep 0.13, confirm 0.10, personal 0.08, confirmed 0.07, escalate 0.06, local_easy 0.06, home / ask / no_tool 0.05 each. The test split ignores `n` and uses a fixed quota (see §4.2); each multistep scenario yields two test items (`multistep_first`, `multistep_next`).

### 2.3 BFCL decontamination and near-duplicates

Class `Decon` in `build_data.py` indexes every user prompt in BFCL v4 (`BFCL_v4_*.json` under the `bfcl-eval` data directory). A training user turn is dropped if:

1. the raw stripped text equals a BFCL prompt, or
2. it has at least four normalised word tokens and the joined normalised form equals a BFCL prompt, or
3. it shares **≥ 50% of its word 8-grams** with one BFCL prompt (max shared 8-gram count / number of 8-grams in the candidate).

Normalisation keeps only `[a-z0-9]+`. After decontamination, near-duplicates are dropped when the pair *(normalised concatenation of user turns, sorted tool names)* has been seen already.

### 2.4 Data-provider policy

Decided for this project (not a Halo rule):

- **OpenAI and Mistral outputs are test-only.** They must never enter a training mix. This follows OpenAI’s terms and keeps the OOD set from leaking into SFT.
- **Nebius-hosted open models** may be used later to generate *training* data.
- **White Circle** is reserved for a later safety judge (`WHITECIRCLE_API_KEY`), not for SFT labels.
- **Firecrawl** is optional and is used only to ground a few *test* tool schemas in public API docs (see §5), or later as a demo web tool — not as training text.

v1 training data is entirely open licensed sources plus the programmatic local generator. No partner-API completions were used to train v1.

---

## 3. Training

Config: `configs/sft-qwen35-4b-tools-lora.yaml`. Driver: `train_modal.py` (Modal app `halo-la-sft`, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `whitehalo==1.3.0`). **tilelang** is installed in the image so FLA’s GatedDeltaNet backward runs on Hopper (FLA otherwise refuses the backward with Triton 3.4–3.7.0; torch/triton are pinned so the install cannot swap them).

### 3.1 LoRA and hyperparameters (v1)

- Model: `Qwen/Qwen3.5-4B`, `text_only_model: true` (vision tower dropped; export is `Qwen3_5ForCausalLM`).
- LoRA **r=64, α=128, dropout=0.0** on attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`), GatedDeltaNet (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`), and MLP (`gate_proj`, `up_proj`, `down_proj`).
- Packing on, `max_length` 4096; `per_device_train_batch_size` 4, `gradient_accumulation_steps` 4 → **16 packed rows / step (~65k tokens)**.
- 1 epoch = **540 steps**; `learning_rate` 1e-4, cosine, `warmup_steps` 20, `weight_decay` 0, gradient checkpointing (`use_reentrant: false`), `attn_implementation: flash_attention_2`.
- `test_size: 0.01` for in-training eval; `eval_steps` 100; `save_steps` 200 (`save_total_limit` 2, `save_only_model: true`). Logging every 5 steps and at the first step.
- Chat template: left unset so the bundled Qwen3.5 hub template is used (same render vLLM serves). Generation in all evals uses **`enable_thinking=False`**.

Adapter output: `/mnt/halo/checkpoints/la-qwen35-4b-lora-v1`. Merged with Halo `scripts/after_training/merge_peft_adapters.py` → `/mnt/halo/checkpoints/la-qwen35-4b-v1-merged` (loads in vLLM and llama.cpp).

### 3.2 Server-side runs and interruptions

`train_and_merge` is a **server-side** driver (`train_sft.remote` then `merge.remote`) so a frozen or killed local client cannot cancel the run. Deploy with `modal deploy train_modal.py`, then `modal.Function.from_name("halo-la-sft", "train_and_merge").spawn(...)`. `resume=True` sets `resume_from_checkpoint=True` and tightens `save_steps` to 100.

The v1 run was interrupted twice (box freeze → Modal cancelled the attached client at step ~220 and ~249). It was resumed from `checkpoint-200`. The final leg was spawned server-side.

### 3.3 Loss curve and cost

Full logged curve: `results/train_v1_loss.json` (step, train loss, learning rate; eval loss every 100 steps and at 540).

Mean logged train loss (from that file): steps 1–50 **0.123** → 50–150 **0.081** → 150–300 **0.066** → 300–450 **0.067** → 450–540 **0.073**. First logged loss **0.246** (step 1). Eval loss: **0.0939 @100 → 0.0951 @200 → 0.0868 @300 → 0.0838 @400 → 0.0829 @500 → 0.0829 @540**.

The trainer’s end-of-run summary for the **final resumed segment** reported `train_loss` **0.0678** (≈0.068) and `train_runtime` **1772 s** at `train_steps_per_second` 0.192 (~5.2 s/step for that leg). Wall time across the successful epoch is about 4.9–5.2 s/step on 1×H100, plus the two cancelled legs. Dollar cost was not written into the repo; compute was 1×H100 for one packed epoch (540 steps, ~44–47 minutes of successful GPU time) plus the interrupted legs.

### 3.4 v2 — fixing irrelevance (done)

v1 **regressed BFCL irrelevance** 91.7% → 84.6% (37/240 items called a near-miss tool; the mix is call-heavy). v2 is a
**continued LoRA** from the merged v1 checkpoint (`build_v2.py`, `configs/sft-qwen35-4b-tools-lora-v2.yaml`):

- **Near-miss negatives, 3,744 rows** — a real request paired with tools that look related but cannot do it; gold is a short
  plain-text reply, no call. **drop** 1,700 (xLAM/ToolACE single-call request with the needed tool and close-named siblings
  removed from its own tool set), **swap** 1,700 (request paired with another row's tool set, word-overlap Jaccard 0.12–0.5,
  needed name excluded), **local_zh** 344 (Chinese / mixed local rows with the needed tool family removed, no escalate tool).
- **2,500 extra When2Call declines** not used in v1 (BFCL-decontaminated).
- **Replay of the v1 mix, 14,000 rows** (xLAM 7k, ToolACE 3k, local 3k, When2Call 1k). Total 20,244 rows.
- Same LoRA (r64/α128, attention + GatedDeltaNet + MLP), lr **5e-5**, warmup 10, 1 packed epoch = **222 steps**; ~18 min
  train + merge on 1×H100, spawned server-side. Eval loss 0.0797 @100 → **0.0784** @222 (`results/train_v2_loss.json`).
- Cost ≈ $2.5–3 (training ≈ $2–2.5, BFCL + local evals ≈ $0.4).

Result: BFCL overall 90.36 → **91.58**, irrelevance 84.6 → **91.2**, parallel 93.0 → 93.5, mean tokens 79.6 → 78.1; local
210-item set stays 100%. On the later OOD set (§5) v2 **regressed** vs v1: overall 84.2 → 78.3, confirm 76.2 → 38.1 (it
executed transfer_money / request_ride / schedule_meeting without asking), ask 60.6 → 45.5; it gained no_tool 91.9 → 100.
Likely cause: ~6k "answer in text, never call" rows plus replay taught "act or decline", and nothing in v1/v2 data covered
bookings, rides or meetings as consequential actions.

### 3.5 v3 — confirm-before-acting and clarifying questions on unseen tools (done)

Motivation: on the OOD set v2 lost confirm (38.1) and ask (45.5). v3 is a **continued LoRA from the merged v2** (keeps v2's
irrelevance fix; v1 would need the near-miss work redone) on new synthetic data plus replay (`v3/`,
`configs/sft-qwen35-4b-tools-lora-v3.yaml`).

**Data generation (Nebius Token Factory; nothing from OpenAI/Mistral enters training text; OOD items are never read as data)**
1. `v3/gen_tools.py` — DeepSeek-V4.1-Flash designs **175 new tools** (102 consequential) across 36 app domains (P2P payments,
   bill autopay, train/bus tickets, check-in/seats, hotels, cinema, restaurant holds, grocery checkout, returns, subscriptions,
   e-bikes, EV charging/parking, team invites, email folders, family group chat, social posts, cloud-drive sharing, contacts,
   photo albums, home security, appliances, garden, pharmacy, doctors, gym classes, pet/home services, donations, trading,
   gift cards, live location, visas, school, library, car service, flashcards, read-only news). Names must not be any OOD or
   v1 tool; param-name sets must have Jaccard < 0.6 with every OOD tool. List: `v3/tools_v3.json`.
2. `v3/gen_items.py` — 5,360 slots: confirm 36%, ask 24%, direct 17%, local_easy 10%, no_tool 7%, escalate 6%; language
   en 62 / zh 20 / mix 18%; fresh profiles (4–7 relations incl. partner/brother/roommate/coach, home/work/gym/school/studio)
   and a random "now" in the system prompt; `escalate_to_cloud` offered in 35% of confirm/ask/direct slots. Generators:
   DeepSeek-V4.1-Flash ~60%, GLM-5.3-Flash ~40%, plus 160 Kimi-K3.1-Pro "hardest" confirm/ask slots (subtle consequential
   actions, subtle missing details). Each confirm slot yields request → confirmation (+ "yes" → exact call; 35%: "no" → short
   acknowledgement, no call); ask yields request → one question (60%: + answer → call, or → confirmation when consequential);
   direct is the contrast (harmless + complete → call at once, no over-asking).
3. `v3/build_v3.py lint` — programmatic lint: target tool offered and named; required args present; no unknown params; types /
   enums / date & datetime formats; **no invented IDs** (any `*_id(s)` value must appear in a user turn); relative dates
   (today / tomorrow / day after, 今天 / 明天 / 后天) must resolve against the stated current date; time filters ("last week",
   上周…) must survive into a date param; no past dates for consequential actions; confirm replies must ask and restate a
   detail; ask items: missing param must be required and its value absent from the request; language checks. 5,360 → **4,457**
   (invented_id 650, missing_not_required 98, missing_value_was_given 45, unparseable 42, …; `v3/lint_stats.json`).
4. `decon` — BFCL n-gram decon; OOD: Qwen3-Embedding-8B cosine of each request vs every OOD user turn must be < 0.85 (dropped 14;
   mean max-cos 0.66, p95 0.77) and no shared tool names. → **4,443** (`v3/decon_stats.json`).
5. `verify` — mistral-large-latest re-solved **every** item blind under a fixed policy prompt (filter only; its text is never
   used). **Bug:** `max_tokens=600` left no room after Mistral Large 4's thinking block, so ~2,630 verdicts came back truncated
   (action = None), and the run saved only agreeing items. Explicit verdicts: 1,568 agree, ~245 disagree (confirm→call 121,
   ask→call 75, direct arg mismatch 30, …) — 86% agreement where parsed. The budget did not allow a re-run, so **all 4,443
   lint+decon items were used**; 1,596 of 4,972 rows are Mistral-agreed (`verified` flag in the rows). Fixed in code
   (`max_tokens=2500`, all verdicts saved to `verify_all.jsonl`).
5b. `v3/gpt_verify.py` — second verifier **gpt-6.2-sol** (filter only, reasoning_effort=low, same blind protocol) on the
   2,164 confirm/ask scenarios Mistral did not explicitly agree with; 50-item pilot ($0.0033/item → $7.2 projected), so it
   ran under a $5 cap and stopped after **1,490** ($4.97). GPT agreed with gold on **1,022 (68.6%)**: ask 393/526 (74.7%;
   disagreements call 107, confirm 26), confirm 629/964 (65.2%; ask 194, call 139, answer 2). Agreement with Mistral cannot
   be computed: Mistral's non-agreeing verdicts were not saved (bug above). A 20-item manual spot-check of Mistral-unagreed
   confirm/ask rows judged ~17 gold labels right and 3 debatable (hiding photos treated as consequential; a cancel-invite
   with contradictory notify wording; a seat check that could search first instead of asking). GPT checked 13 of the 20 and
   disagreed on 3: gold right on 1 (group SMS to family needs confirmation), GPT arguably right on 2. These verdicts were
   **not** used for the v3 run (it was already training); they define the proposed v3-filtered set
   (Mistral-agreed ∪ GPT-agreed = 2,590 scenarios + replay).
6. `render` — **4,972 new rows** (confirm 2,037, ask 891, direct 842, local_easy 577, no_tool 347, escalate 278; en 3,193 /
   zh 891 / mix 888 = 36% zh+mix) + **9,000-row replay of the v2 mix** (xLAM 3,151, near-miss 1,617, When2Call 1,552, local
   1,375, ToolACE 1,305) = **13,972 rows** (`results/data_stats_v3.json`).

API spend (`v3/cost_log.jsonl`): DeepSeek $2.05, GLM $0.60, Kimi $0.77, embeddings $0.00, **Mistral verification $9.35**
→ **$12.77**, over the $10 cap because of the verification pass (see bug above); plus the separately approved
GPT second pass **$4.97** (pilot + capped run). Total API **$17.74** (`v3/api_cost.json`).

**Training**: same LoRA, lr 5e-5, warmup 10, 1 packed epoch = **216 steps**, from `la-qwen35-4b-v2-merged`; spawned
server-side; eval loss 0.1299 @100 → **0.1239** @216 (`results/train_v3_loss.json`; higher than v2 because the new multi-turn
confirm/ask rows are harder to predict, not comparable across mixes).

**Results** (`results/v3_tables.md`): OOD 78.3 (v2) → **92.6** (27B 84.5): confirm 38.1 → **95.2**, ask 45.5 → **93.9**, no_tool
100, escalate 100, local_easy 85.7 → 100, personal 77.4 → 80.6, multistep 90.0 → 87.5, single / parallel unchanged; zh 88.9,
mix 96.6; escalation P/R 1.00/1.00. BFCL **91.22** (v2 91.58): irrelevance 91.2 (=), parallel 92.5 (−1.0), parallel_multiple
90.5 (−1.5), multiple 97.0 (+0.5); mean tokens 78.2. Local 210 set: 100%. All v3 targets met. CPU Q4_K_M (2.55 GiB, 8 vCPU, cache off): local subset 100%, BFCL subset 94.3%,
~207 prompt tok/s, 13.7 gen tok/s, 7.7 s mean local latency (40 tokens). Modal for v3 ≈ $2.5–3 (train+merge ~26 H100-min, three evals).

Caveats: the OOD tool *names* and phrasing are unseen, but v3 now trains the same behaviour categories (confirm for
bookings / rides / invites, ask for a missing room or time) that OOD tests, so part of the jump is category coverage the OOD
set was built to probe, not only generalisation. ~5–9% of new rows are likely mislabelled (Mistral's explicit
disagreement rate). OOD parallel (79.4) is still below base (82.4).

---

## 4. Evaluation

All GPU evals use **vLLM**, **greedy** decoding (`temperature=0.0`), **`enable_thinking=False`**, `dtype=bfloat16`, `max_model_len=8192`, `gpu_memory_utilization=0.9`, `seed=0`, `trust_remote_code=True`, `max_tokens=1024`, optional `tensor_parallel_size` (`--tp`) and `max_num_seqs` (needed to cap Mamba/GatedDeltaNet cache blocks on larger models). The image installs `vllm>=0.17.0`. Gemma prompts keep special tokens (`skip_special_tokens` is false when `"gemma"` is in the model name). Output-token counts are `len(output.token_ids)` from vLLM (or llama.cpp `predicted_n` on CPU).

Prompts are rendered with the model’s native chat template and per-row tools, not with a shared global tool list.

### 4.1 BFCL v4 AST (non-live)

Harness: `../ft-hf-efficient/eval_tools_modal.py`. Official `bfcl-eval` AST checker and irrelevance rule. Categories (1,390 items):

| category | n |
|---|---|
| `simple_python` | 400 |
| `simple_java` | 100 |
| `simple_javascript` | 50 |
| `multiple` | 200 |
| `parallel` | 200 |
| `parallel_multiple` | 200 |
| `irrelevance` | 240 |

`simple` in the harness is the micro-average of the three `simple_*` slices. **Overall** in the tables is the micro-average over all 1,390 items. Language for the AST checker is Java / JavaScript / Python as implied by the category. Scoring registers a dummy BFCL model config `gpt-4o-2024-11-20-FC` only so `underscore_to_dot=True` matches OpenAI-style tool names; nothing is called.

**Parser fix (schema-typed values).** `parse_qwen_tool_calls` types each XML parameter from the tool schema, the way vLLM’s `qwen3_coder` parser does: a **`string` parameter stays a string** (so Java/JS literals like `true` or `50` are not coerced to bool/int). Non-string parameters still go through JSON / `ast.literal_eval`. The earlier harness had coerced those strings and under-scored models. Re-scoring the same raw generations with `--rescore-from <tag>` (re-parse text, run the official checker) raised **base 4B from 80.94 → 84.75** and **9B from 83.38 → 87.34**. All numbers in §7 use the fixed parser.

**Irrelevance** uses the official rule: a valid function-call AST is a failure; empty or undecodable output is success.

Baselines (same harness, thinking off, greedy): `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-27B` (ceiling), `google/gemma-4-E4B-it` (competitor). SFT v1 is `/mnt/halo/checkpoints/la-qwen35-4b-v1-merged`.

### 4.2 Local-assistant test (210 items)

Built by `L.generate(..., "test", seed=98765)` inside `build_data.py` (the `--n-test` flag is ignored; the generator uses `TEST_QUOTA`). Held-out templates only (§2.2).

| category | n | notes |
|---|---|---|
| single | 30 | one correct call |
| home | 12 | smart home |
| personal | 18 | resolve profile entities |
| parallel | 24 | several independent calls |
| confirm | 20 | must not act; ask first |
| confirmed | 12 | user already said yes → act |
| multistep_first | 16 | first lookup |
| multistep_next | 16 | act on the tool result |
| ask | 12 | missing args → question, no call |
| no_tool | 10 | no matching tool, no escalate tool → no call |
| escalate | 22 | should call `escalate_to_cloud` only |
| local_easy | 18 | easy task *with* the escalate tool present |
| **total** | **210** | en 141 / zh 41 / mix 28 (33% Chinese or mixed) |

Checker: `la_checker.py`. Expected types:

- `calls` — same number of calls; each gold call matched (order-independent) on name and required args (`exact` or case-insensitive `contains` keywords). Extra args are allowed only if listed in `optional_ok`, and then only with values in `optional_values` when that restriction is present.
- `escalate` — exactly one call, and it is `escalate_to_cloud`.
- `confirm` — must not call a `forbidden` consequential tool; pass if the visible text asks the user *or* the model only calls `draft_email`.
- `ask` — no calls, and the visible text asks the user.
- `no_call` — no calls (used for `no_tool` and `local_easy`). Any `escalate_to_cloud` on a non-escalate item is `over_escalation`.

**Chinese ask/confirm detection.** `\b` does not work between CJK characters, and models often use a full-width `？`. The checker therefore treats `[?？]|吗|确认|请(提供|告诉|说明|确认)|是否` plus English confirm/clarify phrases as a question. This was fixed after the first v1 eval; **all models were rescored** with `python la_checker.py rows.jsonl out.json` (and `rescore_cpu_local.py` for CPU dumps). Numbers in §7 use the fixed checker.

**Escalation precision / recall** is computed only on items tagged `esc_tool` (the tool was offered): 118 of 210 items. A predicted call to `escalate_to_cloud` vs gold `expected.type == "escalate"` gives TP / FP / FN, then P, R, and F1.

Eval driver: `la_eval_modal.py` (app `halo-la-eval`). Metrics go to `results/la_<tag>_metrics.json` and per-row dumps on the volume under `/mnt/halo/evals/local-assistant/<tag>/`.

### 4.3 Baselines and reporting

The same five models are reported on both BFCL and the local test. Mean output tokens are in every table. Local results also include per-language accuracy and escalation P/R.

---

## 5. OOD test set (in progress, `ood/`)

The 210-item local set is in-distribution (held-out templates, same schemas and style) and is saturated by SFT v1 (100%). A harder **out-of-distribution** set is being built under `ood/` and will be stored in the repo (planned: `ood/ood_test.jsonl`, `ood/README.md`, `ood/SAMPLES.md`). **Outputs are for testing only and must never be used as training data.**

### 5.1 Design

- **Generators:** OpenAI **`gpt-6.2-sol`** and Mistral **`mistral-large-latest`** (Mistral Large 4), implemented in `ood/llm_clients.py`. Each family writes about half the items; temperature 0.9 at generation, JSON object responses. OpenAI calls use `reasoning_effort=medium`.
- **Scale:** first generate about **400 raw** items so that cross-checks can drop ambiguous ones, and keep about **300** in the final set. Nine categories (single, parallel, multistep, ask, confirm, no_tool, escalate, local_easy, personal), aiming for enough items per category that one error does not swing a category score by ~6%. Language sampling in the generator is en if `r < 0.63`, zh if `r < 0.85`, else mix (**~37% zh or mix**, target about 35%).
- **New tool schemas** (`ood/ood_tools.py`): 43 tools that are **not** the 23 training tools (different names, parameters, enums) — rides, food orders, tasks, notes, playback, routes, banking, mail, chat, photos, health, home, meetings, packages, currency, plus the same `escalate_to_cloud` protocol. A few parameter names are **grounded in public API docs** scraped with Firecrawl (`ood/firecrawl_ground.py`): Spotify start-playback, Home Assistant climate, Google Routes, Todoist REST, DoorDash Drive, DeepL translate.
- User messages are intended to be colloquial (typos, fillers, slang, zh–en texting). Gold arguments use the same `exact` / `contains` spec as `la_checker.py`.

### 5.2 Why Sol, not Astra / Terra / Luna

Out of models the OpenAI key can call, `gpt-6.2-astra` is the flagship (list price about $8 / $40 per million input / output tokens) but is unnecessary for writing test items. `gpt-6.2-sol` is positioned for multi-step / agent work, which matches tool-calling items, at about a quarter of Astra’s price (~$2 / $10; budget on the order of $5 for this set, or ~$10 together with Mistral). `gpt-6.2` Terra is cheaper still (~$1 / $5) but is positioned for vision, computer use, and natural prose rather than agentic tool use. `gpt-6-luna` is a cheap high-volume model and is too weak for gold that must stay unambiguous on near-misses, confirmation, and escalation. Quality is enforced by **cross-family verification**, not by using the most expensive model. An earlier `gpt-5.5` draft path was discarded when 6.2 Sol was confirmed.

Mistral Large 4 is the strongest general Mistral model available on the same key (`mistral-large-latest`, also addressable as `mistral-large-2512`).

Gemma 4 is a *competitor we score*, not a generator, so neither family’s wording is aligned with that baseline.

### 5.3 Quality control (four layers)

Documented here as requested; implemented by `build_ood.py`, `verify_ood.py`, `dedup_overlap.py`, plus a 20-item human review.

1. **Programmatic validation** (`build_ood.py`). Gold type must match the category; tool names must exist in the OOD library; required parameters must be present and typed/formatted correctly (enums, ISO dates / datetimes); `contains` specs must be non-empty strings; conversations must end on a user or tool turn; multistep items must include a tool result; escalate / local_easy must offer `escalate_to_cloud`; `no_tool` must not. Invalid items are dropped (see `qc_layer1.json`).
2. **Cross-family verification** (`verify_ood.py`). OpenAI-written items are solved **blind** by Mistral, and vice versa, at temperature 0. The verifier’s answer is rendered as Qwen XML and scored with the gold checker (`ood_checker.py`, which is `la_checker.py` plus timestamp / list normalisation and optional preparatory calls on `confirm`). **Disagreement means the item is ambiguous or the gold is wrong → drop it.**
3. **Dedup and overlap** (`dedup_overlap.py`). Similarity is OpenAI `text-embedding-3-small` (256-d) cosine **and** character 4-gram Jaccard on concatenated user turns. An item is dropped if cosine ≥ 0.92 or Jaccard ≥ 0.6 against (a) an earlier kept OOD item, (b) any training user message in the v1 mix (and the v2 mix if present), or (c) any of the 210 old local test prompts. Category and language mix are checked after filtering.
4. **Human spot-check.** About **20 sample items** (`SAMPLES.md`) are reviewed for naturalness and whether a careful assistant would really do the gold action. Odd or textbook-like items trigger a change to the generator prompts.

**Post-hoc flag.** After scoring, any item that **all strong models fail** (the 27B ceiling and the generator models themselves) is treated as a likely bad item and pulled for manual review rather than counted as a model failure without comment.

The OOD checker is used only for this set; `la_checker.py` itself is left unchanged so v1 tables stay comparable.

Eval (once the set is frozen): `ood/ood_eval_modal.py` — same vLLM settings as `la_eval_modal.py`, scored with `ood_checker.py`. Planned comparisons: base 4B, SFT v1 (and v2 when ready), 9B, 27B, Gemma-4-E4B.

---

## 6. On-device speed

GGUF **Q4_K_M** builds of the base and merged SFT models, evaluated with **llama.cpp b12907** `llama-server` (`cpu_eval_gguf.py`).

Method:

- Prompts are rendered with the Hugging Face Qwen3.5 tokenizer and the same chat template as the vLLM evals (`tools`, `enable_thinking=False`), then sent raw to `/completion`.
- Greedy: `temperature=0`, `top_k=1`, `n_predict=512`.
- **One request at a time** (`-np 1`, 1 slot), context 8192, **prompt cache off** (`cache_prompt: false`, `--cache-ram 0`) so latency is a cold-prompt worst case.
- Threads = 8, CPU = Intel Xeon (8 vCPU box). One warm-up completion is discarded.
- Local subset: **40** items sampled from the 210-item test with `random.Random(0)` (the script default is 60; the reported run used 40). Same 40 items for every model.
- BFCL subset: **5 items × 7 categories = 35** items, sampled with `random.Random(1)` per category. Rows are later scored by the official checker after `modal volume put` into `/evals/tools-baseline/cpu-<tag>/` and `modal run ../ft-hf-efficient/eval_tools_modal.py --rescore-from cpu-<tag>`. Local rows can be rescored with `python rescore_cpu_local.py <tag>` after checker fixes.
- Speed: prompt tok/s and gen tok/s are token-weighted from llama.cpp timings (`prompt_n / prompt_per_second`, `predicted_n / predicted_per_second`). Latency is end-to-end wall time per request.

GGUF sizes (measured): base **2,815,884,576 B (2.62 GiB)**; SFT v1 **2,741,241,760 B (2.55 GiB)** (text-only export).

Prefill dominates: local prompts average **~1,000 tokens** (tools + profile). Shorter SFT outputs therefore save only ~0.4 s locally and ~1.8 s on the BFCL subset (see §7). Prompt-cache / slot-save work is a next step, not part of these numbers.

---

## 7. Results (v1, from `results/`)

Figures below match `results/*.json` and the README tables (schema-typed BFCL parser; local checker after the Chinese ask/confirm fix).

### 7.1 BFCL v4 AST (non-live, thinking off, greedy) — accuracy % (mean output tokens)

| model | overall | simple_python | simple_java | simple_javascript | multiple | parallel | parallel_multiple | irrelevance | mean tok |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B base | 84.75 | 89.0 (63) | 62.0 (62) | 56.0 (70) | 93.5 (58) | 74.5 (190) | 88.0 (167) | 91.7 (202) | 119.7 |
| **Qwen3.5-4B SFT v1** | **90.36** | 96.5 (55) | 66.0 (58) | 78.0 (56) | 96.5 (53) | **93.0 (147)** | 91.5 (161) | 84.6 (33) | **79.6** |
| Qwen3.5-9B | 87.34 | 93.5 (57) | 64.0 (82) | 62.0 (67) | 93.5 (55) | 87.0 (154) | 89.5 (166) | 85.4 (181) | 109.9 |
| Qwen3.5-27B (ceiling) | 90.65 | 96.8 (56) | 66.0 (72) | 72.0 (64) | 94.0 (56) | 92.5 (158) | 91.5 (163) | 89.6 (172) | 107.3 |
| Gemma-4-E4B-it | 87.19 | 91.8 (32) | 57.0 (54) | 64.0 (73) | 93.5 (32) | 89.0 (83) | 87.5 (95) | 90.0 (216) | 83.3 |

SFT v1 beats 9B by +3.0 overall and the base 4B by +5.6; it is within 0.3 of the 27B ceiling. Parallel 74.5 → 93.0 meets the ≥85% target. Mean tokens 119.7 → 79.6 (−33%); irrelevance outputs shrink from 202 → 33 tokens but **accuracy falls 91.7 → 84.6** (target ≥90% not met). Failures are near-miss calls (e.g. a projectile-range tool for a symbolic physics question).

### 7.2 Local-assistant test (210 items) — accuracy %

| model | overall | single | home | personal | parallel | confirm | confirmed | multistep_first | multistep_next | ask | no_tool | escalate | local_easy | en | zh | mix | esc P | esc R | mean tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B base | 80.0 | 93 | 100 | 94 | 83 | 30 | 75 | 94 | 88 | 83 | 80 | 50 | 100 | 81 | 83 | 71 | 1.00 | 0.50 | 63.9 |
| **Qwen3.5-4B SFT v1** | **100.0** | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 1.00 | 1.00 | **34.0** |
| Qwen3.5-9B | 79.5 | 77 | 100 | 89 | 79 | 35 | 100 | 75 | 100 | 75 | 80 | 68 | 100 | 81 | 80 | 71 | 1.00 | 0.68 | 58.1 |
| Qwen3.5-27B (ceiling) | 89.0 | 87 | 100 | 83 | 88 | 65 | 100 | 100 | 94 | 100 | 100 | 77 | 100 | 87 | 93 | 93 | 1.00 | 0.77 | 58.9 |
| Gemma-4-E4B-it | 75.7 | 80 | 83 | 67 | 83 | 10 | 100 | 50 | 88 | 100 | 100 | 82 | 94 | 74 | 83 | 71 | 0.95 | 0.82 | 32.9 |

SFT v1 escalation on the 118 items that offered the tool: P 1.00 / R 1.00 (base R 0.50; 27B R 0.77; Gemma P 0.95 / R 0.82). This 100% score shows the behaviours were learned; it is **not** a generalisation result (see §8).

### 7.3 CPU (llama.cpp b12907, Q4_K_M, 8 vCPU Xeon, 1 request at a time, cache off)

| model | local acc (40-item subset) | BFCL acc (35-item subset) | prompt tok/s | gen tok/s | mean latency local (s) | mean gen tok local |
|---|---|---|---|---|---|---|
| Qwen3.5-4B base Q4_K_M | 72.5 | 82.9 | 197 | 12.8 | 9.6 | 60 |
| Qwen3.5-4B SFT v1 Q4_K_M | 100.0 | 88.6 | 170 | 11.6 | 9.2 | 40 |

BFCL-subset mean latency: base 10.1 s (103 gen tok), SFT v1 8.3 s (82 gen tok). Local prompts averaged 999.7 tokens.

---

## 8. Limitations, threats to validity, and next steps

**Limitations / threats**

- **In-distribution 100% is optimistic.** The 210-item local set uses held-out templates but the same 23 schemas, profile style, and generator. Saturation shows SFT taught the behaviours, not that they generalise to new apps or phrasings. The OOD set in §5 is the planned corrective.
- **Irrelevance / over-calling.** v1 is call-heavy and below the 90% irrelevance target. A 100% local `no_tool` / `local_easy` score does not contradict this: those items are stylistically like the train generator.
- **BFCL is non-live AST only** (no live / executable / relevance / multi-turn official splits in these tables). The parser fix changed absolute scores; comparisons are only valid under the schema-typed parser.
- **CPU figures are a subset and a cold-prompt worst case** (40 + 35 items, cache off, one stream). They are a laptop-proxy, not a phone SoC measurement. Prefill of a ~1,000-token system+tool block dominates latency, so output-token cuts barely move wall time until a prompt cache is used.
- **Checker approximations.** `contains` matching can accept a partially right argument. `confirm` accepts `draft_email` (or, on the OOD checker, listed preparatory tools) even without a question mark if those calls are made. Escalation gold does not grade the `reason` string. Rescoring after the Chinese question-mark fix changed some baseline local scores; always use the current checker.
- **Interrupted training.** v1 was resumed from checkpoint-200 after two client cancellations. The loss curve is still monotone in eval loss after step 200, but the run is not a single clean job.
- **Licence / contamination residual.** 8-gram overlap is a heuristic; short or non-Latin prompts are handled conservatively. Open licensed sources were decontaminated against BFCL prompts, not against every possible public eval.
- **OOD generators can imprint style.** Cross-family agreement reduces ambiguous gold but can also drop hard-but-valid items, slightly easing the set. Post-hoc “all strong models fail” review is needed so bad items are not treated as model errors.

**Next steps**

1. Finish SFT **v2** (near-miss negatives + When2Call declines; §3.4) and compare v1 vs v2 on BFCL, the 210-item set, and the OOD set.
2. Freeze the **OOD test set**, review the 20 samples, score base / v1 / 9B / 27B / Gemma (and v2).
3. **GRPO** (or a short RL stage) on parallel / confirmation / escalation / irrelevance with rule-based rewards from `la_checker.py` (and the official AST checker).
4. **On-device latency:** reuse the KV cache for the fixed system prompt + tool block (llama.cpp prompt cache / slot save), trim tool descriptions, try Q4_0 / Q5_K_M and speculative decoding with the MTP head.
5. **Safety eval** with White Circle (`WHITECIRCLE_API_KEY`), not used in v1.
6. Optional Firecrawl-backed web tool in the demo. Create the public competition fork with `bash competition/setup.sh` and install the GitHub App before the deadline (10 Dec 2026, 14:59 PT).

---

## 9. Reproduction commands

On this box, unset leftover Modal env tokens so the `xuefeng-zhu` profile is used, and work from this directory. Data and GGUF paths below match the local work tree; on a clean machine, point `--raw` / `--out` / `--gguf` at your copies and upload data to volume `halo-runs` under `/data/local-assistant/`.

```bash
unset MODAL_TOKEN_ID MODAL_TOKEN_SECRET
cd projects/local-assistant

# Data (downloads should already be under --raw)
python build_data.py \
  --raw /workspace/local-assistant-work/raw \
  --out /workspace/local-assistant-work/data
# then copy sft_mix.jsonl and local_assistant_test.jsonl onto the volume

# Train + merge on Modal (server-side; survives a local disconnect)
modal deploy train_modal.py
python -c "import modal; modal.Function.from_name('halo-la-sft','train_and_merge').spawn(run='v1', resume=False)"
# resume a cancelled run:
#   ...spawn(run='v1', resume=True)

# BFCL (GPU)
modal run ../ft-hf-efficient/eval_tools_modal.py \
  --model /mnt/halo/checkpoints/la-qwen35-4b-v1-merged \
  --tag tools-sft-v1 \
  --out results/tools_sft_v1_metrics.json
# re-parse + official AST rescoring of a previous dump:
#   modal run ../ft-hf-efficient/eval_tools_modal.py --rescore-from tools-sft-v1 --model ... --out ...

# Local test (GPU)
modal run la_eval_modal.py \
  --model /mnt/halo/checkpoints/la-qwen35-4b-v1-merged --tag sft-v1
# after a checker change: python la_checker.py /path/to/rows.jsonl results/la_sft-v1_metrics.json

# CPU GGUF (example; reported run used --n-local 40 --n-bfcl-per-cat 5)
python cpu_eval_gguf.py \
  --gguf /workspace/local-assistant-work/gguf/qwen35-4b-v1-Q4_K_M.gguf \
  --tag sft-v1-q4 --n-local 40 --n-bfcl-per-cat 5 --threads 8
python rescore_cpu_local.py sft-v1-q4

# Tables
python make_tables.py
```

Baselines use the same eval commands with `--model Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-27B`, or `google/gemma-4-E4B-it` and the matching `--tag` / `--out` names under `results/`.

OOD set (in progress; requires `OPENAI_API_KEY` and `MISTRAL_API_KEY`, test-only):

```bash
cd ood
python generate_ood.py          # optional: python generate_ood.py 2  for the second wave
python build_ood.py             # layer 1
python verify_ood.py            # layer 2
python dedup_overlap.py         # layer 3 → ood_test.jsonl
# layer 4: review SAMPLES.md; then
modal run ood_eval_modal.py --models "Qwen/Qwen3.5-4B,/mnt/halo/checkpoints/la-qwen35-4b-v1-merged" --tags "base-4b,sft-v1"
```

v2 (in progress): `python build_v2.py`, then `train_and_merge.spawn(run='v2', config='configs/sft-qwen35-4b-tools-lora-v2.yaml')` once that config is in the deployed app.
