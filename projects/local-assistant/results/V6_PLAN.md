# v6 plan: rebuild from v4 with a rebalanced mix

Written 7 December 2026, America/Los_Angeles (PT). Approved by the owner this round (rebuild from the **v4** checkpoint, not a patch on v5). Inputs: `V5_PLAN.md`, `V5_PREFERENCE_REVIEW.md`, v5 results in `acebench/v5` and `when2call/generation/v5`. Cutoff 10 December 2026, 14:59 PT. **v4 stays the submission unless v6 passes the gate.**

## 1. What v5 taught us

| v5 result vs v4 | evidence | consequence for v6 |
|---|---|---|
| `error_param` 40 → 60, When2Call refuse 84 → 91.5 | B3 invalid/missing/valid contrasts, B1 same-domain refusal triplets | **Keep** B3 invalid rows and B1 refusals. |
| Preference zh 78 → 38, en 70 → 50 | 24 of 25 new missing-arg failures dropped **profile-only** fields; mix had 475 ask rows, call gold built only from user text, 41 thin profile rows (0.8%) | **Add** profile-inference contrasts; **cut** user-text-only ask rows. |
| zh incomplete 62 → 48 (and en 74 → 68) | Mostly own-wording or wrong-name asks in bracket form under the ACE contract, plus some premature calls | Fewer text-contract ask rows; text-contract rows must follow the answer form **stated in their own contract**. |
| zh/en parallel −5/−9, en object_deep −16 | Format and call-count errors in multi-call / nested output | More v4-style native parallel and nested replay; shrink text-contract parallel. |
| en user_switch −12 (zh user_adjust +12) | Value and format errors, not profile | Keep B2 flattened multi-turn but at half size. |
| When2Call ask 75 → 68 | ask ↔ refuse boundary moved toward refuse | Keep enough true-missing asks (B1/B3/B5 ask legs, v4 replay asks). |

## 2. v6 mix (target about 5,800 rows)

| bucket | source | rows | notes |
|---|---|---:|---|
| **B5 profile inference** (new) | generated (GLM / DeepSeek via Mistral Batch for user phrasing only; code-built gold) | **900** (300 triplets) | System profile (synthetic people, varied layouts: key-value list, JSON, short prose; en/zh) + tools whose params overlap the profile. (a) **profile fill**: user asks for an action; call includes every API param whose value is in the user text **or** the profile, including optional ones; (b) **override**: user states a new value for a profile field; call uses the user value and keeps the other profile fields; (c) **truly missing**: a required param is in neither → ask for exactly that field, no invented value. About 70% native, 30% text-contract (independently written contracts that mention the profile). en 50% / zh 40% / mix 10%. |
| B1 refusal triplets (reuse v5, re-decon) | v5 pool | **600** | refuse 300, call 200, ask 100 (was 300/300/300). |
| B3 invalid / missing / valid (reuse v5, re-decon) | v5 pool | **400** | invalid 200 (native 100 + text 100), call 120, ask 80. |
| B2 flattened next-step (reuse v5, re-decon) | v5 pool | **400** | first 150, adjust 120, switch 130; no text-contract parallel. |
| B4 structured controls (reuse v5, re-decon) | v5 pool | **250** | native 170 / text 80; 1/2/3-call mix. |
| v4 replay | `sft_mix_v4.jsonl`, deterministic sample | **3,250** | xlam + toolace (single, parallel, parallel_multiple, multiturn) 1,300; parallel_clean 300; nearmiss 300; w2c_decline 300; v3 behaviors (confirm / ask / escalate / local_easy / no_tool) 400; local incl. **all** personal/home profile rows 350; native user_adjust / user_switch 200; error_param 100. |
| **total** | | **about 5,800** | ask-type rows about 10% (v5: about 12% plus no profile fill), profile-fill rows about 13% (v5: 0.8%). |

Text-contract share: about **15%** of the mix (v5: about 25%). Evidence: text-contract rows did help zh user_adjust (+12) and error_param, but v5's format and call-count regressions sat in text-heavy multi-call and nested cases. Disclosure from `V5_PLAN.md` still applies: ACEBench-style prompt style only, independently written contracts, synthetic content, no test items.

## 3. Decontamination

All new B5 rows and every reused v5 row pass the four v4/v5 gates again (BFCL, ACEBench incl. flattened multi-turn, When2Call, OOD; n-gram/exact, embedding ≥ 0.85, near-duplicate). Synthetic profiles use invented people and fields and avoid any shape copied from test items.

## 4. Training and evaluation

- Init: merged v4 (`s3://…/local-assistant/checkpoints/v4-merged/`, prepared during v5). LoRA r 64 / alpha 128, same modules, 1 epoch, lr 3e-5, cosine, warmup 5, 16 packed sequences per step. `ml.g5.xlarge` only; job names `gpu-workloads-v6-*`.
- Pipeline: generate → lint → decon → mix → S3 → smoke (3 steps) → train → merge → Q4_K_M GGUF → ACEBench + When2Call 600 (Terra judge, incremental, 60 s per-request timeout, resumable) → gate report.
- Gate vs v4: ACE overall ≥ 72.9, `error_param` ≥ 45, When2Call refuse ≥ 87, and no category drop > 3 points vs v4. v4 remains the submission if v6 fails.
- Spend cap: **$10** for this round (API + AWS). Expected about $4–6 (generation under $1, AWS about $3–4, judge about $0.7).

## 5. Post-decon actual mix (7 December 2026, PT)

Decontamination kept 4,295 of 4,517 candidates (222 near-duplicates dropped, all in B5). Near-duplicate drops often broke a fill/override/missing triplet because the fill and missing legs share the same user request. After lint and decon, **292 complete B5 triplets** remained (876 rows) versus the planned 300 (900 rows): a **2.7%** shortfall, under the 15% regenerate threshold. Reuse and replay strata all met their quotas. The mix step now takes a slightly short stratum when the shortfall is at most 15%, and records the actual counts.

| bucket | planned | actual | notes |
|---|---:|---:|---|
| B5 profile inference | 900 (300 triplets) | **876 (292 triplets)** | fill/override/missing 292 each. Native 606 / text 270 (69%/31%). Language: en 663 (76%), zh 150 (17%), mix 63 (7%). Chinese triplets were hit harder by the near-duplicate drops (50 zh groups vs a planned 120). |
| B1 reuse | 600 | 600 | refuse 300, call 200, ask 100 |
| B3 reuse | 400 | 400 | invalid 200, call 120, ask 80 |
| B2 reuse | 400 | 400 | first 150, adjust 120, switch 130 |
| B4 reuse | 250 | 250 | native 170 / text 80 |
| v4 replay | 3,250 | **3,312** | unchanged from the earlier decision to keep all 412 personal/home rows (planned local 350). Other replay strata exact. |
| **total** | about 5,800 | **5,838** | text-contract share 16.2%; ask share 9.6%; profile-fill share 17.1% (fill, override, personal, home). |

The Chinese share of B5 is lower than planned. That is a risk for the ACE preference-zh recovery, but the row shortfall alone did not justify a regeneration under the 15% rule.
