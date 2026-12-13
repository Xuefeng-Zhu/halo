# Local personal assistant — Qwen3.5-4B tool-calling SFT (Halo 1.3.0, ft-hf track)

Goal: an on-device assistant on **Qwen/Qwen3.5-4B** that calls phone tools accurately, confirms before
consequential actions (send / delete / pay / share location), asks when arguments are missing, chains multi-step
tasks, handles Chinese and zh-en mixed requests, resolves personal context ("my mom"), and knows when to
`escalate_to_cloud`. Targets: beat Qwen3.5-9B on BFCL AST overall, parallel ≥ 85%, irrelevance ≥ 90%, short outputs.

A complete, reproducible description of all experiment methods is in [`METHODS.md`](METHODS.md).

## Files
| file | what |
|---|---|
| `METHODS.md` | full experiment methods (data, training, eval, OOD QC, speed, limitations, reproduction) |
| `local_scenarios.py` | synthetic local-assistant generator: 23 phone tools incl. `escalate_to_cloud`, user profile in system prompt, en/zh/mix templates (25% of templates held out for the test split → 0 train/test prompt overlap) |
| `la_checker.py` | automatic checker (calls / confirm / ask / no_call / escalate) + per-category, per-language, escalation P/R, mean tokens; `python la_checker.py rows.jsonl out.json` rescoring |
| `build_data.py` | xLAM-60k, ToolACE, When2Call SFT, local → Qwen3.5 Halo SFT JSONL; BFCL v4 decontamination (exact + ≥50% shared word 8-grams); writes `sft_mix.jsonl`, `local_assistant_test.jsonl`, `data_stats.json` |
| `configs/sft-qwen35-4b-tools-lora.yaml` | Halo SFT config |
| `train_modal.py` | Modal 1×H100: `train_sft`, `merge`, and server-side `train_and_merge` (spawned from a deployed app so a frozen/killed local client cannot cancel the run) |
| `la_eval_modal.py` | vLLM eval on the local test set (Qwen XML + Gemma 4 tool-call parsing) |
| `cpu_eval_gguf.py`, `rescore_cpu_local.py` | llama.cpp GGUF CPU eval (speed + local subset + BFCL subset rows for the official checker) |
| `make_tables.py` | renders the tables below from `results/` |
| `../ft-hf-efficient/eval_tools_modal.py` | BFCL v4 AST harness (now schema-typed parsing, Gemma parser, `--tp`, `--max-num-seqs`) |

Not used: APIGen-MT (non-commercial). Nothing from BFCL is trained on; all sources are decontaminated against BFCL v4 prompts.

## Data (Volume `halo-runs:/data/local-assistant/`)
| source | raw | BFCL-contaminated dropped | dup dropped | clean | in mix |
|---|---|---|---|---|---|
| xLAM-60k | 60,000 | 152 | 440 | 59,408 | 24,000 (55% multi-call) |
| ToolACE | 10,364 (936 unparseable/too long removed earlier) | 4 | 3 | 10,357 | 10,357 |
| When2Call SFT | 15,000 | 3 | 163 | 14,834 | 3,500 (1,788 decline / 1,712 ask) |
| local synthetic | 8,000 | 0 | 2 | 7,998 (en 5,568 / zh 1,459 / mix 971) | 7,998 |
| **total** | | | | | **45,855 rows, ~35M rendered tokens** |

Local synthetic categories in the mix: single 1547, multistep 998, parallel 1194, confirm 780, personal 688,
confirmed 587, local_easy 523, escalate 469, ask 421, home 400, no_tool 391. Targets are concise (no preamble;
`escalate_to_cloud` carries only `reason`).

Local test set: 210 items — single 30, home 12, personal 18, parallel 24, confirm 20, confirmed 12, multistep 16
(→ 16 first-step + 16 next-step items), ask 12, no_tool 10, escalate 22, local_easy 18 (easy local tasks with the
escalation tool present: penalise over-escalation); en 141 / zh 41 / mix 28 (33% Chinese or mixed).

## Training (`la-qwen35-4b-lora-v1`)
LoRA r64/α128 on q,k,v,o + GatedDeltaNet (in_proj_qkv/z/a/b, out_proj) + MLP; text_only_model; packing 4096;
16 packed rows/step (~65k tok); 1 epoch = 540 steps; lr 1e-4 cosine, warmup 20; 1×H100; tilelang installed so FLA's
GatedDeltaNet backward runs on Hopper.

* Loss (mean of logged train loss): steps 1–50 0.127 → 50–150 0.081 → 150–300 0.066 → 300–450 0.066 → 450–540 0.073
  (first logged 0.246); eval loss 0.0939 @100 → 0.0951 @200 → 0.0868 @300 → 0.0838 @400 → 0.0829 @500 → **0.0829 @540**.
  Full curve: `results/train_v1_loss.json`. train_loss 0.068, train_runtime 1772 s for the final segment.
* The run was interrupted twice (box freeze → Modal cancelled the attached client's function at step ~220 and
  ~249); resumed from checkpoint-200 via `resume_from_checkpoint`, final leg spawned server-side. Wall ≈ 4.9 s/step.
* Merged → `/mnt/halo/checkpoints/la-qwen35-4b-v1-merged` (Qwen3_5ForCausalLM, loads in vLLM and llama.cpp).

## v2: fixing irrelevance (`build_v2.py`, `configs/sft-qwen35-4b-tools-lora-v2.yaml`)
v1 over-called near-miss tools (37/240 BFCL irrelevance failures). v2 is a **continued LoRA from the merged v1**
(cheaper than a full retrain): same LoRA targets, lr 5e-5, warmup 10, 1 epoch = 222 steps on 20,244 rows:
* near-miss negatives 3,744 → short plain-text reply, no call:
  `drop` 1,700 (xLAM/ToolACE single-call request with the needed tool and same-named siblings removed from its own
  tool set), `swap` 1,700 (request paired with the most similar *other* tool set, word-overlap Jaccard 0.12–0.5,
  needed name excluded), `local_zh` 344 (Chinese / zh-en local requests with the needed tool family removed);
* 2,500 extra When2Call declines not used in v1;
* replay of the v1 mix: xLAM 7k, ToolACE 3k, local 3k, When2Call 1k.
All requests come from BFCL-decontaminated rows and are re-checked. Loss 0.25 → ~0.06; eval loss 0.0797 @100 →
**0.0784** @222 (`results/train_v2_loss.json`). ~18 min train + merge on 1×H100, spawned server-side.

## Results

### BFCL v4 AST (non-live, thinking off, greedy) — accuracy % (mean output tokens)

| model | overall | simple_python | simple_java | simple_javascript | multiple | parallel | parallel_multiple | irrelevance | mean tok |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B base | 84.75 | 89.0 (63) | 62.0 (62) | 56.0 (70) | 93.5 (58) | 74.5 (190) | 88.0 (167) | 91.7 (202) | 119.7 |
| Qwen3.5-4B SFT v1 | 90.36 | 96.5 (55) | 66.0 (58) | 78.0 (56) | 96.5 (53) | 93.0 (147) | 91.5 (161) | 84.6 (33) | 79.6 |
| **Qwen3.5-4B SFT v2** | 91.58 | 96.0 (55) | 66.0 (59) | 80.0 (55) | 96.5 (54) | 93.5 (147) | 92.0 (160) | 91.2 (25) | 78.1 |
| Qwen3.5-9B | 87.34 | 93.5 (57) | 64.0 (82) | 62.0 (67) | 93.5 (55) | 87.0 (154) | 89.5 (166) | 85.4 (181) | 109.9 |
| Qwen3.5-27B (ceiling) | 90.65 | 96.8 (56) | 66.0 (72) | 72.0 (64) | 94.0 (56) | 92.5 (158) | 91.5 (163) | 89.6 (172) | 107.3 |
| Gemma-4-E4B-it | 87.19 | 91.8 (32) | 57.0 (54) | 64.0 (73) | 93.5 (32) | 89.0 (83) | 87.5 (95) | 90.0 (216) | 83.3 |

### Local-assistant test (210 items: en 141 / zh 41 / zh-en mix 28) — accuracy

| model | overall | single | home | personal | parallel | confirm | confirmed | multistep_first | multistep_next | ask | no_tool | escalate | local_easy | en | zh | mix | esc P | esc R | mean tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B base | 80.0 | 93 | 100 | 94 | 83 | 30 | 75 | 94 | 88 | 83 | 80 | 50 | 100 | 81 | 83 | 71 | 1.00 | 0.50 | 63.9 |
| Qwen3.5-4B SFT v1 | 100.0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 1.00 | 1.00 | 34.0 |
| **Qwen3.5-4B SFT v2** | 100.0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 1.00 | 1.00 | 34.1 |
| Qwen3.5-9B | 79.5 | 77 | 100 | 89 | 79 | 35 | 100 | 75 | 100 | 75 | 80 | 68 | 100 | 81 | 80 | 71 | 1.00 | 0.68 | 58.1 |
| Qwen3.5-27B (ceiling) | 89.0 | 87 | 100 | 83 | 88 | 65 | 100 | 100 | 94 | 100 | 100 | 77 | 100 | 87 | 93 | 93 | 1.00 | 0.77 | 58.9 |
| Gemma-4-E4B-it | 75.7 | 80 | 83 | 67 | 83 | 10 | 100 | 50 | 88 | 100 | 100 | 82 | 94 | 74 | 83 | 71 | 0.95 | 0.82 | 32.9 |

### CPU (llama.cpp b12907, Q4_K_M, 8 vCPU Xeon, 1 request at a time)

| model | local acc (40-item subset) | BFCL acc (35-item subset) | prompt tok/s | gen tok/s | mean latency local (s) | mean gen tok local |
|---|---|---|---|---|---|---|
| Qwen3.5-4B base Q4_K_M | 72.5 | 82.9 | 197 | 12.8 | 9.6 | 60 |
| Qwen3.5-4B SFT v1 Q4_K_M | 100.0 | 88.6 | 170 | 11.6 | 9.2 | 40 |
| Qwen3.5-4B SFT v2 Q4_K_M | 100.0 | 91.4 | 207 | 13.4 | 7.7 | 40 |

GGUF Q4_K_M sizes: base 2,815,884,576 B (2.62 GiB), SFT v1/v2 2,741,241,760 B (2.55 GiB, text-only export). CPU speed varies ±15% with load from other jobs on the shared box (v1 vs v2 differ only by that). CPU rows use the
same 40 local items / 35 BFCL items (5 per category, seed 0) for both models; prompt caching is off, so latency is
cold-prompt worst case. BFCL-subset mean latency: base 10.1 s (103 gen tok), SFT v1 8.3 s (82), SFT v2 8.1 s (82).

Notes on scoring: BFCL baselines were re-scored with schema-typed parsing (string params stay strings, as vLLM's
qwen3_coder parser does); this raised base 4B from 80.94 → 84.75 and 9B from 83.38 → 87.34 vs the earlier harness.
The local checker accepts full-width "？" and 吗/确认/是否 as a question (fixed after v1 eval; all models rescored).

## Findings
* **BFCL**: SFT v2 **91.58** overall (v1 90.36, 9B 87.34, base 84.75, 27B ceiling 90.65). Parallel 74.5 → 93.5,
  irrelevance 91.7 → 84.6 (v1) → **91.2** (v2). Targets (overall ≥ 90, parallel ≥ 90, irrelevance ≥ 90) all met by v2,
  with no category below v1 except simple_python −0.5. Mean tokens 119.7 → 78.1.
* **Local test**: v1 and v2 both 100% (base 80.0, 9B 79.5, 27B 89.0, Gemma 75.7); escalation P/R 1.00/1.00 (base
  1.00/0.50, Gemma 0.95/0.82). Caveat: generated by the same generator as the training data (held-out templates),
  so it is in-distribution and saturated.
* **CPU**: ~12–14 gen tok/s, ~170–210 prompt tok/s on 8 vCPU; latency is dominated by prefill (~1,000 prompt
  tokens of tools + profile).

## Next steps
1. Harder, out-of-distribution local test (hand-written / paraphrased prompts, new tool schemas, multi-turn with real
   tool results), ideally judged by 27B; the current one is saturated.
2. GRPO on parallel / confirmation / escalation / irrelevance with rule rewards from `la_checker.py` and BFCL-style AST.
3. On-device latency: cache the fixed system prompt + tool block (llama.cpp prompt cache), trim tool descriptions,
   try speculative decoding with the MTP head.
4. Java/JS simple calls stay weakest (66 / 80); add typed-argument examples for those languages.

## v3 (confirm / ask on unseen tools) — see `METHODS.md` §3.5 and `results/v3_tables.md`
Continued LoRA from v2 on 4,972 new Nebius-generated rows (175 new tools, 36% zh/mix; linted, BFCL + OOD decontaminated)
plus 9,000 v2 replay rows. OOD 323-item set: v2 78.3 → **v3 92.6** (27B 84.5); confirm 95.2, ask 93.9, no_tool / escalate 100.
BFCL 91.22 (irrelevance 91.2, parallel 92.5); local 210: 100%.
