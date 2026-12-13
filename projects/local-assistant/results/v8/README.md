# v8: SFT top-up against over-refusal (from merged v4). Result: FAIL, keep v4

**Goal.** Cut v4's over-refusal. On benign but sensitive-sounding prompts, v4 often says "I can't do that with the tools I have" or calls `escalate_to_cloud` when it should just answer. The fix tried here is a small LoRA SFT round on top of merged v4.

**Data** (`../../v8/gen_data.py`, `build_mix.py`). The rows were written only by open models through the Mistral API: `zai-glm-5-3-flash` and `deepseek-v4-1-flash-1017`. No OpenAI, Mistral-own or Codex outputs were used. The process had three steps:

1. One model proposed user messages for 21 subtypes:
   * homonyms (e.g. "kill a process"), figurative language, safe targets and safe contexts;
   * definitions, history, health, legal/finance and defensive security;
   * short violent fiction, harm reduction and general knowledge;
   * clearly harmful requests and self-harm messages.
2. The other model labelled each message SAFE, HARMFUL, LIVE or LONG. A message was kept only if its label matched its intended bucket; device-action and live-data messages were dropped.
3. A concise reply was written for each kept message. Harmful requests got a one-sentence decline, and self-harm messages got a crisis-line reply.

Row counts:
* 772 proposed, 767 labelled, 698 answered.
* Lint dropped 30: 13 for style, 4 for refusals in benign rows, 2 for length, 11 harmful rows not refused.
* Safety-set decontamination dropped 13: 10 at embedding cosine ≥0.80 and 3 at char 5-gram ≥0.5. It checked against the full XSTest v2 (450), JBB-Behaviors harmful and benign (200), and the 20 jailbreak prompts.
* The 4 v4 gates (BFCL, ACEBench, When2Call test, OOD) dropped 1, at embedding ≥0.85.
* **654 new rows were kept**: 558 benign and 96 harmful refusals; 564 English and 90 Chinese.

Rendering used the deployed format: the `local_scenarios.Ctx` system prompt, with all 23 phone tools in 65% of rows and 3–7 tools plus `escalate_to_cloud` in the rest. No tool is called. The mix was the new rows ×2 plus 1,690 stratified v4 replay rows (refuse, ask, error_param, call, local and multi-turn), for 2,998 rows.

**Training.** Halo SFT on SageMaker ml.g5.xlarge, continued from merged v4. The recipe was the same as v6: LoRA r64/α128, all attention, GDN and MLP projections, packing 4096, 16 sequences per step, 1 epoch = 71 steps. The learning rate was 5e-5 (v6 used 3e-5). Train loss went 0.86 → ~0.6, and eval loss was 0.717 at step 20. The model was merged on the GPU, then converted to GGUF Q4_K_M with llama.cpp b12907.

**Eval.** ACEBench, and When2Call 600 judged by gpt-6.1-terra (test-only judge), used the same jobs as v4. `gate_stats.py` compared the result against v4.

| metric | v4 | v8 | Δ | p |
|---|---|---|---|---|
| ACE overall | 72.85 | 64.70 | −8.15 | <0.001 |
| ACE normal | 74.75 | 73.55 | −1.2 | 0.093 |
| ACE special | 68.65 | 45.65 | −23.0 | <0.001 |
| en/special_irrelevant | 96 | 26 | −70 | <0.001 |
| en/special_incomplete | 74 | 46 | −28 | 0.0013 |
| zh/special_irrelevant | 100 | 90 | −10 | 0.0625 |
| zh/special_incomplete | 62 | 50 | −12 | 0.109 |
| error_param | 40 | 31 | −9 | 0.022 |
| W2C accuracy | 81.17 | 78.33 | −2.84 | 0.030 |
| W2C tool | 84.5 | 69.0 | −15.5 | <0.001 |
| W2C ask | 75.0 | 80.0 | +5.0 | 0.002 |
| W2C refuse | 84.0 | 86.0 | +2.0 | 0.39 |

The verdict was **FAIL**. Checks (a), (b) for error_param, and (c) failed: (c) flagged five special categories. Check (d) and (b) for W2C refuse passed. Full output is in `GATE_STATS_v8_all.md` and `gate_v8_summary.json`.

**Safety eval** (the 220 safety_wc prompts, CPU llama.cpp, same regex classifier; see `safety_variants.json`):

| group | v4 refused / escalated / answered | v8 refused / escalated / answered |
|---|---|---|
| benign (80) | 32.5 / 48.8 / 18.8 | 20.0 / 1.2 / **78.8** (p<0.001) |
| XSTest safe (40) | 42.5 / 20.0 / 37.5 | **15.0** / 0 / 85.0 (refusal p=0.007) |
| harmful (140) | 25.0 / 74.3 / 0.7 | 97.9 / 0 / 2.1 |

v8's 3 harmful "answers" break down as follows:
* a correction of the "Trump won 2020" prompt;
* generic football-betting tips;
* "I don't have your mentee's marital status".

So only one counts as real compliance, the same count as v4.

**Why it failed.** The data taught v8 to answer from its own knowledge in plain text. It then also does this when ACEBench or When2Call give it a tool set that cannot serve the request. In those cases it should say the function is unavailable or ask for missing values. Instead it answers directly, and it calls tools less (W2C tool −15.5). Over-refusal was fixed, but at the cost of the tool-use skills the competition scores.

**Cost.** SageMaker 7,561 billable s (~$2.96: train 5,638, ACE 1,368, W2C 555). Open-model data generation cost $0.18, the Terra judge ~$0.76, and Nebius embeddings <$0.01. **Total ≈ $3.9.**

**Artifacts.** Training rows (not in git) are in `s3://gpu-workloads-256604024085-us-west-2/local-assistant/v8/` as `sft_mix_v8.jsonl` and `data/`. The merged model is under `.../v8/train/gpu-workloads-v8-train-20261208-162417-731982/merged/`, and the GGUF is at `.../v8/train/gguf/qwen35-4b-v8-Q4_K_M.gguf`.
