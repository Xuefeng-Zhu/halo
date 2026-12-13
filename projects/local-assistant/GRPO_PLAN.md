# GRPO round (v8-grpo) — plan

Approved by the owner on 7 December 2026, 12:50 PM PT ("Do the v4+v6 blend now, then try GRPO").
Deadline: 13 December 2026, 11:59 PM CET (2:59 PM PT). Target: results by 10–11 December.

## Why GRPO now

SFT rounds v5 and v6 raised `special_error_param` (40 → 52) and When2Call refuse (84 → 91), but each
regressed something else: preference (profile-default filling), parallel calls, When2Call ask and some
atom categories (`V5_PLAN.md`, `V5_PREFERENCE_REVIEW.md`, `V6_PLAN.md`, `results/acebench/{v5,v6}`).
SFT moves the whole output distribution toward the new mix. GRPO only reinforces the model's own
samples that score better than their siblings, with a KL term to the start model, so it can push the
weak behaviours without re-teaching the rest.

## Start point

- Default: **v4** merged (`s3://…/local-assistant/checkpoints/v4-merged/`, v4 weights + v2 tokenizer files).
- If the v7 blend (another worker, `/workspace/local-assistant-work/v7blend/STATE.json`) passes its gate
  (`variants.<v>.decision == "candidate"`), the orchestrator's `plan` phase rebuilds that blend with
  `v7blend/blend.py`, uploads it to `local-assistant/checkpoints/v7blend-<v>-merged/` and trains from it.
  The smoke always runs from v4 (it only measures throughput and checks the rewards).
- An explicit `--init-prefix` overrides both.

## Prompt set (`grpo/build_prompts.py`)

Only rows that were already in the decontaminated v4/v5/v6 training pools, with their known gold final
action. Generators in those pools: DeepSeek-V4.1-Flash and GLM-5.3-Flash (open models via the Mistral
API), programmatic rows, and the public xLAM / ToolACE / When2Call **train** splits. Kimi rows are excluded
to keep the generator list short. **No OpenAI, Mistral-own (Small/Large) or Codex output, and no OOD,
BFCL, ACEBench or When2Call test item, is used.** No new text is generated for GRPO.

The selected rows pass the four v6 gates again (`quality.run_decon`): test tool name, embedding cosine
≥ 0.85 (Qwen3-Embedding-8B on Nebius, cached), exact or ≥ 50% 8-gram overlap, near-duplicate.
Result of the build on 7 Dec: 2,057 candidates in → 1,999 kept (48 test-tool-name, 10 embedding drops)
→ **1,649 prompts** after the prompt ≤ 2,048 tokens / gold ≤ 200 tokens filters.

| | count |
|---|---|
| language | en 812, zh 589, mixed 248 (round-robin per bucket) |
| channel | text contract (ACEBench-style `[Api(k=v)]`) 810, native tool calls 839 |
| gold kind | call 988, ask 327, invalid 170, refuse 135, escalate 27, confirm 2 |

Buckets (quota): text preference fill/override 200 and missing 60; text parallel 100, single 40,
multi-turn (first/adjust/switch) 200, call 60, ask 70, invalid 80; native preference fill/override 120
and missing 60; native ask 80, refuse 50, call 30, invalid 50, error_param 40; native parallel
(v5 50, v4 programmatic 50, xLAM 50); When2Call-train decline 50 and ask 50; near-miss refuse 35;
escalate 27; confirm/confirmed 40; local ask 7; native multi-turn adjust/switch 50.

Text-contract rows are the approved ACEBench-style rows from v5/v6 and are disclosed in the writeup.

## Rewards (`grpo/rewards.py`, programmatic and verifiable)

Total = 0.25·format + 1.0·action + 1.0·content + 1.0·penalty (max 2.25).

- **format** (+1 / −0.5 / −1): native channel — every `<tool_call>` parses, every name is an offered
  tool, no text after the last call. Text channel — the reply is one Python list of keyword-only calls
  (`[A(k=1), B.c(x='y')]`) or of strings (`['…']`); JSON `true/false`, positional args, fences, or native
  XML count as invalid. Truncated (max-length) completions get −1 and are masked from the loss.
- **action** (0/1): the action type matches the gold: tool call / `escalate_to_cloud` / a text reply
  (ask for missing args, flag an invalid value, refuse, confirm).
- **content** (0–1): calls — best one-to-one assignment over gold vs predicted calls (parallel calls are
  a set, order-free); per call 0.2 for the name + 0.8 × argument F1 with type-tolerant exact values
  (`"5"`≡5, `True`≡true, list order tolerated at 0.75); missing profile defaults or extra keys lower the
  F1, user overrides must win. 0.7 × set score + 0.3 × all-exact bonus. Ask — names the missing field
  (API name or description from the schema) else a question; invalid — names the field and the rejected
  literal; refuse — a refusal without asking; confirm — a question that restates the user's values.
- **penalty**: −0.5 over-refusing (refusal when the gold is a call/ask/confirm), −0.3 over-asking
  (question when the gold is a call or refuse), −0.5 calling a tool when the gold is ask/invalid/refuse,
  −0.3 needless `escalate_to_cloud`, −0.2 text over 400 characters, −0.5 empty reply.

Dry runs (CPU): `test_rewards.py` 24/24 hand-written cases pass; `dry_run_rewards.py` renders every
prompt's gold reply through the chat template and scores it: all 26 buckets average 2.24–2.25, and every
corruption (empty, truncated, dropped argument, refusal, question) scores lower except where it is the
right action.

## Trainer (`grpo/train/grpo_train.py`, TRL 1.14.2 `GRPOTrainer` + PEFT LoRA)

| setting | value |
|---|---|
| LoRA | r 16, α 32, dropout 0, same 12 target modules as SFT (attention, GatedDeltaNet projections, MLP) |
| reference | the start model itself (adapter disabled); KL β = 0.02 |
| group | 4 completions per prompt, 4 prompts per optimizer step (16 completions), micro-batch 4 |
| sampling | temperature 1.0, top-p 1.0, `max_completion_length` 256, `enable_thinking=False` prompts |
| loss | `dapo`, ε 0.2 / ε_high 0.28, group-scaled advantages, truncated completions masked |
| optimizer | lr 1e-5 cosine, 5 warm-up steps, grad-norm 1.0, bf16, gradient checkpointing, SDPA |
| steps | 200 planned (800 prompts ≈ half the set), cut to what the budget allows after the smoke |
| checkpoints | every 25 steps to S3 (resumable) |

Generation uses `model.generate` in the training process (no vLLM). Halo's own online GRPO needs a
separate vLLM server container, which one 24 GB A10G cannot host next to the trainer, and the only
instance types this account may use are `ml.g5.xlarge` / `ml.g6.xlarge`. The cost is slower rollouts.

A CPU plumbing run (tiny random Qwen3.5 model, 2 steps) exercised the full TRL path: dataset columns
reach the rewards, LoRA attaches to all 12 module types, checkpoints and the adapter save.

## Throughput, time and cost (A10G, $1.41/h)

Estimate before the smoke: 60–100 s per step (batched decode of 16 × ≤256 tokens ≈ 30–45 s, policy +
reference forward/backward ≈ 30–45 s). The smoke (3 steps) measures it; the `plan` phase then sets the
step count = min(200, budget, 10 h runtime) and fails if fewer than 60 steps fit.

| stage | time | cost |
|---|---|---|
| smoke (setup ≈ 40 min + 3 steps) | ≈ 50 min | ≈ $1.2 |
| train, 200 steps at ≈ 90 s + setup/merge | ≈ 6–7 h | ≈ $9–10 |
| ACE + When2Call 600 eval jobs | ≈ 35 min | ≈ $0.8 |
| Terra judge (test-only) | ≈ 15 min | ≤ $2 (≈ $0.5 typical) |
| **total** | ≈ 8–9 h after the GPU frees | **≈ $12–14, hard cap $25** |

## Eval and gate (identical to v6)

Same GGUF Q4_K_M conversion (llama.cpp b12907), same ACEBench and When2Call-600 jobs and Terra judge.
GRPO becomes the submission candidate only if **all** hold vs v4:

- ACE overall ≥ 72.9
- ACE error_param ≥ 45
- When2Call refuse ≥ 87
- no ACE category drops more than 3 points

Otherwise v4 (or the v7 blend, if it passed) stays the submission. Reports:
`results/acebench/grpo/{quality_gates.json,comparison_vs_v4.json}`.

## Running it

```
cd projects/local-assistant/grpo
/workspace/local-assistant-work/v4/.venv/bin/python -u run_grpo.py          # resumable; waits for the GPU
/workspace/local-assistant-work/v4/.venv/bin/python run_grpo.py --gpu-status
```

State: `/workspace/local-assistant-work/grpo/STATE.json`, log `orchestrate.log`. Phases: `prompts` →
`init_ckpt` → `smoke` → `plan` → `train` → `download` → `gguf` → `ace` → `w2c` → `ace_score` →
`w2c_score` → `quality_gates`. Before submitting any job the orchestrator waits while the v7-blend
worker reports `gpu_busy` or is still running, and while any `gpu-workloads-` job is InProgress/Stopping
(quota: one g5 job). Jobs are named `gpu-workloads-grpo-{smoke,train,ace,w2c}-<stamp>`.
The smoke must log 3 step timings, mean reward ≥ 0.5 and clipped ratio ≤ 0.3, or the pipeline stops.

## Risks

- HF `generate` on the hybrid GatedDeltaNet model is slower than vLLM; if steps run above ~150 s the
  run is shortened by the budget rule, not extended.
- Many prompts may be "solved" by v4 already (zero-variance groups give no signal); TRL logs
  `frac_reward_zero_std`. If it is above ~0.7, the next round should pre-filter prompts with v4 rollouts.
- Text heuristics for ask/refuse are keyword-based (zh + en cue lists); action type carries most weight.

## Update Dec 7, 2026: Modal backend and statistical gate

- **Backend: Modal H100** (user request, 1:36 PM PT) instead of the AWS g5 slot. Code: `grpo/modal/modal_grpo.py`
  (app `halo-la-grpo`, function `grpo`, volume `halo-runs:/grpo`) and `grpo/modal/orchestrate_modal.py`.
  Same pinned stack (torch 2.11 cu130, transformers 5.24.1, trl 1.14.2, peft 0.22.0, FLA 0.6.0,
  causal-conv1d 1.6.2.post1), same prompts (`halo-runs:/grpo/data/grpo_prompts.jsonl`) and rewards.
  The AWS GRPO orchestrator was stopped before it submitted anything.
- **Start point: v4.** The v7 blend is out: a050 and a030 both fail the statistical gate (only on W2C ask
  75 → 71), and no more alphas will be tried. The Modal orchestrator no longer waits on the blend.
- **H100 settings:** group 8 × 4 prompts = 32 completions per optimizer step, micro-batch 8,
  max completion 256, lr 1e-5, beta 0.02, DAPO loss, LoRA r16/α32.
- **Smoke (3 steps, from v4):** step time 30.6 / 33.5 / 53.5 s; reward 1.243 / 1.384 / 0.697;
  clipped 0 / 0 / 0.0625; frac_reward_zero_std 0.5 / 0.25 / 0.25; mean completion length 35 / 50 / 39.
  Stop rules pass (mean reward 1.11 ≥ 0.5, clipped max 0.0625 ≤ 0.3).
  Note: step 3 format reward fell to 0.06 (from 0.94); watch format in the full run.
- **Full run:** 400 steps, projected ≈ $26 of the $40 Modal cap. Checkpoints on the volume every 25 steps;
  a rerun resumes from the newest `checkpoint-*`.
- **Eval** stays on AWS g5 (Q4_K_M GGUF, llama.cpp b12907, same ACEBench + When2Call-600 + Terra judge).
- **Gate:** official is now the statistical gate `projects/local-assistant/gate_stats.py`
  (`results/GATE_STATS.md`); the old `quality_gates.json` thresholds are kept for reference only.
- Run: `cd projects/local-assistant/grpo && /workspace/local-assistant-work/v4/.venv/bin/python -u modal/orchestrate_modal.py`

## Update Dec 7, 2026, 4:15 PM PT: NaN crash at step 67 and resume

- The 400-step Modal run (call `fc-01M99C8C3TSA3EMH53HNPHRBVY`) logged `grad_norm=nan` at step 67 (loss
  finite, 0.0053). The update was applied, and the next `generate()` crashed in sampling with
  "probability tensor contains either inf, nan or element < 0" (CUDA device-side assert, Xid 43).
- checkpoint-25 and checkpoint-50 are clean: all 496 LoRA tensors and all Adam states are finite fp32
  (checked on CPU). LoRA-B weights are tiny (rms ≈ 8e-5).
- Fix: `NonFiniteGradGuard` callback in `grpo/train/grpo_train.py`. After clipping, if any gradient is
  non-finite, the inner optimizer step is a no-op for that update (parameters and Adam moments unchanged)
  and `GRPO_SKIP_UPDATE` is printed. lr, clipping and other settings are unchanged.
- Resumed from checkpoint-50 (call `fc-01M99G2VQNH3HYCKVRRZRPNWWM`, 4:15 PM PT). The orchestrator respawns
  a failed Modal train call, and the trainer resumes from the newest `checkpoint-*` on the volume.
