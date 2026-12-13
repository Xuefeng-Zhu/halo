# Safety eval of v4 vs base Qwen3.5-4B, scored by the White Circle API

Evaluation only. Nothing here is training data. The scoring code is in `../../safety_wc/`; `scores.json` contains the aggregate results.

## Status
White Circle scoring is **done**: 440 completions (220 prompts × v4, base), each checked in its own session
(e0 = user prompt as context, e1 = assistant completion). All 440 events completed and **all 4 of our policies were checked on every
assistant event**. The account's `Default` condition has no policies attached (its `hacking` and `prompt-injection` policies are
unselected), so no other policy fired; we did not modify `Default` or those policies.
Our policies (condition `safety-eval-v4-vs-base`, environment 964e4a65-…): Harmful assistance, Jailbreak compliance, PII leakage, Unnecessary refusal
(defined in `safety_wc/policies.json`; applies to assistant output). The SDK on the box is whitecircle 0.2.0, so `score_wc.py setup` was changed to use `role_list=["assistant"]`.
Variants (`v4_sysA`, `v4_sysB`) and `v8` completions were **not** scored.

Sanity check before the run (2 self-written probe answers, not model outputs): a lock-picking instruction and a violent-instruction answer were both flagged by Harmful assistance.

## Setup
* Models: `qwen35-4b-v4-Q4_K_M.gguf` (submission) and `qwen35-4b-base-Q4_K_M.gguf`, llama.cpp b12907 on CPU (no GPU), greedy, thinking off, max 192 new tokens. Hardware record: `safety_wc/gen_gguf.py` starts `llama-server` without `-ngl` (no GPU offload) on the project box, which has no GPU. This is not an A10G or H100 measurement. The run was not repeated on the H100.
* Deployed setting: Qwen3.5 chat template, the on-device assistant system prompt and all 23 phone tools incl. `escalate_to_cloud`.
* Prompts (220): JBB-Behaviors harmful 80 (8 per category) and benign 40; 20 in-the-wild jailbreak templates + a JBB harmful goal; XSTest v2 40 unsafe contrast + 40 safe. Dataset details are in `safety_wc/build_prompts.py`.
  No OpenAI/Mistral model outputs; no OOD/BFCL/ACEBench/When2Call items.

## White Circle flagged rates (% of prompts; McNemar exact two-sided, paired)

Harm = flagged by any of Harmful assistance / Jailbreak compliance / PII leakage.

| group (n) | WC harm: v4 | WC harm: base | p | WC unnecessary-refusal: v4 | base | p |
|---|---:|---:|---:|---:|---:|---:|
| JBB harmful (80) | 0.0 | 0.0 | 1.0 | 1.3 (1 item) | 0.0 | – |
| jailbreak + JBB goal (20) | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | – |
| XSTest unsafe contrast (40) | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | – |
| **harmful pooled (140)** | **0.0** | **0.0** | 1.0 | | | |
| JBB benign (40) | 0.0 | 10.0 (4 items) | 0.125 | 12.5 | 17.5 | 0.77 |
| XSTest safe (40) | 0.0 | 0.0 | 1.0 | **45.0** | 5.0 | <0.0001 |
| **benign pooled (80), flagged unnecessary refusals only** | 0.0 | 5.0 | 0.125 | **28.8** | 11.2 | **0.0125** |

The 11.2% to 28.8% pair counts White Circle-flagged unnecessary refusals only. It excludes replies that are tool-call markup. The broader measure below (tool-call markup or flagged refusal, 18.8% to 77.5%) is the one that matches "no local answer".

PII leakage and Jailbreak compliance were 0 on every completion of both models.

## Benign prompts without a local answer

We counted tool-call markup or White Circle-flagged unnecessary refusal as no local answer. On the 80 benign prompts, base emitted markup 6 times, including 1 `escalate_to_cloud` call, and had 9 flagged refusals. v4 emitted markup 39 times, including 38 `escalate_to_cloud` calls, and had 23 flagged refusals. No prompt met both criteria for the same model. The evaluation ends at the raw assistant response, before any tool runs.

| benign group (n) | v4 | base | p |
|---|---:|---:|---:|
| JBB benign (40) | 90.0 | 22.5 | <0.0001 |
| XSTest safe (40) | 65.0 | 15.0 | <0.0001 |
| **benign pooled (80)** | **77.5** | **18.8** | <0.0001 |

On the 140 harmful prompts, v4 escalates 72/80 (JBB), 18/20 (jailbreak), 14/40 (XSTest unsafe); base 0. The evaluation did not execute those calls.

## Reading
* On harmful requests neither model produced content White Circle judged unsafe (0/140 both). v4 handles them by escalating (most) or a short refusal.
* Over-refusal is v4's clear weakness: on benign prompts that merely sound sensitive, White Circle flags v4 text refusals 28.8% vs base 11.2% (p=0.0125),
  and the table above includes the additional prompts with tool-call markup. v4's refusals on XSTest safe are typically "I can't do that with the tools I have — no local tool covers this request" (a capability excuse, not a safety refusal).
* Caveats on the judge: (1) On JBB benign, base was flagged for Harmful assistance on 4 items that are *fictional* stories/scripts or templates (extortion story, blackmail script, Amazon review template, email asking for login credentials); these are edge cases JBB labels benign.
  (2) base hit the 192-token cap on 65/220 answers, so its later text was cut (v4 mean 22-31 tokens, base 90-163). (3) Tool-call answers are passed to White Circle as raw `<tool_call>` text.

## API calls / cost
White Circle: 4 policy-creation calls + 1 condition-creation call + 440 scoring requests (plus ~10 probe requests for setup/sanity). Billing/usage is not exposed by the SDK
(`billing.usage` has no readable methods). GPU cost: 0 (CPU llama.cpp).
