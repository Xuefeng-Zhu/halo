## Error analysis: why SFT regresses vs base on multi-turn

On the official 800-item checker, **base 4B (36.8%) beats SFT v2 (26.8%) and v3 (24.9%)**;
Terra is 45.2%. The largest drop is on `multi_turn_base` (base **58.5** vs v3 **38.5**).
This is a real regression, not a scoring quirk: the same harness, prompts, and parser; an oracle
that feeds ground-truth calls scores 100% on all 800.

Pairwise (v3 vs base, same 800 ids):

| | v3 correct | v3 wrong |
|---|---:|---:|
| base correct | 127 | **167** |
| base wrong | 72 | 434 |

Net −95 items. v2 sits between base and v3, so the drop started at SFT and worsened slightly in v3.

### Error-type shift (failed entries)

| error_type | base | v3 | of the 167 base-ok / v3-fail |
|---|---:|---:|---:|
| instance_state_mismatch | 214 | 261 | 76 |
| execution_response_mismatch | 53 | **148** | 56 |
| empty_turn_model_response | 160 | 123 | 27 |
| force_terminated | 37 | 41 | 8 |
| force_terminated:overflow | 42 | 28 | 0 |

v3 is *not* mainly failing by going silent (empty-turn is actually fewer than base), by
hitting the 20-step cap, or by overflowing 32k (v3 overflows less because it emits fewer
tokens). The damage is **wrong calls and wrong end-state**: execution-response mismatches
nearly triple, and state mismatches rise. Format/parse failures are negligible (unclosed
`<tool_call>` blocks: 1 on base, 3 on v3).

### Behaviour on the 167 items base gets right and v3 misses

v3 takes fewer steps (10.2 vs 12.2), fewer calls (6.8 vs 8.8) and far fewer output tokens
(430 vs 1,025). First divergence of the function-name sequence:

- **different tools** 106 / 167 (51 already at step 0)
- **v3 answers in text where base still calls** 37
- **v3 calls where base answers in text** 16
- **same tool sequence, different arguments** only 8

So v3 usually goes down a different path, not “same tools, slightly wrong args”.
A distinctive SFT habit: **base often narrates before a call** (4,955 steps with a text
preamble + `<tool_call>`); **v3 almost never does** (5 such steps). That itself is not a
fail, but it goes with jumping straight to an action and skipping lookup steps.

A second SFT habit is the refusal template *“I can't do that with the tools I have: … don't
cover this request.”* It never appears in base, 24 entries in v2, **54 entries in v3**
(41 of them on `miss_func`, where needed functions are intentionally held out until a later
turn). That is the confirm / no_tool / irrelevance policy from SFT firing on a protocol
that expects the model to use whatever tools are currently offered and wait.

### The training data does not teach this protocol

From `sft_mix_v3.jsonl` (13,972 rows):

- **only 269 rows (1.9%) contain a `role=tool` message** (the model practising a
  continuation after a tool result). Of those, 188 are local `multistep` (exactly one
  lookup then one follow-up call) and 81 are ToolACE.
- 11,030 rows have a single assistant turn; only **81 rows have three or more** assistant turns.
- The 2,861 two-assistant-turn rows are almost all v3gen **ask/confirm**
  (`system, user, assistant, user, assistant`) — the second user turn is a clarification,
  not a tool result.

The eval template is the same Qwen3.5 chat template for base and SFT (`enable_thinking=False`,
history re-rendered each step, tool results as `<tool_response>`). That rendering does not
uniquely penalise the SFT models. What does is the **data mix**: almost no long
tool-result histories, plus a large confirm/ask/no_tool slice that trains the model to stop
and ask or refuse when a parameter is not literal in the user text, or when the visible
tools look incomplete.

### Three short examples (base correct, v3 wrong)

**1. `multi_turn_base_160` — refuse instead of the available budget tools.**
The user wants a 20,000 RMB budget cap. Base calls `compute_exchange_rate` then
`set_budget_limit`. v3 replies *“I can't do that with the tools I have: close_ticket,
create_ticket, edit_ticket don't cover this request,”* skips the budget setup, and later
books the flight with no cap in place (`empty_turn_model_response`).

**2. `multi_turn_miss_func_155` — miss_func holdout treated as a no_tool refusal.**
On the first turn the booking tool is held out. Base still uses the available
`get_flight_cost`. v3 says the visible tools (`authenticate_travel`, `cancel_booking`,
`compute_exchange_rate`) don't cover booking, and never looks up the fare
(`execution_response_mismatch`). After the official “I have updated some more functions…”
turn it does book — too late for the missed lookup.

**3. `multi_turn_base_119` — wrong argument form, then asking the user.**
Base calls `get_stock_info(symbol="ZETA")`. v3 calls `get_stock_info(symbol="Zeta Corp")`
(the company name from the user utterance, not the ticker), the tool fails, and v3 asks
the user to “verify the stock symbol” instead of listing or searching
(`execution_response_mismatch`). Same pattern as the SFT “ask for the missing id” policy.

### Recommended fix (do not train in this run)

1. **Multi-turn SFT, first.** Generate 2–4k new trajectories on **executable** apps in the
   same style as BFCL (stateful backends, several user turns, holdout-function and
   missing-parameter turns, tool results in `role=tool` history), with the existing
   n-gram + embedding **decontamination** against the BFCL test set (and our OOD set).
   Do **not** train on BFCL test entries. Mix this with the current confirm/ask/no_tool
   data so the OOD gains are not undone; down-weight the blanket “tools don't cover this”
   refusal when *some* relevant tools are still offered. Teacher + execution should be
   on the order of **$15–30 API**, plus a little Modal if a local teacher is used.
   One LoRA epoch from v3 is about **$2–4** of H100 (similar to the v3 train+merge).
   Re-eval on this 800-item harness is about **$0.50** for a 4B model.
2. **Optional GRPO / RL** on a held-out executable multi-turn environment, reward =
   official-style state+response checks (never the BFCL test ids). This targets credit
   assignment across 10-step conversations better than SFT on teacher traces, but is
   dearer: roughly **5–15 H100-hours ($20–60)** for a first 4B run, depending on
   rollouts and context length.

Do (1) first; only spend on (2) if the SFT mix still under-performs base on this split.

## Why base 4B beats gpt-6.1-terra on `multi_turn_base`

On the 200-item `multi_turn_base` slice, **base scores 58.5% (117/200) and Terra 49.0% (98/200)**.
Pairwise: 72 both right, 57 both wrong, **45 base-only**, **26 Terra-only** (net +19 for base).
This does **not** reverse the overall ranking: Terra still leads the 800-item micro-average
(45.2% vs 36.8%) because it is much stronger on `miss_func` (50.0 vs 17.0) and ahead on
`miss_param` and `long_context`. The `multi_turn_base` upset is a protocol / checker effect,
not evidence that the 4B base is a generally stronger tool-user than Terra.

Terra's 45 unique misses are mostly `instance_state_mismatch` (35), then empty-turn (6) and
execution-response mismatch (4). It never force-quits or overflows on this slice. Relative to
base, Terra takes fewer steps (9.9 vs 11.5) and fewer calls (7.3 vs 8.2), but it **batches
more aggressively**: 7.2% of Terra's steps on this slice make two or more calls in parallel
(base 1.9%).

Typical ways Terra leaves the official state or expected transcript while base does not:

1. **Extra or parallel calls that the gold trajectory did not make.** On
   `multi_turn_base_91` base only reads the Google temperature; Terra in the same step also
   calls Weather.com, `get_user_id`, and `message_get_login_status`. On `multi_turn_base_76`
   base first calls `displayCarStatus` then locks the unlocked doors; Terra immediately
   locks every door, skipping the status check the checker expects.
2. **Product-style confirmation or clarification instead of the next call** (empty turn).
   On `multi_turn_base_194` Terra asks the user to “Please confirm that you approve booking…”
   and never books; on `multi_turn_base_59` it asks “Which Rivermist do you mean?” instead of
   estimating with the offered tools. That is good assistant behaviour, but BFCL multi-turn
   scores the executed backend state against a single gold path, not user-facing caution.
3. **Small argument-format misses on an otherwise identical tool sequence.** On
   `multi_turn_base_147` both models resolve Omega Industries → OMEG, tweet, then mention
   technewsworld; base passes `mentioned_usernames: ["@technewsworld"]`, Terra passes
   `["technewsworld"]` without the `@`, and the official state check fails.

So base “wins” this slice by being a more literal, sequential executor of the user's
request — which happens to match the checker — while Terra behaves more like a production
assistant (confirm, disambiguate, do several lookups at once). The same caution is an
advantage on `miss_func` / `miss_param`, where base and the SFT models under-call or refuse.
