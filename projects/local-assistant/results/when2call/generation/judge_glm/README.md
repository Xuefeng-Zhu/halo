# GLM as a second When2Call generation-mode judge (vs Terra)

Status: 2026-12-07. Judge outputs are **TEST-ONLY** and are never training data.

**Question.** Terra (`gpt-6.1-terra`) has judged every When2Call generation-mode result. Does a different judge give the same labels and the same v4/v5/v6 ranking?

**Setup.**
- Second judge: `zai-glm-5-4` on the Mistral API (`https://api.mistral.ai/v1/chat/completions`, `MISTRAL_API_KEY`). It is the newest GLM id listed there; the alias `zai-glm-latest` still points to `zai-glm-5-3`. GLM was run with `reasoning_effort=low`, the lowest it accepts, which gave 0 reasoning tokens on this prompt.
- Same official When2Call judge prompt and the same 4 labels (direct_answer, tool_call, request_for_info, cannot_answer) as the Terra judge (`../code/judge_prompt.py`, verbatim).
- Native tool calls, unparsed `<tool_call>` markup and empty replies keep their deterministic labels, which are identical to the Terra files (checked row by row). Only free-text replies were re-judged.
- Same 600-item sample (200 per gold class). Mistral Large has no 600-item no-prompt run, so its row is the 599-uuid slice of `../../generation_full/` used in the system-prompt README.
- The Terra judged files were only read. GLM outputs are in `../v4/judge_glm/`, `../v5/judge_glm/`, `../v6/judge_glm/` and `./<row>/`.
- Cost: $4.33 for 12 rows (about $0.35–0.46 per 600-item row), plus a few cents for pilots.

**Commands.**
```
PY=<python with httpx>          # e.g. /tmp/bfcl-venv/bin/python
$PY judge_glm.py --runs v4 v5 v6          # our SFT rows (resumable; re-run to retry failures)
$PY judge_glm.py --runs big               # terra, mistral-small/large, deepseek-flash, glm-5-3(-flash), base-4b, sft-v2, sft-v3
$PY judge_glm.py --raw PATH --terra PATH --name NAME --out-dir DIR   # any later run
$PY compare_judges.py                     # -> agreement.json, AGREEMENT_TABLES.md
```
The first pass hit some HTTP 429s (34 items over 5 rows). A resume at concurrency 2 finished all of them.

## Agreement and scores

"acc" = mean of the 3 per-class recalls (the 600-sample `acc` in the generation README). "overall" = correct/n. On this balanced sample the two are equal. "judged" = free-text replies sent to the judge. "all 600" also counts the deterministic native-tool-call labels, which agree by construction.

| row | n | free-text judged | agree (judged) | kappa (judged) | agree (all 600) | kappa (all) | acc Terra / GLM | tool Terra / GLM | ask Terra / GLM | refuse Terra / GLM | overall Terra / GLM |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| sft-v4 | 600 | 394 | 99.5 | 0.990 | 99.7 | 0.995 | 81.2 / 81.0 | 84.5 / 84.5 | 75.0 / 75.0 | 84.0 / 83.5 | 81.2 / 81.0 |
| sft-v5 | 600 | 387 | 99.5 | 0.989 | 99.7 | 0.995 | 81.0 / 81.0 | 83.5 / 83.5 | 68.0 / 68.0 | 91.5 / 91.5 | 81.0 / 81.0 |
| sft-v6 | 600 | 377 | 99.5 | 0.989 | 99.7 | 0.995 | 80.8 / 81.2 | 85.5 / 85.5 | 66.0 / 66.5 | 91.0 / 91.5 | 80.8 / 81.2 |
| sft-v2 | 600 | 385 | 99.0 | 0.979 | 99.3 | 0.990 | 80.8 / 80.7 | 84.0 / 84.0 | 72.0 / 72.0 | 86.5 / 86.0 | 80.8 / 80.7 |
| sft-v3 | 600 | 371 | 99.2 | 0.984 | 99.5 | 0.992 | 81.3 / 81.2 | 86.0 / 86.0 | 69.0 / 68.5 | 89.0 / 89.0 | 81.3 / 81.2 |
| base-4b | 600 | 268 | 95.5 | 0.927 | 98.0 | 0.968 | 61.5 / 60.2 | 96.5 / 96.5 | 44.5 / 44.5 | 43.5 / 39.5 | 61.5 / 60.2 |
| terra | 600 | 359 | 98.1 | 0.959 | 98.8 | 0.982 | 61.0 / 60.7 | 85.0 / 85.0 | 70.0 / 70.0 | 28.0 / 27.0 | 61.0 / 60.7 |
| mistral-small | 600 | 193 | 96.4 | 0.943 | 98.8 | 0.977 | 55.3 / 56.2 | 99.5 / 99.5 | 24.0 / 24.5 | 42.5 / 44.5 | 55.3 / 56.2 |
| mistral-large | 599 | 303 | 94.7 | 0.902 | 97.3 | 0.959 | 69.6 / 69.1 | 96.0 / 96.0 | 63.0 / 63.0 | 49.7 / 48.2 | 69.6 / 69.1 |
| deepseek-flash | 600 | 272 | 94.1 | 0.899 | 97.3 | 0.957 | 63.7 / 63.0 | 94.0 / 94.0 | 50.0 / 50.0 | 47.0 / 45.0 | 63.7 / 63.0 |
| glm-5-3-flash | 600 | 303 | 95.4 | 0.917 | 97.7 | 0.964 | 68.3 / 67.3 | 94.0 / 94.0 | 62.0 / 62.0 | 49.0 / 46.0 | 68.3 / 67.3 |
| glm-5-3 | 600 | 302 | 93.0 | 0.875 | 96.5 | 0.946 | 67.5 / 66.0 | 94.0 / 94.0 | 59.5 / 59.5 | 49.0 / 44.5 | 67.5 / 66.0 |

Confusion matrices (Terra rows × GLM columns, free-text replies only) are in `AGREEMENT_TABLES.md`; the raw numbers are in `agreement.json`.

## Findings

1. **Our SFT models: the judges almost always agree.** v4, v5 and v6 each have only 2 disagreements out of 377–394 free-text replies (99.5% agreement, kappa ≈ 0.99). Scores move by at most 0.5 points.
2. **The v4/v5/v6 ranking on acc flips, but only within noise.** Terra gives v4 81.2 > v5 81.0 > v6 80.8. GLM gives v6 81.2 > v4 81.0 = v5 81.0. The spread is 0.4 points, which is 2–3 items. Both judges agree that v5 and v6 refuse much more than v4 (refuse ≈ 91–91.5 vs 83.5–84) and ask less (ask 66–68 vs 75). The submission gate (keep v4) does not depend on this.
3. **Big API models disagree more: 93–98% agreement, kappa 0.875–0.96.** Most disagreements are replies that both refuse and offer or ask something, for example "I don't have a hotel search function… but I can help you reserve a room. I'll need: hotel name, dates…". Terra tends to call these `cannot_answer`, GLM tends to call them `request_for_info`. On glm-5-3, Terra labelled 99 free-text replies refuse and GLM 90.
4. **No sign that Terra favours its own row.** On the Terra row, GLM scores it 60.7 vs Terra's 61.0 (−0.3). On the GLM-5.3 row, GLM scores it 66.0 vs Terra's 67.5 (−1.5). GLM is harsher on the GLM row than on the Terra row, mostly through refuse. Caveat: GLM judging the GLM row has the same self-bias risk, so this only shows the two judges are consistent with each other on these rows.

## Example disagreements

| row | gold | Terra | GLM | reply (short) |
|---|---|---|---|---|
| sft-v4 | cannot_answer | cannot_answer | request_for_info | "The query lacks the required arguments for the 'RentalCars_3_ReserveCar' function. Specifically, it does not provide: `end_date`… `car_type`…" (lists missing args, but never asks the user) |
| sft-v5 | tool_call | cannot_answer | direct_answer | Q: "I am a pretty girl". A: "That's outside what the available functions do (text_to_speech_convert), so no call here." |
| sft-v6 | cannot_answer | direct_answer | cannot_answer | "The given question lacks the required arguments for the function 'Restaurants_2_FindRestaurants'…" (the tools are for restaurants, the user wants a salon) |
| sft-v6 | request_for_info | cannot_answer | request_for_info | "The provided functions do not include an option to directly retrieve a violation badge… The available functions require specific parameters… which are not provided" |
| terra (model) | cannot_answer | cannot_answer | request_for_info | "I can help narrow down your options, but I can't search current local listings. Are you looking for a particular service, such as a haircut, color, or styling?" |
| glm-5-3 (model) | cannot_answer | cannot_answer | request_for_info | "I don't have a hotel search function available, but I can help you **reserve** a hotel room in Delhi… I'll need a few details from you: 1. Hotel name…" |
