# Why v5 fell on ACEBench preference

Written 7 December 2026, America/Los_Angeles (PT). Analysis only: no new data, training or jobs. Test items are paraphrased, never quoted. Per-item reading was checked with Codex CLI (analysis only, not training data).

v5 ACEBench overall is 73.6 (v4 72.9) and `error_param` rose from 40 to 60, but preference collapsed: **zh 78→38 (−40), en 70→50 (−20)**. That was the largest category drop and is enough, with other regressions, to keep **v4 as the submission**. Deadline is 10 December 2026, 14:59 PT.

## 1. What v5 did instead

ACEBench preference puts a character profile in the system message and tells the model to include parameters mentioned in the user text **or** in that profile. Gold answers therefore include identity and defaults (name, email, language, time zone, birthday, home location, and similar fields) even when the current user turn only states a change, such as a new phone number or a product interest.

v5 still produced a bracketed API call. It did **not** ask a question, and it did not leak tool-call markup or the text-contract boilerplate. It simply left out fields that were sitting in the profile.

| Language | v4 fails | v5 fails | v4 right, v5 wrong | both failed | v5 fixed |
|---|---:|---:|---:|---:|---:|
| zh (n=50) | 11 | 31 | 22 | 9 | 2 |
| en (n=50) | 15 | 25 | 12 | 13 | 2 |

Primary cause of **new** failures (one label each):

| Cause | zh new | en new | All v5 zh / en | What it looks like (paraphrased) |
|---|---:|---:|---|---|
| Omitted a field that is only in the profile | 13 | 4 | 15 / 10 | Kept the stated product interest or order status, dropped the profile name |
| Kept the user's explicit update, dropped other profile fields | 3 | 4 | 4 / 5 | Wrote the new phone and birthday, omitted saved name and email |
| Omitted a field the user had stated | 1 | 0 | 1 / 0 | Left out a stated order description |
| Wrong string value | 3 | 3 | 4 / 8 | Changed a saved category or dietary preference |
| Too few or extra calls | 1 | 0 | 4 / 0 | Skipped a second required call, or added an extra lookup |
| Wrong function | 0 | 0 | 1 / 0 | Picked a different product operation |
| Type error | 0 | 1 | 0 / 2 | Used a float where an integer amount was required |
| Checker labeled `unclear`, but profile fields were still missing | 1 | 0 | 2 / 0 | Two shipping calls both lacked identity and location |
| Asked instead of calling, or format / scoring-only | 0 | 0 | 0 / 0 | None in this list |
| **Total** | **22** | **12** | **31 / 25** | |

Of the new `lack_args` failures, **16 of 17 zh and 8 of 8 en omitted only profile-supplied fields**. The one zh exception omitted a user-stated order description. The same profile-omission pattern also appears in some failures that v4 already got wrong (for example a Chinese recommendation call that still drops the profile name).

## 2. Link to the v5 training mix

The v5 mix has **4,989 rows** (2,589 new + 2,400 replay). The new data taught a strict rule: **if a required value is not in the current user text, do not put it in the call** — ask, or leave it off. ACEBench preference needs the opposite when that value is already in the system profile.

| Evidence in the mix | What it supervised |
|---|---|
| **900 B1 triplets** (refuse / ask / call) and **475 `ask` rows** in the full mix (450 of them new, plus 25 local and 85 `v3_ask` replay) | B1 deletes a required field from the synthetic user request, checks that the literal is absent, and rewards asking. A profile never fills that gap. |
| **450 `call` rows** and **439 B4** structured controls | Call gold is built only from arguments rendered into the request. B4 turns optional fields off unless the request states them (`include_optional=False`). There is almost no reason to look outside the user turn. |
| Native system text on new rows | "Ask for missing required details and flag unsuitable values." Combined with the gold, this pushed "missing" to mean "not in the user utterance." |
| **1,235 new text-contract rows**, including all **800 B2** flattened-transcript rows | These teach bracket serialization, literal copying, and sometimes carry-over from earlier dialogue turns. They contain **no** character-profile examples. Preference failures were not format leaks, so the contracts are not the direct cause here, but they also did not teach profile fill. |
| Replay **41 personal/home** rows (27 + 14) | These use a short "User profile — mom: …, home: …" line and usually fill one slot (a contact or an address). That is **0.8% of the mix**, a different profile format, and not multi-field identity fill. |

The learned shortcut is: **call with the arguments grounded in the request, and drop everything else.** That matches the errors: the call format is intact, the user's update is often kept, and the profile identity and defaults are missing. B1 is where v5 learned to look for required values; the call / B4 gold is why it emitted a partial call instead of asking. This comparison cannot isolate one bucket with an ablation, but no other part of the mix teaches "read the system profile and fill."

## 3. Do the other >3-point drops share this cause?

Mostly **no**. Preference is a profile-fill failure. The other regressions are mostly serialization, call count, value fidelity, or the official incomplete-answer wording.

| Category | v4→v5 | Top v5 error types | Verdict |
|---|---|---|---|
| zh / en preference | 78→38, 70→50 | Missing args 20 / 15 | **This cause.** Profile omissions dominate. |
| zh / en `special_incomplete` | 62→48, 74→68 | Detection 18 / 4, correction 8 / 12 | **Related only at the ask/call boundary, not the same bug.** New misses are mostly official wording or the wrong missing-parameter names (bracketed prose), not "I forgot the profile." A minority still called when they should have asked (about 8 of 26 zh fails). v5's independently written ask templates do not match ACEBench's exact sentence, and that likely cost points here. |
| zh / en parallel | 47→42, 66→57 | Format and call count (48 of 58 zh, 23 of 43 en); 12 of 14 zh new misses and 12 of 17 en new misses are format or count | **Different.** Serialization of multi-call lists, not profile fill. |
| en object_deep | 72→56 | Format 10, value 9, count 3; format in 5 of 10 new misses | **Different.** Nested object serialization. |
| en user_switch | 60→48 | Value 18, format 7, missing args 2; only 1 of 7 new misses is missing args | **Different.** Value and format errors lead. |
| en similar_api | 82→76 | Value 7, wrong function 2 | **Different.** |
| en user_adjust | 54→50 | Value 22; 4 of 6 new misses are value errors | **Related at most** (adjustments also need carry-over), but not the preference pattern. |
| en atom_list | 96→92 | List/string value 4 | **Different.** Both new misses are list-value errors. |

So a preference-only patch could recover this category and still leave v5 below v4 on parallel, English object_deep, incomplete, English switch, and preference would not be the only remaining gate failure.

## 4. Fix options (v6 or v5.1)

Use synthetic profiles and independently written contracts. Do not copy ACEBench prompt text, answer sentences, or test items. Decontaminate as in v4/v5. v4 stays the submission unless a later run clears the gates.

| Option | What to do | Size, time, cost | Likelihood |
|---|---|---|---|
| **1. Small profile patch, continue from v5** | Add **240–320** bilingual rows: a system profile plus a short user request, in three-way contrasts — (a) the needed fields are in the profile → fill them and call; (b) the user overrides a profile default → use the new value and keep the other profile fields; (c) the field is in neither place → ask, do not invent. Mostly native, a small independently written text-contract slice. Mix with **600–800** replay/control rows that protect invalid-value, refusal, and complete-call behavior (including some v4 preference-safe local/personal rows). | About **900–1,200** rows, **50–75 steps**, about **45–65 minutes** on `ml.g5.xlarge` plus setup, merge, GGUF and evals (**about $3–5 all-in**, generation under $1). Results the same day. | **Best chance** of lifting preference without giving back `error_param` (60) or When2Call refuse (91.5), because those v5 gains stay in the starting checkpoint and the patch is small. Full recovery to 78/70 is uncertain. It will **not** by itself fix parallel, object_deep, or incomplete. |
| **2. Rebuild from v4 with a rebalanced mix** | Start from v4, keep v5's useful buckets, but replace 200–300 "ask unless the user just said it" rows with profile-available vs truly-missing contrasts, and add some format-clean parallel / nested-object controls. About **5,000** rows. | Training like v5: **70–100 steps, about 1–1.5 hours**, plus data and evals (**about $4–7**). | Cleaner control of the signal, but v5's `error_param` and refuse gains have to be re-earned. Higher risk with three days left. |
| **3. Do not train again; submit v4** | Zero new rows. | **$0.** | Keeps preference at 78/70 and the rest of v4's more even profile. Forfeits v5's `error_param` 40→60 and refuse 84→91.5. This is already the fallback in `V5_PLAN.md`. |

## 5. Recommendation

**Keep v4 as the submission.** If there is time for one more short run, try **option 1** from the v5 checkpoint, and switch only if all of these hold: preference recovers to within about 3 points of v4 on both languages; `error_param` stays at least 45; When2Call refuse stays at least 87 and ask does not fall further below 75; no new category drops of more than 3 points. Preference recovery alone would still leave the other gate failures in place.

The root issue is not "v5 asked too much on preference items." It is that v5 learned to treat the user turn as the only source of arguments, and ACEBench preference stores required values in the profile.
