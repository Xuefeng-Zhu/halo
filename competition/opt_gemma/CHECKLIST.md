# Opt-gemma preflight

Status as of Dec 13, 2026 PT. This local candidate lacks an official result.

| Check | Status |
|---|---|
| Scope | One category, tokenization. The other categories are data-processing, sft-step-time, async-rl, weight-sync and other. The release base and the public Gemma tokenizer revision are pinned. |
| Integrity | Changes stay outside the kit, row configs, dataset, scoring and correctness checks. No extra runtime dependency, private data, credential, service logging, persistent preprocessing cache or network service is required by the change. |
| Machine | Pending. Use a mounted checkout on a single eligible H100, H200, B200, B300 or RTX 6000 PRO host, Linux x86-64, Halo 1.3.1, at least 16 usable CPU slots. The preparation row uses CPU only. The manifest requests the minimum one GPU for the runner. Record the actual type and minutes. |
| Measurement | Pending. Run the same one-line command from clean base and candidate trees. Verify downloads plus repeated launches fit the 30-minute rerun budget. Run the unmodified comparison at three measured repeats per side, with one discarded warm-up each. The two-repeat exception excludes Gemma. |
| Acceptance | Pending. Require matching inputs and ordered token digests in 256-row blocks. The driver also checks cold launches, resource limits, caches, descendants and whole-launch savings. Keep all points, failures and slowdowns. Archive the original logs, result and report, and use the complete qualifying report block as printed. |
| Manifest | Schema 1. The measured fields and writeup URL stay empty while pending. The one-page description, branch, track, agent and base are recorded. Verify third-party attribution and team membership before release. |
| Release | No publication authorized. Private App observation is unavailable for local commits. Verify App coverage on both repositories. A prize requires public code on the named direct-fork branch and an open Hugging Face Space or Lovable writeup with method, results, reproduction, credits, team lead and platforms. X is optional for optimization. |
| Agent logs | The core optimization entry can be judged without trajectories. Agent-use judging requires relevant saved sessions only, scanned, redacted and compressed, under 10 MB in Git or linked on Hugging Face. No session data is attached. |
| Deadline | The App checks about every 30 minutes. The last public branch commit at the cutoff must have the approved review flag and writeup. The cutoff is Dec 13 at 11:59 PM PT, Dec 14 at 07:59 UTC. No later pushes. |

The timing signal is the ratio of head to base median throughput. Ratios inside the larger of 1% or four times the pooled median relative deviation count as 1. The kit excludes a central zero for each odd repeat count. It takes the geometric mean across matched points. The CPU warm-up may take at most four times the head median. For a gain, the launch must save at least 75% of the timed saving minus ten seconds. CPU time must fit 1.05 × workers × elapsed plus one second.

A custom workload is an option when the reference rows cannot show a change. It needs its own files, a base-compatible launch, the same measurement and correctness standard, all required points and full conditions. There is no official single-GPU Gemma LoRA SFT row or automatic waiver for a reduced model. The text row covers this change.

## Experiment log

1. The unchanged tokenization and data-processing rows stopped before timing on macOS at Linux CPU affinity discovery. The EP2 training row required two GPUs and found zero. The clean base and measured candidate also failed the one-launch command at affinity discovery. There was no measured point, OOM or official result file.
2. An isolated CPU environment could load the pinned tokenizer and FineWeb-Edu anonymously. A local import workaround isolated an unused GPU builder. Profiling 2,000 documents showed serialization, encoding and the filter. The first unprofiled trial took 8.50 seconds. Initial batching took 4.37 seconds with equal digests.
3. Multiprocessing initially failed on local Unix socket length and sandbox permissions. A short temporary path and local socket access resolved it. The special-token test caught a stale scalar cache entry. The revised key passed. Missing public tokenizer fixtures were fetched for the preprocessing tests.
4. A boundary probe compared 640 documents and 597,080 IDs. Unrestricted space splitting would break tokens such as `>▁</`. The guarded variant passed serialization, randomized comparison and vocabulary counterexamples. The mixed-load matrix showed a scalar slowdown and noisy combined rates. A follow-up held the map, hash and character guard fixed.
5. A production review identified the risk of 64 simultaneously untruncated long documents. A character limit now bounds each encoding group subject to one oversized document. Fresh serial trials and full-stream checks followed. No memory guarantee follows from this guard.
6. Native conventions hit missing imports. A portable subset exposed a missing pytest entry point. The corrected module passed again. The tiny MoE comparison increased from four to sixteen steps per seed and dtype. See the report for the limits of each check.
7. A matched control found the splitter inside noise on 10,000 rows. Commit `4697d0ad` removed it, kept bounded batching and the Rust state hash and added explicit scalar fallback and EOS tests. The final measurements use that implementation. Its clean command still stopped at the affinity check.

Source rules are in the pinned README, AGENTS.md, competition templates, reference benchmark guide and [Competition Terms](https://whitecircle.com/halo/competition/terms.md).
