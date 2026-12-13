# A local phone assistant with Qwen3.5-4B

**Track** `ft-hf` · **Model** `Qwen/Qwen3.5-4B` · **Best-use tracks** modal, nebius, lovable
**Team lead** @Xuefeng-Zhu · **Public fork branch** `work`

Halo LoRA SFT continued from merged v2 on replay, programmatic tool cases and generated multi-turn dialogues. On ACEBench, weighted non-agent accuracy rose from **61.07% to 73.03%** (mean of three runs per model on one Modal H100, same job, server seeds 0, 1 and 2) over 1,940 turns in 1,700 scoring units. Each Q4_K_M GGUF ran in llama.cpp b12907 with greedy decoding and thinking disabled. Our earlier single A10G runs gave 61.1% to 72.85%. Demo: https://halo-v4-assistant.lovable.app

| Metric | Base | v4 |
|---|---:|---:|
| ACEBench Chinese / English | 62.9% / 59.23% | 70.47% / 75.6% |
| When2Call generation accuracy (600 items) | 60.28% | 81.22% |
| When2Call tool recall | 96.83% | 84.67% |
| White Circle-flagged unnecessary refusals only, 80 benign prompts (earlier CPU run, lower is better) | 11.2% | 28.8% |
| Benign tool-call markup or White Circle-flagged unnecessary refusal (no local answer, earlier CPU run, lower is better) | 18.8% | 77.5% |

The White Circle rows come from one CPU llama.cpp b12907 run on the same GGUFs (not the H100 or A10G). Of 80 benign prompts, base and v4 produced tool-call markup on 6 and 39 respectively, including 1 and 38 calls to `escalate_to_cloud`. White Circle flagged 9 and 23 additional unnecessary refusals.

## Reproduction

`bash projects/local-assistant/v4/train/train_portable.sh` downloads the mix and merged v2, trains and merges the adapter. The portable path passed a dry run only. The original `orchestrate_v4.py` launched `job.sh` on SageMaker `ml.g5.xlarge` with one A10G and used 23,117 billable seconds. The S3 initialization at `local-assistant/checkpoints/v2-merged/` is mirrored at `frankzhu1994/qwen35-4b-local-assistant-v2-merged` (public, no HF token required). The matched evaluation (`run.command`, `rerun_local.py`, about 84 minutes of evaluation on one H100 plus a llama.cpp build) needs no Modal, AWS or Hugging Face token. It clones the pinned public ACEBench and When2Call, builds llama.cpp b12907, downloads the public v4 GGUF, converts the base GGUF from public Qwen/Qwen3.5-4B (SHA-256 checked) and runs each model three times with server seeds 0, 1 and 2. ACEBench needs no key; free-text When2Call labels need `OPENAI_API_KEY`, and `summarize.py` recomputes the table from the saved labels without one. The published numbers came from the Modal launcher `modal_eval.py` (provenance; needs a Modal account). The scripts exist on the submitted commit, not on the base commit. To score the published GGUF directly, serve it and run the manifest’s `eval_command` (temperature 0; set the server seed with `llama-server --seed`; use a fresh `ACE_OUT` each time). Training ran on one A10G, which is outside the listed hardware, and its seed is unknown. The H100 spread is repeated-evaluation variation at temperature 0 (probably timing-dependent batching; not isolated), and the comparisons lack paired confidence intervals.

## Training data

Across 35,422 training user turns, one exact normalized match occurred on line 239 against the When2Call MCQ test, outside the 600-item generation sample. Of 138 rows sharing a word 8-gram with ACEBench, only replay line 5,287 met the 50% overlap threshold. Its weekday alarm dialogue and target call differ from the benchmark. Both line numbers are one-based.

Despite a confirmation requirement, 867/4,000 multi-turn rows book a slot in the first assistant turn and 312 only in the second (1,179 across either turn). The mix also labels empty strings as type errors in 427/2,196 parameter-error rows and includes 11 ToolACE calls missing from their tool lists. Hosts should enforce booking confirmation. Future training should correct these rows. The project reuses xLAM-60k, ToolACE, When2Call SFT, ACEBench, Qwen3.5-4B, Halo and llama.cpp.

## Acknowledgment

- Rules read and accepted by: @Xuefeng-Zhu, 2026-12-08
