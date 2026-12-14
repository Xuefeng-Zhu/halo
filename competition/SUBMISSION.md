# Train Gemma 4 on two H200s with batched sliding attention and a tiled softcapped head

Team lead: @Xuefeng-Zhu

Track opt-gemma · sft-step-time · google/gemma-4-26B-A4B-it · gemma4-26b-a4b-sft-ep2

The public fork branch is [`opt-gemma`](https://github.com/Xuefeng-Zhu/halo/tree/opt-gemma). The [technical article](https://huggingface.co/spaces/frankzhu1994/halo-gemma-ep2-h200) details the measurements.

## Result

The reference kit reported noise-adjusted throughput of **5,598.0 → 6,519.9 tokens/s/GPU (+16.47%)** on two H200s, using the geometric mean over co-fitting points. The [report](opt_gemma_ep2/report.txt) includes out-of-memory outcomes. The [measurement record](opt_gemma_ep2/result.json) and [launch logs](opt_gemma_ep2/measurements.zip) contain the evidence.

## How it works

Halo shifts and compacts valid targets, projects BF16 token tiles and reduces cross entropy in FP32. A single sliding call serves independent aligned masks. Fused RoPE and grouped stochastic AdamW reduce launches. When memory pressure rises, early EP2 layers move eligible saved activations to pinned host memory.

Each batch row keeps its own attention intervals and its own causal shift. The head saves BF16 scores and tanh values, plus row statistics. Backward fuses the cross-entropy and softcap derivatives. One matrix multiply computes the projection’s contribution to the tied weight gradient. Calling for logits preserves the original forward. The optimizer keeps BF16 states and stochastic rounding. A fused kernel averages eligible expert gradients and sums their squares for clipping. The same DeepEP backend and Halo expert layers run in both versions.

## Reproduction

Use the public Hopper 1.3.1 image on a single NVLink node. Start with empty caches and separate scratch space in each checkout.

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Run it separately on the pinned base and this branch. The [engineering report](opt_gemma_ep2/REPORT.md) gives the full paired command.

Host transfers can limit throughput on long sequences. Points that fit only on the candidate add capacity and have no speed ratio.

## Prior work and materials

These reports suggested experiments. We implemented and tested our own code independently.

- [Rooster-Cogburn77](https://github.com/Rooster-Cogburn77/halo/blob/bf779329e6071ba1d9a5ef8781af7c9db3d2ecd1/competition/SUBMISSION.md)
- [Droptops](https://github.com/Droptops/halo/blob/769e5ab65a202f8428cd2c95b57c48042e0438ec/competition/SUBMISSION.md)
- [marcozzxx810](https://github.com/marcozzxx810/halo/blob/96465e43b4b56d373104e222b31fc1ff79debcd2/competition/SUBMISSION.md)
- [Kasempiternal](https://github.com/Kasempiternal/halo/blob/04f32cced5c19e2324c802d91310721dba358a4b/competition/SUBMISSION.md)
- [Kasempiternal measurement manifest](https://github.com/Kasempiternal/halo/blob/04f32cced5c19e2324c802d91310721dba358a4b/competition/submission.yaml)

## Platforms used

Hugging Face Jobs supplied the initial H200s for profiling. The paired comparison and cold reproductions each use two H200s in private Modal sandboxes. The implementation uses Halo, PyTorch, Triton, DeepEP, Transformers, TRL, Liger and FlexAttention. The model and UltraChat conversations are the pinned public inputs of the reference row.

## Acknowledgment

- Rules read and accepted by: @Xuefeng-Zhu, 2026-12-08
