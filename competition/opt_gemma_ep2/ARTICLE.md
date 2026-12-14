# Where Gemma 4 spends a training step on two H200s

Team lead: @Xuefeng-Zhu

White Circle Halo Competition · `opt-gemma` · full supervised fine-tuning

The largest time saving I found in a single ablation came from how Halo handled five short sequences. At 1,024 tokens per sequence, the sliding-window layers used a fallback whose backward kernels took 152 ms in one GPU trace. At 2,048 tokens, Halo already used FlexAttention but called it separately for each sequence. Both batches could use one FlexAttention call per sliding layer while keeping the sequences isolated.

## Reference benchmark

I used Halo’s unchanged `gemma4-26b-a4b-sft-ep2` row. Each successful launch trains for 25 updates. The kit measures updates 6–25 and interleaves three measured launches per side after warm-up. It tests batch one and the baseline’s largest fitting batch at each length from 1,024 to 32,768 tokens. A shape that fits only on the candidate demonstrates additional capacity. Throughput comparisons require both sides to finish.

On two H200s, the kit’s noise-adjusted throughput rose from **5,598.0 to 6,519.9 tokens/s per GPU** across the 5 matched shapes. Halo reported **1.1647× (+16.47%)** after applying the row’s noise rule. The run passed the reference checks. These are my measurements. The organizers run their own evaluation.

| Tokens × batch | Base | Optimized | Counted ratio | Peak GiB, base / optimized |
|---|---:|---:|---:|---:|
| 1,024 × 1 | 2,785.5 | 3,083.3 | 1.107× | 101.9 / 100.5 |
| 1,024 × 5 | 7,318.1 | 9,868.0 | 1.348× | 126.0 / 123.3 |
| 2,048 × 1 | 5,014.4 | 5,655.4 | 1.128× | 101.9 / 100.5 |
| 2,048 × 2 | 7,420.2 | 8,502.2 | 1.146× | 118.1 / 116.5 |
| 4,096 × 1 | 7,248.1 | 8,053.3 | 1.111× | 121.9 / 120.4 |
| 8,192 × 1 | OOM | 1,890.2 | — | OOM / 108.9 |
| 16,384 × 1 | OOM | 1,464.7 | — | OOM / 115.0 |
| 32,768 × 1 | OOM | OOM | — | OOM / OOM |

I show each distinct shape once. Where the baseline cannot fit a single sequence, the kit still attempts batch one. Each rate is the median of three launches, in tokens/s per GPU. Peak allocation is the maximum across those launches. OOM indicates that a run exhausted GPU memory. The score counts changes inside the noise margin as 1×. I used a fresh, independent comparison after an earlier attempt hit its time limit. All table entries come from the independent run. The [code and measurement logs](https://github.com/Xuefeng-Zhu/halo/tree/opt-gemma/competition/opt_gemma_ep2) include the failed capacity probes.

## What changed

**Sliding attention.** For aligned batches on Hopper, I join the token dimension and offset each query’s allowed key interval by its row’s starting position. This keeps causal and window boundaries inside each batch row. At 2,048 × 2, the number of sliding-attention forward calls per step fell from 50 to 25. For eligible BF16 sliding layers with 256-wide heads, 16 query heads and eight key/value heads, I used eight warps per backward block. Unsupported masks keep the original dispatch.

**Optimizer and gradients.** I grouped up to 256 tensors per BF16 AdamW launch on eligible Gemma MoE models, retaining stochastic rounding. On contiguous expert gradients, a single pass applies EP2 averaging and accumulates the local squared norm for clipping. The rotary embedding kernel combines the operations within each query or key rotation.

**Memory.** I shift labels within each batch row, select supervised tokens and project at most 1,024 at a time against the full vocabulary. Triton combines the cross-entropy and softcap derivatives. The loss keeps the trainer’s distributed denominator, and the same selection feeds accuracy and entropy. For larger inputs, selected early layers can move saved activations to pinned host memory at their original precision. Backward waits for the copies. This trades transfer time and host RAM for GPU capacity without recomputing activations.

## What the ablations showed

These are instrumented training-body times from separate development stages. I used the slower rank’s median over steps 6–15 and 20–25, excluding the profiler step and its aftermath. The first three rows average two trials per side. The last has one per side. The differences cannot be added to predict the reference score.

| Change | Tokens × batch per GPU | Disabled, ms | Enabled, ms |
|---|---:|---:|---:|
| Join sliding windows | 1,024 × 5 | 680.54 | 545.50 |
| Join sliding windows | 2,048 × 2 | 525.48 | 505.68 |
| Group AdamW updates | 4,096 × 1 | 529.28 | 513.28 |
| Tile the vocabulary projection | 4,096 × 1 | 497.05 | 499.72 |

The AdamW trace showed 627 update kernels falling to three while their cumulative device time rose from 47 to 49 ms. The step timing is consistent with less launch overhead. I kept the tiled head for memory. Peak allocation fell from 121.94 to 120.34 GiB despite the slight slowdown.

Three expert matrix operations ran 1.11–1.13× faster in isolation at 4K. With those kernels enabled, a separate training diagnostic took 506.12 ms versus 494.28 ms for the control. Routes and unsharded parameter addresses changed across steps, so I restricted CUDA Graphs to the router or dense MLP and supplied current weights at replay. Both variants added 2–4 GiB without reducing the median time. A peer-copy replacement for DeepEP saved 1.09 ms, smaller than the 1.38 ms difference between control runs. I left all three prototypes out.

## Correctness and limits

An early softcap backward implementation failed the next-step loss check after an optimizer update. Computing the exponential before dividing by the FP32 normalization sum passed the same check. In a separate 4,096-token test with tied weights, 262,144 vocabulary entries and ignored labels, relative L2 errors were 5.35e−6 for input gradients and 4.44e−5 for weight gradients. The kit checks batch identity and loss trajectories. Twenty-five updates cannot establish long-run convergence, and available host memory limits offload.

## Reproduction

Use a clean [candidate checkout](https://github.com/Xuefeng-Zhu/halo/tree/opt-gemma) with the [baseline commit](https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73) in its history. Run from the repository root in `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on an idle, peer-connected H200 pair. The first command previews one point. Use a fresh container and empty caches for the paired run.

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1

work=$(mktemp -d)
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 \
  --base b9da225f323f6deb8153d9db6b7fc401abca8b73 \
  --root "$work/data" --out "$work/results" --timeout 600 --repeats 3
python scripts/benchmarks/reference/compare.py report "$work/results"
```

## Platforms used

- **Hugging Face Jobs** ran the attention and optimizer studies on two H200s, including 20 instrumented training runs and four communication-overlap trials.
- **Modal** provided two H200s per run for the reference comparison and independent checks, including two cold 4K launches and eight instrumented 4K runs. Using the same GPU architecture allowed direct checks of Hopper-specific kernels.

## Third-party materials

Halo’s reference recipe uses [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` and the `train_sft` split of [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) at `8049631c405ae6576f93f445c6b8166f76f5505a`. The reference environment used PyTorch 2.11.0+cu130, CUDA 13.0, Transformers 5.26.0 and Triton 3.6.0. I kept BF16, expert parallelism across two GPUs, seed 42, gradient accumulation of one and checkpointing disabled. The implementation builds on [Halo](https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73), PyTorch FSDP2 and FlexAttention, Transformers, Triton, Liger Kernel and DeepEP.

Public reports by [Rooster-Cogburn77](https://github.com/Rooster-Cogburn77/halo/blob/bf779329e6071ba1d9a5ef8781af7c9db3d2ecd1/competition/SUBMISSION.md), [Droptops](https://github.com/Droptops/halo/blob/769e5ab65a202f8428cd2c95b57c48042e0438ec/competition/SUBMISSION.md), [marcozzxx810](https://github.com/marcozzxx810/halo/blob/96465e43b4b56d373104e222b31fc1ff79debcd2/competition/SUBMISSION.md) and [Kasempiternal](https://github.com/Kasempiternal/halo/blob/04f32cced5c19e2324c802d91310721dba358a4b/competition/SUBMISSION.md) informed the choice of experiments and comparison points. I used Codex to develop and test an independent implementation.
