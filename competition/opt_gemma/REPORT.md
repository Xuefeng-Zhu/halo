# Faster raw text tokenization for Gemma 4 in Halo

Team lead: @Xuefeng-Zhu

## Result and scope

One Apple M2 CPU worker tokenized 10,000 FineWeb-Edu documents in **11.74 s** versus **22.14 s** on the pinned base. Median throughput rose **1.89×** over three fresh processes per side. This measures the offline text path with Google's tokenizer. The comparison excludes packing, training and download time. The official score, training step time and device memory remain unknown. The full reference command stopped before timing because macOS lacks the Linux CPU affinity API.

The candidate targets `opt-gemma`, category `tokenization`. Of the two CPU rows, `gemma4-26b-a4b-tokenization-cpu16` measures the changed stage directly in text tokens/s, including loads. The data-processing row also packs, saves and reads the dataset and measures input rows/s. No training kernel changed.

## Platforms used

Local Apple M2, four performance and four efficiency cores, 8 GiB unified memory, Darwin 25.6 arm64, about 48 GiB disk free at discovery. No NVIDIA GPU, CUDA, Triton, FlashAttention, GPU interconnect or running Halo container. Python 3.12.13, PyTorch 2.11.0 CPU, Transformers 5.26.0, Tokenizers 0.23.3, Datasets 5.2.0, PyArrow 24.0.0 and TRL 1.14.2. Codex assisted development and review. No partner compute ran.

| Input | Revision or source |
|---|---|
| whitecircle/halo, competition, release 1.3.1 | `b9da225f323f6deb8153d9db6b7fc401abca8b73` |
| Measured implementation | `4697d0ad19a95b28c0e010bcd516c17e34b04336` |
| google/gemma-4-26B-A4B-it | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, public tokenizer and configuration only |
| HuggingFaceFW/fineweb-edu, sample-10BT | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, train, first 100,000 rows of `sample/10BT/000_00000.parquet` |

## Where the baseline spends time

The scalar map calls the tokenizer once per document, appends EOS and writes IDs and masks. A second pass reads the lists back to reject invalid rows. Halo also fingerprints the callable and transports it to workers. Profiling 2,000 documents before the change exposed both tokenizer serialization and row conversion. On 100,000 documents the map dominated even with serialization amortized.

The table uses one unprofiled base pass and Halo's operation logs. Shares refer to the 201.05 s preparation window. The bound removes one stage entirely, using 1/(1 − share). Peak temporary storage per operation was unavailable. The parent's high-water mark at the end of this pass was 995.89 MiB.

| Operation | Seconds | Share | Peak temporary | Change | Ceiling | Engineering / correctness risk |
|---|---:|---:|---|---|---:|---|
| Map including encoding and writes | 146.66 | 72.94% | Unknown | Batched Rust calls and typed Arrow output | 3.70× | Moderate / EOS, boundaries, order |
| Reject invalid rows | 49.63 | 24.68% | Unknown | Decide before writing | 1.33× | Low / entire empty shard |
| Tokenizer and source loads | 3.91 | 1.95% | Unknown | Keep inside timer | 1.02× | Low / cache state |
| Remaining setup and bookkeeping | 0.86 | 0.43% | Unknown | Preserve checks | 1.004× | Low / cache identity |

## Design

### Batch documents and reject rows once

The offline path in `halo/data/preprocessed/tokenization.py` uses the coordinated map on unformatted text with the stock Gemma tokenizer. It preserves the worker count and source order. Each batch holds at most 64 inputs. The map subdivides a batch before the sum exceeds 1,048,576 characters and encodes an oversized document alone. This limits simultaneous Rust encodings. A single long document and the output table can still be large.

In `halo/data/pipeline/text_rows.py`, `encode_batch_fast` skips offsets and automatic special tokens. Each document keeps its own encoding. The scalar and batched paths share truncation and EOS handling. Packed input stays untruncated. The unpacked path reserves an EOS slot when requested. Only nonempty final sequences from nonempty strings survive. The mask is all ones, so this implements the original validity check. The int8 mask shares Arrow list offsets with the int32 IDs. The schema holds even when a whole worker emits no rows. Rejection counts and the all-dropped error remain in place.

### Cache identity

The map passes the Rust backend as a worker argument. Its type alone cannot identify the tokenizer. The coordinated cache key includes a SHA-256 of the serialized pipeline alongside the scalar field, length and EOS settings. This avoids reconstructing and serializing Python vocabulary and merge tables. Halo still owns worker coordination and caching.

Custom classes, formatted datasets, completion labels, active padding or truncation, split special tokens and stochastic BPE use the scalar path. The scalar cache key now distinguishes special-token splitting. Chat, images, packing policy, label generation, model code and dependencies stay unchanged.

## Local measurements

Each process loaded the tokenizer and the same local Parquet into a fresh Datasets cache, with one map worker, one OpenMP thread and Tokenizers parallelism disabled. The clock ran from tokenizer load through the return of `tokenize_dataset`. File hashing, imports and post-run checks were outside it. The OS page cache could persist. PyArrow reported blocked hardware queries in the local sandbox. Both sides used the same settings. On macOS a separate import hook loaded just Halo's unchanged `find_generation_config` definition from the model builder to avoid importing Triton. The text path does not call it. The local environment also had a boto3 and botocore version conflict outside this Parquet path. Neither checkout nor the official CLI uses this hook in a reference run.

| 10,000 rows, 10,283,551 tokens | Run 1 tokens/s | Run 2 | Run 3 | Median tokens/s | Median seconds | Median parent peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Base | 464,491 | 418,334 | 502,546 | 464,491 | 22.139 | 907.52 |
| Candidate | 772,014 | 875,832 | 945,391 | 875,832 | 11.741 | 1,010.14 |

Order was base, candidate, candidate, base, base, candidate. Applying the kit's `noise_margin` function to these local rates gives 36.26%. These diagnostics lack official warm-ups, CPU affinity, cgroup checks and a qualifying report. The host was shared, including light development and local setup activity during the series. Median parent peak rose by 102.62 MiB. Variation between launches was larger. Peak RSS includes imports and excludes child processes. There is no reliable memory saving.

On the full 100,000 rows, both sides produced 103,527,061 tokens. All three ordered digests matched, including all 22,159 packed rows and 90,458,604 packed tokens. One base pass took 201.05 s at 514,928 tokens/s and one final pass took 103.82 s at 997,216 tokens/s. That 1.94× observation is less reliable than the repeated measurement. The runs took place at different times, and the base shared the host with other work. Parent peak rose from 995.89 to 1,069.34 MiB. The final map took 100.12 s, leaving encoding and Arrow writes as the largest remaining cost.

### How much the extra pass costs

On the same 10,000 documents, restoring the separate validity filter after the new map gave a median 695,717 tokens/s, 14.78 s and 1,022.66 MiB over three additional trials. The filter took a median 3.83 s. Every row survived, so the second pass saw the same lists as the original filter. The map with that pass was 1.50× the base rate. The final rate was 1.26× that control. The two diagnostic margins were 21.18% and 20.68%, respectively. These runs followed the main series and share its host variability.

## Ablations and profiler

Development runs on the same 10,000 documents overlapped other local work. The table includes every variant, with three measurements each. The high noise prevents a clean attribution from this series alone. Ratios are raw medians, including the slowdown within noise.

| Development variant | Median tokens/s | Relative to base | Margin | Median parent peak MiB |
|---|---:|---:|---:|---:|
| Base | 441,596 | 1.00× | — | 978.19 |
| A, initial batching | 886,456 | 2.01× | 32.72% | 1,039.48 |
| B, split only on scalar path | 323,912 | 0.73× | 32.72% | 932.25 |
| A and B with Rust state hash, before character limit | 672,667 | 1.52× | 50.33% | 787.00 |

B split deterministic BPE work only where vocabulary inspection excluded any crossing merge. It also copied the tokenizer. On a second serial comparison with hashing, batching and length guards held fixed, a single-element pre-tokenizer sequence disabled the extra split. That control measured 949,925 tokens/s and 1,077.50 MiB. With splitting, the medians were 960,062 and 1,073.59 MiB. The 1.011× ratio is inside a 19.32% margin. Splitting lost two of three pairs.

The split variant at `6b392d98` did better on one 100,000-row run, 83.47 s against 106.92 s for the control. Its separate 10,000-row base comparison also reached 2.23×. These results merit investigation for large serial jobs. With 6,250 documents per worker on the target row, the setup cost and extra tokenizer copy are harder to justify. The final path keeps Gemma's own pre-tokenizer. No additive gain is assumed.

Two cProfile traces on the first 2,000 documents show the distinction between encoding time and Python overhead. Base called `encode_batch` 2,000 times, taking 2.298 s of self time. The final implementation called `encode_batch_fast` 32 times, taking 2.296 s. Base had 2,070,144 `pickle.save` calls with 2.041 s self time and 2,004 column extractions with 0.871 s. Neither appears in the candidate's top 15. Its encoder serialization took 0.278 s. The observed gain comes largely from removing surrounding work. Profiling inflates Python costs, so the profiled wall times of 14.90 and 5.03 s are excluded from rates.

## Correctness and generalization

The supplemental harness digested ordered IDs, then IDs with masks, then BFD-packed IDs with sequence lengths at 4,096. It checked the packed stream separately because the packing policy handles overflow. The first 2,000 documents also matched in a two-worker run. The separate replay environment paired boto3 1.43.117 with the same version of botocore. It passed all 32 new tests and a fresh 2,000-row parity check. The archive covers 51 runs grouped by input size. Raw runs, profiles and tiny-model loss curves are in [local.json](local.json).

The targeted CPU suite passed 122 tests plus 20 subtests across preparation, cache naming and Gemma batching. Cases include three random text seeds, Unicode, special tokens, EOS absent or disabled, lengths 1, 7, 9 and 13, truncation, rejected workers, changing cache state and BFD, BFD split and wrapped packing. The native full conventions suite stopped at collection in 35 modules due to missing dependencies including Triton. The 19 portable convention modules passed 210 tests and 4,121 subtests on rerun. The wider packed-collator test also needed wandb.

On a synthetic two-layer Gemma 4 MoE with four experts and top-2 routing, each of four comparisons ran 16 AdamW steps. Each update accumulated two microbatches of sizes two and one with padding, ignored labels and truncation at 23. Seed 11 used no checkpointing, seed 23 used nonreentrant checkpointing. Both ran in FP32 and BF16. Every loss, available parameter gradient and updated parameter matched exactly within each comparison. This implies zero maximum and mean absolute error, zero relative L2 for nonzero references and cosine 1 for nonzero gradients. The tied embedding had a nonzero gradient. Integer IDs have no input derivative.

These tests establish stream equivalence on the sampled text. They cannot establish training performance, convergence, GPU numerics, distributed parity or throughput on 16 workers. No routing code changed. Empty experts, extreme routing skew, all-ignored training batches, noncontiguous GPU tensors and distributed reductions remain untested.

## Reproduction

Use a clean checkout mounted at `/workspace` in the Halo 1.3.1 image on x86-64 Linux. The host needs an eligible GPU and 16 usable CPUs after affinity and quota. In these examples `/scratch` is an existing persistent mount outside the checkout. From the checkout root with `whitehalo` set up, run the following commands.

```bash
export HALO_SCRATCH=/scratch
whitehalo shell -- bash competition/opt_gemma/reference.sh /scratch/gemma-fresh
# Separate diagnostic only on a machine with two suitable GPUs
whitehalo shell -- bash competition/opt_gemma/reference.sh /scratch/gemma-ep2 gemma4-26b-a4b-sft-ep2
```

Inside the image, the manifest command and the full comparison are separate operations. The wrapper above runs the comparison and report. Use a new root for the manual equivalent.

```bash
kit=scripts/benchmarks/reference/compare.py
row=gemma4-26b-a4b-tokenization-cpu16
base=b9da225f323f6deb8153d9db6b7fc401abca8b73
python "$kit" measure "$row"
python "$kit" run "$row" --base "$base" --repeats 3 --root /scratch/gemma-manual
python "$kit" report "/scratch/gemma-manual/results/$row"
python -m pytest -m cpu tests/cpu/data/test_gemma_text_batches.py tests/cpu/data/test_preprocessing.py tests/cpu/data/test_cache_file_naming.py
python -m pytest -m cpu tests/cpu/conventions
```

For supplemental measurements, create separate clean clones at the base and the measured implementation. In the image, set `BASE_TREE` and `HEAD_TREE` to their absolute paths. The commands below fetch public inputs once. The raw 10,000-row slice used the first PyArrow batch. If Parquet byte layout differs across writers, verify the text hash and ordered digests. The harness reads Halo from its current working directory.

```bash
cd "$HEAD_TREE"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
export D=$(mktemp -d /scratch/gemma-local.XXXXXX)
python - <<'PY'
import os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from scripts.benchmarks.reference.preparation import fetch_sample
d = Path(os.environ["D"])
snapshot_download("google/gemma-4-26B-A4B-it", token=False, local_dir=d / "gemma",
    revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    allow_patterns=["tokenizer.json", "tokenizer_config.json", "config.json"])
fetch_sample(d / "fineweb.parquet")
batch = next(pq.ParquetFile(d / "fineweb.parquet").iter_batches(batch_size=10000, columns=["id", "text"]))
pq.write_table(pa.Table.from_batches([batch]), d / "subset.parquet")
PY
trial="$HEAD_TREE/competition/opt_gemma/cpu_trial.py"
for tree in "$BASE_TREE" "$HEAD_TREE" "$HEAD_TREE" "$BASE_TREE" "$BASE_TREE" "$HEAD_TREE"; do
    (cd "$tree" && HF_HUB_OFFLINE=1 HF_DATASETS_CACHE=$(mktemp -d "$D/cache.XXXXXX") \
        python "$trial" "$D/gemma" "$D/subset.parquet")
done
```

Use `fineweb.parquet` for the full check. Use `--rows 2000 --profile` for cProfile, `--rows 2000 --workers 2` for worker parity and `--separate-filter` on the final branch for the all-valid filter control. The initial batching and combined experiments are `774785d6` and `f6edc133`. The harness at `09c988f3` can replay the earlier `--split-only` and `--batch-only` controls from compatible splitter checkouts. The [checklist and experiment log](CHECKLIST.md) cover the failed preflights and remaining release checks.

## Training path and remaining opportunities

The following are inspection findings. No device trace, kernel timing, GPU peak, bandwidth or occupancy measurement exists here. The reference configs take precedence over example recipes. All row names below use the `gemma4-26b-a4b-` prefix. Checkpointing means activation recomputation, including resolved defaults.

| Row | Sequence × per-device batch | Checkpointing | Window or checks |
|---|---|---|---|
| sft-ep2 and sft-ep8 | 1,024 through 32,768, powers of two, 1 and largest fitting | Off | 25 steps, time 6–25, digests and loss series. EP8 has a 49,152 token cap. |
| smpo-ep8 and dpo-lora-ep8 | 4,096 × 4 | On | 100 steps, digests and method signals |
| reward-ep8 | 4,096 × 4 | Off | 100 steps, digests and finite values |
| embedding-ep8 | 512 × 1 and largest fitting | Off | 100 steps, digest, early loss and signals |
| self-distill-ep8 | 4,096 × 1 and largest fitting, 16,384 × 1 | On | 25 steps, SFT loss checks |
| offline-grpo-ep8 | 6,144 × 8 | On, reentrant | 100 steps, digest, first and mean loss |

SFT uses the canonical UltraChat data at `8049631c405ae6576f93f445c6b8166f76f5505a`, seed 42, one accumulation step and BF16. Long-context entries add 64k and 128k. The kit checks identical batches, finite losses, each step and the pooled mean after step 1. The kit widens each base range on both sides. The first band uses the larger of 1% of the base median magnitude or twice its range. Step 2 uses 5% or twice the range. Later steps use 5% or 35 ranges. EP2 at 1,024 × 1 has a 24.5% floor and two ranges from step 3. The mean tolerance is the greater of 0.5% or the kit's pooled standard error scaled by 4.55 at three or four repeats and 3.2 thereafter. These limits were never applied to the CPU proxy.

- **Projection and loss.** The composite wrapper blocks TRL chunking and Liger fused CE. A tied projection to 262,144 columns at 32k would occupy 16 GiB for BF16 logits alone. Measure it first. A chunked supervised projection would need exact causal shifts, softcap 30, stable log-sum-exp, ignored and empty targets, entropy and accuracy, auxiliary losses, tied gradients, accumulation and distributed normalization. Calls requesting logits still need the full output.
- **Recomputation.** SFT has none to remove. On enabled rows, profile retained bytes and backward cost per attention and expert block before trading saved activations for recomputation. Preserve RNG and a memory reserve.
- **Experts.** Halo already uses the sibling router, DeepEP transport, counting sort, grouped GEMM, fused GeGLU and weighted unpermutation. Trace capacity exchange, imbalance and backward collectives before considering overlap. Test empty and skewed experts and route order first.
- **Attention.** Scaled embeddings feed layers with QK normalization and rotary positions. Halo caches Flex masks and uses grouped queries for 256-wide sliding heads with a 1,024 window. The 512-wide global path avoids KV repetition where the score budget permits and falls back to per-document SDPA. Check mask construction, copies and position boundaries in packed traces before changing dispatch.
- **Synchronization and transfer.** Sequential loading already uses two workers, pinned memory and nonblocking transfers. Trace data waits, mask scalar reads, metric collection, gradient synchronization and finite checks around fused AdamW. Keep required logging and error handling. No evidence here supports extra prefetching or relaxed checks.

For a device study, compare forward, backward and optimizer ranges in an independent trace, inspect DeepEP and NCCL waits and measure peak allocated and reserved memory. Use the untouched kit separately for scored timings. A focused existing probe is `python tests/gpu/profiling/benchmark_gemma4_attention.py --backend halo --layer sliding --seq 8192 --out /tmp/slide.json`.
