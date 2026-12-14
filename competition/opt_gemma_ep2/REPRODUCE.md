# Reproducing Gemma 4 EP2

Use a normal Git clone of the `opt-gemma` branch with its history and the public `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image. For training, use a single host with two peer-connected H200s, the normal Linux ephemeral port range, sufficient pinned memory and at least 165 GiB of free scratch space. The measured host allowed 640 GiB of RAM. Host limits can affect activation offload.

## One point

Run the following inside the container, from the repository root, once per checkout. Use fresh caches for the pinned base and candidate. The reference kit downloads the public model and training data.

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

## Paired row

Start from a clean candidate checkout in a new container. The job interleaves both implementations. It takes considerably longer than the single-point command.

```bash
work=$(mktemp -d)
kit=scripts/benchmarks/reference/compare.py
python "$kit" run gemma4-26b-a4b-sft-ep2 \
  --base b9da225f323f6deb8153d9db6b7fc401abca8b73 \
  --root "$work/data" --out "$work/results" --timeout 600 --repeats 3
python "$kit" report "$work/results"
```

## Check the archived measurements without GPUs

The measurements archive holds the independent paired job. It includes the kit result, search probes, warm-ups, logs, configs and per-step records. The diagnostics archive contains the replay script, analysis helpers, intermediate experimental patches, timing data and checks. It includes negative results. URLs and transient host identifiers have been redacted where applicable. Neither archive contains model weights or the training corpus.

From the candidate repository root, run the following in a POSIX shell with Python 3.12, PyYAML, Git and the Halo image dependencies. The scripts read the existing Git history and operate in new scratch directories.

```bash
tools=competition/opt_gemma_ep2
proof=$(mktemp -d)
python -m zipfile -e "$tools/diagnostics.zip" "$proof"
python -m zipfile -e "$tools/measurements.zip" "$proof/raw"
(cd "$proof" && sha256sum -c SHA256SUMS)
bash "$proof/reproduce.sh" "$proof/replay" verify
```

The measured parent is `4a6cf7ce773706815628fa8facca7aed3471b9a3`. The runner applied the GPU patch on top of that commit. Verification reconstructs this state, checks the per-file hashes, repeats the kit verdict and compares the recalculated summaries. The Git diff fingerprint includes abbreviated object labels. The scratch clone uses the original seven-digit abbreviation. The final submission commit adds the GPU changes and the competition materials together. The earlier CPU preparation work in the parent is outside the SFT score.

## Optional diagnostics

On the same GPU setup, after extracting both archives, use a fresh scratch path per run. The development harness runs unscored training and profiling. No experimental communication object, graph replay or prototype grouped GEMM is enabled in the submitted training code.

```bash
bash "$proof/reproduce.sh" "$proof/attention" profile study1
bash "$proof/reproduce.sh" "$proof/head" profile integrate1
bash "$proof/reproduce.sh" "$proof/combined" profile focus1
bash "$proof/reproduce.sh" "$proof/graphs" profile pilot4
```

The timing budgets can end a diagnostic sequence early. The archived pilot2 includes a failed numerical check. Pilot3 did not complete cold training. The baseline-profile folder contains selected early CUDA event and kernel records for the bottleneck analysis. Only the paired reference row supplies the manifest result.
