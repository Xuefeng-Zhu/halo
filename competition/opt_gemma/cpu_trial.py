"""One supplemental CPU trial from the current checkout. Run each side in a new process with a fresh dataset cache."""

import argparse
import cProfile
import json
import logging
import platform
import pstats
import resource
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from tokenizers import pre_tokenizers  # noqa: E402

from halo.data.pipeline import text_rows  # noqa: E402
from halo.data.pipeline.coordinated_map import (  # noqa: E402
    coordinated_filter,
    coordinated_map,
    coordinated_pack,
    scratch_dataset_maps,
)
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows  # noqa: E402
from halo.data.preprocessed.prepare_dataset_tool import (  # noqa: E402
    PrepareDatasetArguments,
    PreprocessingConfig,
    load_input_dataset,
    load_tokenizer,
    require_declared_columns,
)
from halo.data.preprocessed.tokenization import tokenize_dataset  # noqa: E402
from scripts.benchmarks.reference.preparation import OperationClock, digest_rows, file_sha256  # noqa: E402


def peak_mib() -> float:
    units = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units, 2)


def split_only(rows, tokenizer, config):
    """Ablation on the optimized checkout. Use the verified split with Halo's original scalar map and filter."""
    encoder = text_rows.build_document_encoder(tokenizer.backend_tokenizer)
    if encoder is tokenizer.backend_tokenizer:
        raise ValueError("This tokenizer does not qualify for the split ablation")
    tokenizer.backend_tokenizer.pre_tokenizer = encoder.pre_tokenizer
    del encoder
    mapped = coordinated_map(
        rows,
        text_rows.build_text_row_processor(tokenizer, config.max_length, truncate=False),
        desc="tokenizing train",
        num_proc=config.num_proc,
        remove_columns=list(rows.column_names),
    )
    result = coordinated_filter(mapped, is_valid_example, desc="filtering train", num_proc=config.num_proc)
    report_rejected_rows(len(rows), len(result), "tokenization")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    ablation = parser.add_mutually_exclusive_group()
    ablation.add_argument("--split-only", action="store_true")
    ablation.add_argument("--batch-only", action="store_true")
    parser.add_argument("--rows", type=int)
    args = parser.parse_args()
    config = PreprocessingConfig(
        model_name_or_path=str(args.model),
        mode="text",
        pack_sequences=True,
        packing_strategy="bfd",
        max_length=4096,
        num_proc=args.workers,
    )
    clock = OperationClock()
    logger = logging.getLogger("halo")
    logger.setLevel(logging.INFO)
    logger.addHandler(clock)
    logger.propagate = False
    result = {
        "supplemental": True,
        "split_only": args.split_only,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(),
        "versions": {
            key: version(key) for key in ("torch", "transformers", "tokenizers", "datasets", "pyarrow", "trl")
        },
        "workers": args.workers,
        "sample_sha256": file_sha256(args.sample),
        "tokenizer_sha256": file_sha256(args.model / "tokenizer.json"),
    }
    if args.batch_only:
        result["batch_only"] = True
    profiler = cProfile.Profile() if args.profile else None
    with tempfile.TemporaryDirectory() as tmp:
        source = PrepareDatasetArguments(input=str(args.sample), output=f"{tmp}/out")
        if profiler:
            profiler.enable()
        start = time.perf_counter()
        tokenizer = load_tokenizer(config)
        dataset = load_input_dataset(source)
        require_declared_columns(dataset, config, source.input)
        rows = dataset["train"]
        if args.rows:
            rows = rows.select(range(args.rows))
        loaded = time.perf_counter()
        with scratch_dataset_maps(f"{tmp}/maps"):
            if args.batch_only:
                # One identical pre-tokenization pass. The wrapper leaves the segments intact and
                # puts the pre-tokenizer outside the splitter's eligibility check.
                backend = tokenizer.backend_tokenizer
                backend.pre_tokenizer = pre_tokenizers.Sequence([backend.pre_tokenizer])
                if text_rows.build_document_encoder(backend) is not backend:
                    raise ValueError("The batch-only ablation requires an unsplit encoder")
            run = split_only if args.split_only else tokenize_dataset
            tokens = run(rows, tokenizer, config)
            end = time.perf_counter()
            if profiler:
                profiler.disable()
            result.update(
                input_rows=len(rows),
                load_s=loaded - start,
                elapsed_s=end - start,
                peak_parent_mib=peak_mib(),
                operations_s={op: finish - begin for op, begin, finish in clock.spans},
            )
            for label, columns in (("ids", ["input_ids"]), ("with_masks", ["input_ids", "attention_mask"])):
                digest = digest_rows(tokens, columns)
                result[label] = digest["content_sha256"]
            result.update(tokens=digest["tokens"], rows=len(tokens), tokens_s=digest["tokens"] / (end - start))
            packed = coordinated_pack(tokens, config.max_length, config.packing_strategy, num_proc=args.workers)
            check = digest_rows(packed, ["input_ids", "seq_lengths"])
            result.update(packed=check["content_sha256"], packed_rows=len(packed), packed_tokens=check["tokens"])
    if profiler:
        stats = pstats.Stats(profiler).strip_dirs()
        result["profile_self_s"] = [
            [f"{path}:{line} {fn}", calls, own, total]
            for (path, line, fn), (_, calls, own, total, _) in sorted(
                stats.stats.items(), key=lambda item: -item[1][2]
            )[:15]
        ]
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
