# Batch Gemma documents and filter before writing Arrow

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: tokenization
- Reference row: gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @Xuefeng-Zhu
- Intended public branch: opt-gemma (local only)

## What changed and why

Halo's offline text bake calls the stock Gemma tokenizer on bounded groups of independent documents. It skips offsets and hashes the serialized Rust encoder for cache identity. It builds typed Arrow lists, shares offsets with the mask and rejects empty rows before writing. This avoids a second pass over the token lists while preserving document order and EOS behavior.

## Result

Official measurement is pending. The local host lacks Linux CPU affinity. The [engineering report](opt_gemma/REPORT.md) includes the supplemental CPU trials and the [experiment log](opt_gemma/CHECKLIST.md) records failed attempts.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

## What it builds on

The implementation uses Halo's coordinated map, Hugging Face Tokenizers, Datasets, PyArrow and the row's pinned Gemma tokenizer and FineWeb-Edu data. No external submission code was reused.

## Limits

This path covers offline raw text. Host memory may rise. Custom tokenizer classes and stateful configurations keep the existing path. Training speed and GPU memory are unmeasured.

## Acknowledgment

- Rules read and accepted by: @Xuefeng-Zhu, 2026-12-08
