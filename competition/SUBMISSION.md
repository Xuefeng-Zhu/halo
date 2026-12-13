# Gemma raw text tokenization

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: tokenization
- Reference row: gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @Xuefeng-Zhu
- Intended public branch: opt-gemma (local only)

## What changed and why

The offline text bake spends time serializing the tokenizer, encoding documents and reading token lists back to filter them. This branch targets those operations.

## Result

Official measurement pending on a supported host.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

## What it builds on

Halo, its installed Hugging Face libraries and the row's pinned Gemma tokenizer and FineWeb-Edu data.

## Limits

This category measures preparation. Training speed and GPU memory are unmeasured.

## Acknowledgment

- Rules read and accepted by: @Xuefeng-Zhu, 2026-12-08
