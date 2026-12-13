# v7-blend: linear interpolation of the merged v4 and v6 weights

Approved by the owner on 7 December 2026, 12:50 PM PT.

## How the weights relate

- `raw/v4-merged` is the merged v4 model (full weights, bf16).
- v6 was trained as a LoRA adapter on top of the merged v4 checkpoint
  (`local-assistant/checkpoints/v4-merged/`, v4 weights plus the v2 tokenizer files).
  `raw/v6-merged` is that v4 checkpoint with the v6 adapter merged in.
- The two merged checkpoints have identical tensor lists, configs and tokenizer files.
  248 of 426 tensors differ; embeddings and norms are unchanged. The relative size of
  the v6 change is about 0.3% of the v4 weight norm.

So `W = (1 - a) * W_v4 + a * W_v6` is the same as adding `a` times the v6 LoRA delta to v4.

## Files

- `blend.py`: streams tensors one at a time, blends in float32, casts back to bf16, writes a `blend_manifest.json`.
- `orchestrate_v7blend.py`: uploads the blend GGUF (Q4_K_M, llama.cpp b12907, same as v4/v6), runs the ACEBench and When2Call 600 SageMaker eval jobs one at a time on `ml.g5.xlarge`, scores both, runs the resumable Terra judge, writes the gate report. Status: `/workspace/local-assistant-work/v7blend/STATE.json` (`gpu_busy`, `current_job`).
- `finish_w2c_score.py`: v6's resumable Terra judge with `--variant`.
- `gates.py`: gate vs v4 plus a three-way comparison (blend, v4, v6).
