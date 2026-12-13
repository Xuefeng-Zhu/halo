# GGUF files used for evaluation

| Model | Filename | Bytes | SHA-256 |
|---|---|---:|---|
| Qwen/Qwen3.5-4B | `qwen35-4b-base-Q4_K_M.gguf` | 2,815,884,576 | `9d0f54c86adc14e336f909bf615c81fae5b5651d7a260938447f7192b3611b66` |
| Merged v4 | `qwen35-4b-v4-Q4_K_M.gguf` | 2,741,241,760 | `dd49131d0d6dda58b929eda911c5afa9f33a6209149301a8665d18c874cdade5` |

Both hashes were computed from the local evaluation files. The published v4 file has the same size and SHA-256 in Hugging Face LFS. [v4 model files](https://huggingface.co/frankzhu1994/qwen35-4b-local-assistant-v4/tree/main)

The base conversion script downloaded Qwen/Qwen3.5-4B without pinning a revision. Neither the script nor its log identifies the Hub commit. From the original working directory, it used llama.cpp b12907 to convert the snapshot to BF16 and quantize it:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B', local_dir='raw/qwen35-4b-full')"
python llamacpp/llama.cpp-b12907/convert_hf_to_gguf.py raw/qwen35-4b-full --outtype bf16 --outfile gguf/qwen35-4b-base-bf16.gguf
llamacpp/llama-b12907/llama-quantize gguf/qwen35-4b-base-bf16.gguf gguf/qwen35-4b-base-Q4_K_M.gguf Q4_K_M
```
