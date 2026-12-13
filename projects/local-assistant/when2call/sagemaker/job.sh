#!/usr/bin/env bash
# SageMaker training-job entrypoint: build llama.cpp b12907 with CUDA, build w2c_mcq_score,
# run the 3 models sequentially with full GPU offload. Outputs -> /opt/ml/model
set -uo pipefail
D=/opt/ml/input/data
OUT=/opt/ml/model
mkdir -p $OUT/raw $OUT/logs /tmp/work
exec > >(tee -a $OUT/logs/job.log) 2>&1
trap 'echo TRAP_EXIT rc=$?; cp -f /tmp/work/*.log $OUT/logs/ 2>/dev/null' EXIT
echo "== env diag $(date -u)"
nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
which nvcc cmake gcc g++ make ninja curl; ls -d /usr/local/cuda* ; nvcc --version
gcc --version | head -1; cmake --version | head -1
nproc; free -g | head -2; cat /etc/os-release | head -2
export PATH=/usr/local/cuda/bin:$PATH
if ! command -v nvcc >/dev/null; then echo "NO NVCC"; exit 10; fi
if ! command -v cmake >/dev/null; then pip install -q cmake || exit 11; fi
cd /tmp/work
tar xzf $D/code/src.tar.gz
cd llama.cpp-b12907
echo "== cmake $(date -u)"
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=OFF > /tmp/work/cmake.log 2>&1 || { tail -40 /tmp/work/cmake.log; exit 12; }
echo "== build $(date -u)"
cmake --build build -j"$(nproc)" --target llama > /tmp/work/build.log 2>&1 || { tail -60 /tmp/work/build.log; exit 13; }
echo "== built $(date -u)"
LIB=$PWD/build/bin
ls $LIB | head -30
cd /tmp/work
gcc -O3 -std=c11 -Wall -Wextra -I llama.cpp-b12907/include -I llama.cpp-b12907/ggml/include \
  -o w2c_mcq_score $D/code/w2c_mcq_score.c -L$LIB -lllama -lggml -lggml-base -lstdc++ -lm -lpthread \
  -Wl,-rpath,$LIB || exit 14
export LD_LIBRARY_PATH=$LIB:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
for spec in "sft-v3 qwen35-4b-v3" "base-4b qwen35-4b-base" "sft-v2 qwen35-4b-v2"; do
  set -- $spec; tag=$1; g=$2
  echo "== MODEL $tag $(date -u)"
  out=$OUT/raw/$tag.jsonl
  for attempt in 1 2 3; do
    timeout 2h ./w2c_mcq_score -m $D/gguf/$g-Q4_K_M.gguf -i $D/code/prompts.bin -o $out \
      --threads 4 --ngl 99 --ctx 8192 --batch 512 --resume --heartbeat /tmp/work/$tag.hb 2>&1 | tee -a $OUT/logs/$tag.log | awk 'NR%25==1{print; fflush()}'
    rc=${PIPESTATUS[0]}; echo "rc=$rc attempt=$attempt"
    [ $rc -eq 0 ] && break
  done
  echo "== MODEL_DONE $tag $(date -u) lines=$(wc -l < $out)"
done
echo "== ALL_DONE $(date -u)"
