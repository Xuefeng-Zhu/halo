#!/usr/bin/env bash
# SageMaker training-job entrypoint for ACEBench (zh+en, non-agent categories).
# Builds llama.cpp b12907 (CUDA, server) unless a prebuilt cache is present in channel "cache",
# then serves each GGUF with llama-server and runs ace_gen.py. Outputs -> /opt/ml/model
# HISTORICAL: this is the A10G SageMaker path behind the earlier single-run scores. Its DLC image
# (pytorch-training 2.5.1-gpu-py311) has Python 3.11, so ace_gen.py is called with --allow-python-other;
# the ACEBench parser preflight still runs before inference. Current scores: results/h100_eval/.
set -uo pipefail
D=/opt/ml/input/data
OUT=/opt/ml/model
mkdir -p $OUT/raw $OUT/logs /tmp/work
exec > >(tee -a $OUT/logs/job.log) 2>&1
trap 'echo TRAP_EXIT rc=$?; cp -f /tmp/work/*.log $OUT/logs/ 2>/dev/null' EXIT
echo "== start $(date -u)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; nproc; free -g | head -2
export PATH=/usr/local/cuda/bin:$PATH
cd /tmp/work
tar xzf $D/code/acebench.tar.gz   # -> /tmp/work/ACEBench
ROOT=/tmp/work/ACEBench
if [ -f $D/cache/llama_build_b12907_cu124_sm86.tar.gz ]; then
  echo "== using cached build"; tar xzf $D/cache/llama_build_b12907_cu124_sm86.tar.gz -C /tmp/work
else
  command -v cmake >/dev/null || pip install -q cmake || exit 11
  tar xzf $D/code/src.tar.gz
  cd llama.cpp-b12907
  echo "== cmake $(date -u)"
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_NATIVE=OFF > /tmp/work/cmake.log 2>&1 || { tail -40 /tmp/work/cmake.log; exit 12; }
  echo "== build $(date -u)"
  cmake --build build -j"$(nproc)" --target llama-server > /tmp/work/build.log 2>&1 || { tail -60 /tmp/work/build.log; exit 13; }
  echo "== built $(date -u)"
  cd /tmp/work
  # save the binaries (+ libs) as a reusable cache; copied to S3 by the driver from the job output
  tar czf $OUT/llama_build_b12907_cu124_sm86.tar.gz llama.cpp-b12907/build/bin
fi
LIB=/tmp/work/llama.cpp-b12907/build/bin
export LD_LIBRARY_PATH=$LIB:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
ls $LIB | head -40
for spec in "sft-v3 qwen35-4b-v3" "base-4b qwen35-4b-base" "sft-v2 qwen35-4b-v2"; do
  set -- $spec; tag=$1; g=$2
  echo "== MODEL $tag $(date -u)"
  $LIB/llama-server -m $D/gguf/$g-Q4_K_M.gguf --jinja -ngl 99 -c 49152 -np 4 -cram 0 --host 127.0.0.1 --port 8080 \
    --chat-template-kwargs '{"enable_thinking":false}' -t 4 > $OUT/logs/server_$tag.log 2>&1 &
  SPID=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 2; done
  curl -sf http://127.0.0.1:8080/health || { echo "SERVER FAILED $tag"; tail -30 $OUT/logs/server_$tag.log; kill $SPID; continue; }
  run_dir="$OUT/raw/$tag"
  resume=()
  for attempt in 1 2 3; do
    timeout 2h python3 $D/code/ace_gen.py --root $ROOT --url http://127.0.0.1:8080 --model $tag --out "$run_dir" "${resume[@]}" \
      --threads 4 --max-tokens 1024 --allow-python-other 2>&1 | tee -a $OUT/logs/gen_$tag.log
    rc=${PIPESTATUS[0]}
    [ -f "$run_dir/ace_gen_manifest.json" ] && resume=(--resume)
    echo "rc=$rc attempt=$attempt"; [ $rc -eq 0 ] && break
  done
  kill $SPID; wait $SPID 2>/dev/null
  [ "$rc" -eq 0 ] || exit "$rc"
  for lang in zh en; do
    mkdir -p "$OUT/raw/result_$lang"
    mv "$run_dir/result_$lang/$tag" "$OUT/raw/result_$lang/" || exit 23
  done
  echo "== MODEL_DONE $tag $(date -u)"
done
echo "== ALL_DONE $(date -u)"
