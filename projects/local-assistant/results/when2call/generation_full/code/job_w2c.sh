#!/usr/bin/env bash
# When2Call generation mode (FULL 3,652-item set) for the 3 Q4_K_M GGUFs.
# Seeds the 600-sample responses already produced, then generates the rest.
set -uo pipefail
D=/opt/ml/input/data; OUT=/opt/ml/model
mkdir -p $OUT/raw $OUT/logs /tmp/work
exec > >(tee -a $OUT/logs/job.log) 2>&1
echo "== start $(date -u)"; nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=/usr/local/cuda/bin:$PATH
cd /tmp/work
tar xzf $D/cache/llama_build_b12907_cu124_sm86.tar.gz -C /tmp/work || { echo NO_CACHE; exit 20; }
LIB=/tmp/work/llama.cpp-b12907/build/bin
export LD_LIBRARY_PATH=$LIB:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
for spec in "sft-v3 qwen35-4b-v3" "base-4b qwen35-4b-base" "sft-v2 qwen35-4b-v2"; do
  set -- $spec; tag=$1; g=$2
  echo "== MODEL $tag $(date -u)"
  if [ -f $D/code/seed/${tag}.jsonl ]; then
    cp $D/code/seed/${tag}.jsonl $OUT/raw/${tag}.jsonl
    echo "seeded $(wc -l < $OUT/raw/${tag}.jsonl) rows for $tag"
  fi
  $LIB/llama-server -m $D/gguf/$g-Q4_K_M.gguf --jinja -ngl 99 -c 49152 -np 4 -cram 0 --host 127.0.0.1 --port 8080 \
    --chat-template-kwargs '{"enable_thinking":false}' -t 4 > $OUT/logs/server_$tag.log 2>&1 &
  SPID=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; sleep 2; done
  curl -sf http://127.0.0.1:8080/health || { echo "SERVER FAILED $tag"; tail -30 $OUT/logs/server_$tag.log; kill $SPID; continue; }
  for attempt in 1 2 3; do
    timeout 2h python3 $D/code/w2c_gen.py --items $D/code/w2c_items.jsonl --out $OUT/raw/$tag.jsonl --threads 4 --max-tokens 512 2>&1 | tee -a $OUT/logs/gen_$tag.log
    rc=${PIPESTATUS[0]}; echo "rc=$rc attempt=$attempt"
    n=$(grep -c '"uuid"' $OUT/raw/$tag.jsonl 2>/dev/null || echo 0)
    echo "rows=$n"
    [ $rc -eq 0 ] && [ "$n" -ge 3652 ] && break
  done
  kill $SPID; wait $SPID 2>/dev/null
  echo "== MODEL_DONE $tag $(date -u) rows=$(grep -c '"uuid"' $OUT/raw/$tag.jsonl 2>/dev/null || echo 0)"
done
echo "== ALL_DONE $(date -u)"
