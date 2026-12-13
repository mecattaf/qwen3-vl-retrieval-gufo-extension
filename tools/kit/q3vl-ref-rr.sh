#!/usr/bin/env bash
# qwen3-vl-retrieval: FP32 CPU reference capture (rerank), tools/reference/capture.py on the
# original checkpoint (Qwen/Qwen3-VL-Reranker-8B @ b212dc8c, BF16 files) in float32 on the CPU, over the
# fixed cases. A heavy-memory CPU job (about 35 GB of FP32 weights), so it runs through the kit;
# the GPU is hidden. $1 = kit output dir. Staged repo: $W/qwen3-vl-retrieval.ref/repo
# (rsync of the ref branch). Results: $1/ref-rerank/, copied to $W/qwen3-vl-retrieval.ref/result-rerank/.
#   W=/var/tmp/extension-tests; KIT=$W/gpu-kit
#   remote-exec compute-host --cwd $W -- runtime-test --allow-gpu /dev/dri/renderD128 -- \
#     env WAIT=3600 bash --noprofile --norc $KIT/gpu_job.sh q3vl-ref-rr $KIT/payloads/q3vl-ref-rr.sh 3000 44
set -u
OUT=$1
W=/var/tmp/extension-tests
R=$W/qwen3-vl-retrieval.ref
REPO=$R/repo
PY=$W/venv/python-tf4/bin/python3
MODEL=/opt/models/weights/gufoext-qwen3-vl-reranker-8b
[ -f "$MODEL/config.json" ] || { echo "weights missing: $MODEL"; exit 3; }
mkdir -p "$OUT/ref-rerank" "$R/taps/rerank" "$R/hf-home" "$R/result-rerank"
cp "$REPO/.staged-head.txt" "$OUT/" 2>/dev/null
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$R/hf-home \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=24 \
  nice -n 10 "$PY" -I -c '
import resource, runpy, sys, time
script, rest = sys.argv[1], sys.argv[2:]
sys.argv = [script] + rest
start = time.time()
rc = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exit_:
    rc = exit_.code or 0
finally:
    print(f"wall {time.time() - start:.1f} s, max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GiB", flush=True)
sys.exit(rc)
' "$REPO/tools/reference/capture.py" rerank --model "$MODEL" --revision b212dc8c91a8164aef1ea2de9c1a867611e75c04 \
  --cases "$REPO/tests/fixtures/cases" --threads 24 \
  --out "$OUT/ref-rerank" --taps-dir "$R/taps/rerank" > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
# rc 2 = captured but an acceptance check failed: keep the files for inspection either way
cp -r "$OUT/ref-rerank/." "$R/result-rerank/" 2>/dev/null
exit $rc
