#!/usr/bin/env bash
# qwen3-vl-retrieval 0.2.0 diagnostic (not a gate): the official model code in float32 on the CPU with the
# seven linears of the 36 text layers rounded through Q8_0 (capture.py --q8-text-linears), over the 16
# reranker pairs. CPU only, GPU hidden. Needs the staged q8 branch ($W/q3vl-q8) and the BF16 checkpoint.
# lane: cpu
#   K=/var/tmp/extension-tests/gpu-kit
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc $K/gpu_job.sh q3vl-q8-ref-rr $K/payloads/q3vl-q8-ref-rr.sh 3000 44
# need_GiB 44: the float32 capture of the same model measured 43.4 GiB (MemAvailable drop, kit run
# q3vl-ref-rr-20261213T001629Z, max RSS 35.67 GiB).
set -u
OUT=$1
W=/var/tmp/extension-tests
E=$W/q3vl-q8
PY=$W/venv/python-tf4/bin/python3
MODEL=/opt/models/weights/gufoext-qwen3-vl-reranker-8b
[ -f "$MODEL/config.json" ] || { echo "weights missing: $MODEL"; exit 3; }
[ -f "$E/tools/reference/capture.py" ] || { echo "stage missing: $E"; exit 3; }
mkdir -p "$OUT/q8round-rerank" "$E.refhome"
cp "$E/staged-head.txt" "$OUT/" 2>/dev/null
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$E.refhome \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 \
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
' "$E/tools/reference/capture.py" rerank --model "$MODEL" --revision b212dc8c91a8164aef1ea2de9c1a867611e75c04 \
  --cases "$E/tests/fixtures/cases" --threads 16 --dtype float32 --q8-text-linears \
  --out "$OUT/q8round-rerank" > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
"$PY" -I "$E/tools/kit/q3vl_q8_report.py" rerank-diag --ref "$E/tests/fixtures/reference/rerank" --q8round "$OUT/q8round-rerank" > "$OUT/compare.txt" 2>&1
cat "$OUT/compare.txt"
tail -3 "$OUT/capture.log"
exit 0
