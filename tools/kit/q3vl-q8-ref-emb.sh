#!/usr/bin/env bash
# qwen3-vl-retrieval 0.2.0 diagnostic (not a gate): the official model code in float32 on the CPU with the
# seven linears of the 36 text layers rounded through Q8_0 (tools/reference/q8_round.py, capture.py
# --q8-text-linears), over the 24 embedding cases. It separates the cost of the Q8_0 rounding from any
# engine error. CPU only, GPU hidden. Needs the staged q8 branch ($W/q3vl-q8) and the BF16 checkpoint.
# lane: cpu
#   K=/var/tmp/extension-tests/gpu-kit
#   runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc $K/gpu_job.sh q3vl-q8-ref-emb $K/payloads/q3vl-q8-ref-emb.sh 3000 40
# need_GiB 40: the float32 capture of the same model measured 39.1 GiB (MemAvailable drop, kit run
# q3vl-ref-emb-20261212T235034Z, max RSS 34.95 GiB); the bf16 run's 14.75 GiB does not apply because the
# rounded linears live in float32.
set -u
OUT=$1
W=/var/tmp/extension-tests
E=$W/q3vl-q8
PY=$W/venv/python-tf4/bin/python3
MODEL=/opt/models/weights/gufoext-qwen3-vl-embedding-8b
[ -f "$MODEL/config.json" ] || { echo "weights missing: $MODEL"; exit 3; }
[ -f "$E/tools/reference/capture.py" ] || { echo "stage missing: $E"; exit 3; }
mkdir -p "$OUT/q8round-embedding" "$E.refhome"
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
' "$E/tools/reference/capture.py" embedding --model "$MODEL" --revision 2c4565515e0f265c6511776e7193b22c0968ddc7 \
  --cases "$E/tests/fixtures/cases" --threads 16 --dtype float32 --q8-text-linears \
  --out "$OUT/q8round-embedding" > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
"$PY" -I "$E/tools/reference/compare_embeddings.py" --a "$E/tests/fixtures/reference/embedding" --b "$OUT/q8round-embedding" > "$OUT/compare.txt" 2>&1
cat "$OUT/compare.txt"
tail -3 "$OUT/capture.log"
exit 0
