#!/usr/bin/env bash
# qwen3-vl-retrieval, hardware steps 2 and 3 (gate G-emb): the embedding golden test on the GPU, from the
# in-tree build of the staged `main`. $1 = kit output dir. The test's arguments come from the arguments
# after $1 and, because the kit passes only $1, from GOLDEN_ARGS in the environment:
#   env WAIT=3600 bash gpu_job.sh q3vl-gpu-emb-golden payloads/q3vl-gpu-emb-golden.sh 900 24
#       all 24 cases (the gate)
#   env WAIT=3600 GOLDEN_ARGS="--smoke --taps taps" bash gpu_job.sh q3vl-gpu-emb-golden ... 900 24
#       t01_cat and i02_shapes_448x320 (the cases with reference taps), engine taps under $1/taps/<case>/;
#       compare off the lane with tools/kit/q3vl_compare_taps.py
#   env WAIT=3600 GOLDEN_ARGS="--case i06_scene_500x375" ...
# A relative --taps directory is placed under $1. Exit: the test's (0 pass, 1 gate failed or a case
# errored, 2 bad argument, 77 no model or no reference), 3 when the weights or the binary are missing.
set -u
OUT=$1
shift
W=/var/tmp/extension-tests
E=$W/qwen3-vl-retrieval-gufo-extension
B=$E.build
MODEL=/opt/models/weights/gufoext-qwen3-vl-embedding-8b
[ -f "$MODEL/config.json" ] || { echo "weights missing: $MODEL"; exit 3; }
TEST=$B/extensions/build/qwen3_vl_retrieval/build/qwen3_vl_retrieval_embedding_golden_hip_test
[ -x "$TEST" ] || TEST=$(find "$B/extensions" -type f -name qwen3_vl_retrieval_embedding_golden_hip_test 2>/dev/null | head -n 1)
[ -n "$TEST" ] && [ -x "$TEST" ] || { echo "golden test binary not built under $B"; exit 3; }
# shellcheck disable=SC2206
raw=("$@" ${GOLDEN_ARGS:-})
args=()
i=0
while [ $i -lt ${#raw[@]} ]; do
  a=${raw[$i]}
  if [ "$a" = --taps ]; then
    [ $((i + 1)) -lt ${#raw[@]} ] || { echo "--taps needs a directory"; exit 2; }
    d=${raw[$((i + 1))]}
    case "$d" in /*) ;; *) d=$OUT/$d;; esac
    args+=(--taps "$d")
    i=$((i + 2))
  else
    args+=("$a")
    i=$((i + 1))
  fi
done
cp "$E.staged-head.txt" "$OUT/staged-head.txt" 2>/dev/null
CARD=/sys/class/drm/card1/device
gpu(){ echo "$(date -u +%FT%T.%3NZ) $1 gtt_used=$(cat $CARD/mem_info_gtt_used 2>/dev/null) vram_used=$(cat $CARD/mem_info_vram_used 2>/dev/null) busy_pct=$(cat $CARD/gpu_busy_percent 2>/dev/null) memavail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"; }
gpu before > "$OUT/gpu.txt"
echo "test=$TEST args=${args[*]:-}" > "$OUT/golden.log"
nix develop "$W/sdk/checked-profile" --command \
  env QWEN3_VL_EMBEDDING_MODEL="$MODEL" "$TEST" "${args[@]}" >> "$OUT/golden.log" 2>&1 &
TP=$!
# GPU memory while the test runs (peak = largest gtt_used line).
while kill -0 $TP 2>/dev/null; do gpu running >> "$OUT/gpu.txt"; sleep 5; done
wait $TP
rc=$?
gpu after >> "$OUT/gpu.txt"
echo "golden rc=$rc" >> "$OUT/golden.log"
awk '{for(i=1;i<=NF;i++) if($i ~ /^gtt_used=/){split($i,a,"="); if(a[2]>m) m=a[2]}} END{printf "peak gtt_used=%d bytes (%.2f GiB)\n", m, m/1073741824}' "$OUT/gpu.txt" | tee -a "$OUT/golden.log"
grep -E '^RESULT|embedding_golden:|^load:|^cosine' "$OUT/golden.log"
exit $rc
