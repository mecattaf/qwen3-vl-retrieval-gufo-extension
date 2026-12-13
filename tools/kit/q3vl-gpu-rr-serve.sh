#!/usr/bin/env bash
# qwen3-vl-retrieval, hardware step 6 (evidence b and c for the reranker): the module of the staged `rerank`
# branch installed by the SDK route (Gufo v0.41.0's own SDK, `gufo extension install` into a fresh store and an
# empty HOME), `gufo serve rerank` on the Library checkpoint, then tools/kit/q3vl_rerank_check.py:
# POST /v1/rerank once with a text query and four text documents and once with a text query and an image
# document as a data URL (both gated: every score within 0.02 of the FP32 reference, the reference order
# where its gap is >= 0.05), plus one reported request with four image documents. Scores and orders are
# printed against the reference. GPU memory is sampled before, during and after; the server's peak RSS is
# read from /proc. $1 = kit output dir.
#   env WAIT=3600 bash gpu_job.sh q3vl-gpu-rr-serve payloads/q3vl-gpu-rr-serve.sh 1500 24
# Optional environment: Q3VL_STORE=<dir> reuses a store already installed by the same route (skips the
# compile; the install log then says so). The compile needs no GPU but runs inside this job by default.
set -u
OUT=$1
W=/var/tmp/extension-tests
E=$W/qwen3-vl-retrieval-rerank
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
SDK=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk
MODEL=/opt/models/weights/gufoext-qwen3-vl-reranker-8b
NAME=qwen3-vl-reranker-8b
PORT=18098
URL=http://127.0.0.1:$PORT
CARD=/sys/class/drm/card1/device
PY=${PYTHON3:-python3}
CURL=${CURL:-curl}
[ -f "$MODEL/config.json" ] || { echo "weights missing: $MODEL"; exit 3; }
cp "$E.staged-head.txt" "$OUT/staged-head.txt" 2>/dev/null
gpu(){ echo "$(date -u +%FT%T.%3NZ) $1 gtt_used=$(cat $CARD/mem_info_gtt_used 2>/dev/null) vram_used=$(cat $CARD/mem_info_vram_used 2>/dev/null) busy_pct=$(cat $CARD/gpu_busy_percent 2>/dev/null) memavail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"; }
for i in 1 2 3 4 5; do gpu idle >> "$OUT/gpu.txt"; sleep 1; done

# 1. Install by the SDK route into a fresh store.
if [ -n "${Q3VL_STORE:-}" ]; then
  M=$Q3VL_STORE
  echo "reusing store $M" > "$OUT/install.log"
else
  M=$E.modules-serve
  rm -rf -- "$E.modules-serve"
  mkdir -p "$M/home" "$M/store"
  t0=$(date +%s)
  env HOME="$M/home" GUFO_SDK_DIR="$SDK" GUFO_EXTENSIONS_DIR="$M/store" CMAKE_BUILD_PARALLEL_LEVEL=16 \
    HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
    "$GUFO" extension install "$E" --yes > "$OUT/install.log" 2>&1
  irc=$?
  echo "install rc=$irc in $(( $(date +%s) - t0 )) s" >> "$OUT/install.log"
  [ "$irc" = 0 ] || { tail -n 30 "$OUT/install.log"; exit 1; }
fi
export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
"$GUFO" --version > "$OUT/gufo-version.txt" 2>&1
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose-extensions.json" 2> "$OUT/diagnose-extensions.err"
echo "diagnose rc=$?" >> "$OUT/diagnose-extensions.err"

# 2. Serve.
t0=$(date +%s.%N)
"$GUFO" serve rerank --model "$MODEL" --served-model-name "$NAME" \
  --host 127.0.0.1 --port $PORT > "$OUT/serve.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
ready=0
for i in $(seq 1200); do
  if "$CURL" -fsS --max-time 2 "$URL/ready" >/dev/null 2>&1; then ready=1; break; fi
  kill -0 $SP 2>/dev/null || break
  [ $((i % 10)) = 0 ] && gpu loading >> "$OUT/gpu.txt"
  sleep 1
done
echo "ready=$ready after $(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" > "$OUT/ready.txt"
gpu after-load >> "$OUT/gpu.txt"
grep -E 'VmRSS|VmHWM' /proc/$SP/status >> "$OUT/ready.txt" 2>&1
if [ "$ready" != 1 ]; then echo "server not ready"; tail -n 30 "$OUT/serve.log"; exit 1; fi
"$CURL" -sS "$URL/v1/models" > "$OUT/models.json" 2>&1

# 3. Requests, compared with the reference.
( while kill -0 $SP 2>/dev/null; do gpu serving >> "$OUT/gpu.txt"; sleep 2; done ) &
GP=$!
"$PY" -I "$E/tools/kit/q3vl_rerank_check.py" --url "$URL" --model "$NAME" \
  --fixtures "$E/tests/fixtures" --out "$OUT/rerank-check.json" > "$OUT/rerank-check.log" 2>&1
rc=$?
echo "rerank_check rc=$rc" >> "$OUT/rerank-check.log"
grep -E 'VmRSS|VmHWM' /proc/$SP/status > "$OUT/server-rss-end.txt" 2>&1
kill $SP 2>/dev/null; wait $SP 2>/dev/null
trap - EXIT
kill $GP 2>/dev/null; wait $GP 2>/dev/null
sleep 3; gpu after-exit >> "$OUT/gpu.txt"
awk '{for(i=1;i<=NF;i++) if($i ~ /^gtt_used=/){split($i,a,"="); if(a[2]>m) m=a[2]}} END{printf "peak gtt_used=%d bytes (%.2f GiB)\n", m, m/1073741824}' "$OUT/gpu.txt" | tee "$OUT/peak.txt"
cat "$OUT/ready.txt" "$OUT/server-rss-end.txt"
cat "$OUT/rerank-check.log"
exit $rc
