#!/usr/bin/env bash
# qwen3-vl-retrieval 0.2.0 (Q8_0 text-trunk linears), the device steps of one model or both, in one lane hold.
# Device work only: reports are made afterwards, off the lane, with tools/kit/q3vl_q8_report.py.
#
# Which model: the first argument after $1 or the environment variable Q3VL_WHICH: emb, rr or all (default all).
#   $1/ops              q8_ops_hip_test (once: with emb or all; with rr only if Q3VL_OPS=1)
#   $1/emb-golden-q8    embedding golden, 24 cases, --weights q8_0 (per-case cosines are in golden.log)
#   $1/emb-serve-q8     gufo serve embedding --qwen3-vl-weights q8_0, /v1/models shows the -q8 id, serve check
#   $1/emb-golden-bf16  the same golden with --weights bf16 (side-by-side resident bytes, GTT, load, tokens/s)
#   $1/rr-golden-q8     reranker golden, 16 pairs, --weights q8_0
#   $1/rr-serve-q8      gufo serve rerank --qwen3-vl-weights q8_0, /v1/models shows the -q8 id, rerank check
#   $1/rr-golden-bf16   the same golden with --weights bf16
# The option is passed explicitly in every step, so the compiled default never decides a measurement.
# Skip a step with Q3VL_SKIP="emb-golden-bf16 rr-golden-bf16" (names as above). The serve steps need the
# module installed by the SDK route (compile only) in Q3VL_STORE (embedding) / Q3VL_STORE_RR (reranker); both
# may name the same store, installed from the staged q8 branch (RECIPES: sdk install). Without a store the
# step installs one inside the job (slow, holds the lane). Exit 0 only if every step that ran passed its own
# exit; the verdict against the gates of docs/QUALITY.md comes from q3vl_q8_report.py.
#
#   K=/var/tmp/extension-tests/gpu-kit
#   env WAIT=3600 Q3VL_WHICH=emb Q3VL_STORE=<store> bash --noprofile --norc $K/gpu_job.sh q3vl-q8-gpu-emb \
#       $K/payloads/q3vl-q8-gpu-all.sh 1500 18
#   env WAIT=3600 Q3VL_WHICH=rr  Q3VL_STORE_RR=<store> bash --noprofile --norc $K/gpu_job.sh q3vl-q8-gpu-rr \
#       $K/payloads/q3vl-q8-gpu-all.sh 1200 18
# $1 = kit output dir.
set -u
OUT=$1
WHICH=${2:-${Q3VL_WHICH:-all}}
case "$WHICH" in emb|rr|all) ;; *) echo "which must be emb, rr or all, not $WHICH"; exit 2;; esac
W=/var/tmp/extension-tests
E=$W/q3vl-q8
B=$E.build
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
SDK=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk
CARD=/sys/class/drm/card1/device
PY=${PYTHON3:-python3}
CURL=${CURL:-curl}
EMB_MODEL=/opt/models/weights/gufoext-qwen3-vl-embedding-8b
RR_MODEL=/opt/models/weights/gufoext-qwen3-vl-reranker-8b
rc=0
cp "$E/staged-head.txt" "$OUT/staged-head.txt" 2>/dev/null

gpu(){ echo "$(date -u +%FT%T.%3NZ) $1 gtt_used=$(cat $CARD/mem_info_gtt_used 2>/dev/null) vram_used=$(cat $CARD/mem_info_vram_used 2>/dev/null) busy_pct=$(cat $CARD/gpu_busy_percent 2>/dev/null) memavail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)"; }
peak(){ awk '{for(i=1;i<=NF;i++) if($i ~ /^gtt_used=/){split($i,a,"="); if(a[2]>m) m=a[2]}} END{printf "peak gtt_used=%d bytes (%.2f GiB)\n", m, m/1073741824}' "$1"; }
skipped(){ case " ${Q3VL_SKIP:-} " in *" $1 "*) echo "== $1 skipped (Q3VL_SKIP)"; return 0;; esac; return 1; }
finish(){ local name=$1 r=$2; echo "$name exit=$r $(date -u +%T)"; [ "$r" = 0 ] || rc=1; }
findbin(){ local t=$B/extensions/build/qwen3_vl_retrieval/build/$1
  [ -x "$t" ] || t=$(find "$B/extensions" -type f -name "$1" 2>/dev/null | head -n 1)
  [ -n "$t" ] && [ -x "$t" ] && echo "$t"; }

# golden NAME KIND(emb|rr) WEIGHTS(q8_0|bf16)
golden(){
  local name=$1 kind=$2 weights=$3 dir=$OUT/$1 model envname bin
  skipped "$name" && return
  mkdir -p "$dir"; echo "== $name $(date -u +%T)"
  if [ "$kind" = emb ]; then model=$EMB_MODEL; envname=QWEN3_VL_EMBEDDING_MODEL; bin=qwen3_vl_retrieval_embedding_golden_hip_test
  else model=$RR_MODEL; envname=QWEN3_VL_RERANKER_MODEL; bin=qwen3_vl_retrieval_rerank_golden_hip_test; fi
  [ -f "$model/config.json" ] || { echo "weights missing: $model"; finish "$name" 3; return; }
  local test; test=$(findbin "$bin") || { echo "binary $bin not built under $B"; finish "$name" 3; return; }
  gpu before > "$dir/gpu.txt"
  echo "test=$test args=--weights $weights" > "$dir/golden.log"
  nix develop "$W/sdk/checked-profile" --command \
    env "$envname=$model" "$test" --weights "$weights" >> "$dir/golden.log" 2>&1 &
  local tp=$!
  while kill -0 $tp 2>/dev/null; do gpu running >> "$dir/gpu.txt"; sleep 2; done
  wait $tp; local r=$?
  gpu after >> "$dir/gpu.txt"
  echo "golden rc=$r" >> "$dir/golden.log"
  peak "$dir/gpu.txt" | tee -a "$dir/golden.log"
  grep -E '^weights:|^RESULT|_golden:|^load|^cases|^cosine|^score difference|^order' "$dir/golden.log"
  finish "$name" "$r"
}

# serve NAME KIND(emb|rr) STOREVAR PORT
serve(){
  local name=$1 kind=$2 store=$3 port=$4 dir=$OUT/$1 model served cmd check fixtures_arg
  skipped "$name" && return
  mkdir -p "$dir"; echo "== $name $(date -u +%T)"
  if [ "$kind" = emb ]; then model=$EMB_MODEL; served=qwen3-vl-embedding-8b-q8; cmd=embedding
  else model=$RR_MODEL; served=qwen3-vl-reranker-8b-q8; cmd=rerank; fi
  [ -f "$model/config.json" ] || { echo "weights missing: $model"; finish "$name" 3; return; }
  local url=http://127.0.0.1:$port M
  for i in 1 2 3 4 5; do gpu idle >> "$dir/gpu.txt"; sleep 1; done
  if [ -n "$store" ]; then
    M=$store; echo "reusing store $M" > "$dir/install.log"
  else
    M=$E.modules-$name; rm -rf -- "$M"; mkdir -p "$M/home" "$M/store"
    local t0; t0=$(date +%s)
    env HOME="$M/home" GUFO_SDK_DIR="$SDK" GUFO_EXTENSIONS_DIR="$M/store" CMAKE_BUILD_PARALLEL_LEVEL=16 \
      HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= "$GUFO" extension install "$E" --yes > "$dir/install.log" 2>&1
    local irc=$?
    echo "install rc=$irc in $(( $(date +%s) - t0 )) s" >> "$dir/install.log"
    [ "$irc" = 0 ] || { tail -n 30 "$dir/install.log"; finish "$name" 1; return; }
  fi
  export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
  "$GUFO" --version > "$dir/gufo-version.txt" 2>&1
  "$GUFO" diagnose --section extensions --json > "$dir/diagnose-extensions.json" 2> "$dir/diagnose-extensions.err"
  local t1; t1=$(date +%s.%N)
  "$GUFO" serve $cmd --model "$model" --served-model-name "$served" --qwen3-vl-weights q8_0 \
    --host 127.0.0.1 --port $port > "$dir/serve.log" 2>&1 &
  local sp=$!
  local ready=0
  for i in $(seq 1500); do
    if "$CURL" -fsS --max-time 2 "$url/ready" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 $sp 2>/dev/null || break
    [ $((i % 10)) = 0 ] && gpu loading >> "$dir/gpu.txt"
    sleep 1
  done
  echo "ready=$ready after $(awk -v a="$t1" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s" > "$dir/ready.txt"
  gpu after-load >> "$dir/gpu.txt"
  grep -E 'VmRSS|VmHWM|RssAnon|RssFile' /proc/$sp/status >> "$dir/ready.txt" 2>&1
  if [ "$ready" != 1 ]; then echo "server not ready"; tail -n 30 "$dir/serve.log"; kill $sp 2>/dev/null; wait $sp 2>/dev/null; finish "$name" 1; return; fi
  "$CURL" -sS "$url/v1/models" > "$dir/models.json" 2>&1
  local idok=0; grep -q "\"$served\"" "$dir/models.json" && idok=1
  echo "models lists $served: $idok" >> "$dir/ready.txt"
  ( while kill -0 $sp 2>/dev/null; do gpu serving >> "$dir/gpu.txt"; sleep 2; done ) &
  local gp=$!
  local r
  if [ "$kind" = emb ]; then
    # --min 0.997 is the floor of the relaxed gate G-emb-q8r; the verdict is the report's, not this exit code
    "$PY" -I "$E/tools/kit/q3vl_serve_check.py" --url "$url" --model "$served" --min 0.997 \
      --fixtures "$E/tests/fixtures" --out "$dir/serve-check.json" > "$dir/serve-check.log" 2>&1
    r=$?; echo "serve_check rc=$r" >> "$dir/serve-check.log"
  else
    # --tolerance 0.04 is the tolerance of the relaxed gate G-rr-q8r; the verdict is the report's
    "$PY" -I "$E/tools/kit/q3vl_rerank_check.py" --url "$url" --model "$served" --tolerance 0.04 \
      --fixtures "$E/tests/fixtures" --out "$dir/rerank-check.json" > "$dir/rerank-check.log" 2>&1
    r=$?; echo "rerank_check rc=$r" >> "$dir/rerank-check.log"
  fi
  grep -E 'VmRSS|VmHWM|RssAnon|RssFile' /proc/$sp/status > "$dir/server-rss-end.txt" 2>&1
  grep -E 'weights=q8_0|Q8_0' "$dir/serve.log" | head -3 > "$dir/q8-log-lines.txt"
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  kill $gp 2>/dev/null; wait $gp 2>/dev/null
  sleep 3; gpu after-exit >> "$dir/gpu.txt"
  peak "$dir/gpu.txt" | tee "$dir/peak.txt"
  cat "$dir/ready.txt" "$dir/server-rss-end.txt"
  tail -n 40 "$dir"/*-check.log
  [ "$idok" = 1 ] || { echo "/v1/models does not list $served"; r=1; }
  finish "$name" "$r"
}

if [ "$WHICH" = emb ] || [ "$WHICH" = all ] || [ "${Q3VL_OPS:-0}" = 1 ]; then
  if ! skipped ops; then
    mkdir -p "$OUT/ops"; echo "== ops $(date -u +%T)"
    t=$(findbin qwen3_vl_retrieval_q8_ops_hip_test) || { echo "q8_ops_hip_test not built under $B"; t=; }
    if [ -n "$t" ]; then
      gpu before > "$OUT/ops/gpu.txt"
      nix develop "$W/sdk/checked-profile" --command "$t" > "$OUT/ops/ops.log" 2>&1
      r=$?
      echo "ops rc=$r" >> "$OUT/ops/ops.log"; gpu after >> "$OUT/ops/gpu.txt"
      tail -n 15 "$OUT/ops/ops.log"
      finish ops "$r"
      # Without a passing ops test the golden steps would only burn lane time.
      if [ "$r" != 0 ]; then echo "ops failed: stopping (the golden steps are not run)"; exit 1; fi
    else finish ops 3; exit 1; fi
  fi
fi
if [ "$WHICH" = emb ] || [ "$WHICH" = all ]; then
  golden emb-golden-q8 emb q8_0
  serve emb-serve-q8 emb "${Q3VL_STORE:-}" 18111
  golden emb-golden-bf16 emb bf16
fi
if [ "$WHICH" = rr ] || [ "$WHICH" = all ]; then
  golden rr-golden-q8 rr q8_0
  serve rr-serve-q8 rr "${Q3VL_STORE_RR:-${Q3VL_STORE:-}}" 18112
  golden rr-golden-bf16 rr bf16
fi
exit $rc
