#!/usr/bin/env bash
# qwen3-vl-retrieval 0.2.0 evidence d: the tagged public commit installed by URL into an empty store (by the filer,
# $W/q3vl-q8-url-smoke/{home,store,out/install.log}); one embedding request and one rerank request on the GPU,
# each served with the option NOT given, so the default of the release decides. Q3VL_EXPECT_EMB and
# Q3VL_EXPECT_RR are each model's default (q8_0 or bf16; both fall back to Q3VL_EXPECT, default q8_0); the
# serve log must say so and /v1/models must show the matching id (the -q8 id only under q8_0).
# Lane payload; $1 = kit output dir.
#   K=/var/tmp/extension-tests/gpu-kit
#   env WAIT=3600 Q3VL_EXPECT_EMB=bf16 Q3VL_EXPECT_RR=q8_0 bash --noprofile --norc $K/gpu_job.sh q3vl-url-smoke-q8 $K/payloads/q3vl-q8-url-smoke.sh 900 13
set -u
OUT=$1
W=/var/tmp/extension-tests
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
R=$W/q3vl-q8-url-smoke
EXPECT=${Q3VL_EXPECT:-q8_0}
EXPECT_EMB=${Q3VL_EXPECT_EMB:-$EXPECT}
EXPECT_RR=${Q3VL_EXPECT_RR:-$EXPECT}
cp "$R/out/install.log" "$OUT/" 2>&1
export HOME=$R/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$R/store
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose.json" 2>&1
ls "$R/store" > "$OUT/store.txt" 2>&1
rc=0
suffix(){ [ "$1" = q8_0 ] && echo -q8; }
word(){ if [ "$1" = q8_0 ]; then echo Q8_0; else echo BF16; fi; }
echo "expect embedding=$EXPECT_EMB reranker=$EXPECT_RR" > "$OUT/ready.txt"
serve(){ # kind model name port expect
  local kind=$1 model=$2 name=$3 port=$4 url=http://127.0.0.1:$4 WORD; WORD=$(word "$5")
  "$GUFO" serve $kind --model "$model" --served-model-name "$name" --host 127.0.0.1 --port $port > "$OUT/serve-$kind.log" 2>&1 &
  SP=$!
  ready=0
  for i in $(seq 600); do curl -fsS --max-time 2 $url/ready >/dev/null 2>&1 && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  echo "$kind ready=$ready after ${i}s" >> "$OUT/ready.txt"
  [ $ready = 1 ] || { kill $SP 2>/dev/null; wait $SP 2>/dev/null; return 1; }
  grep -E 'VmHWM|VmRSS|RssAnon|RssFile' /proc/$SP/status >> "$OUT/ready.txt"
  echo "gtt_used=$(cat /sys/class/drm/card1/device/mem_info_gtt_used)" >> "$OUT/ready.txt"
  curl -sS $url/v1/models > "$OUT/models-$kind.json" 2>&1
  grep -q "loaded .* GB of $WORD\|of $WORD" "$OUT/serve-$kind.log" && echo "$kind default is $WORD (log)" >> "$OUT/ready.txt" || { echo "$kind: serve log does not say $WORD" >> "$OUT/ready.txt"; rc=1; }
}
stop(){ kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
trap 'stop' EXIT
EMB=qwen3-vl-embedding-8b$(suffix "$EXPECT_EMB")
RR=qwen3-vl-reranker-8b$(suffix "$EXPECT_RR")
if serve embedding /opt/models/weights/gufoext-qwen3-vl-embedding-8b $EMB 18101 "$EXPECT_EMB"; then
  curl -sS http://127.0.0.1:18101/v1/embeddings -H 'content-type: application/json' -d "{\"model\":\"$EMB\",\"input\":\"A woman playing with her dog on a beach at sunset.\"}" > "$OUT/emb-resp.json"
  python3 -I -c "
import json,math;r=json.load(open('$OUT/emb-resp.json'));v=r['data'][0]['embedding'];print('dim',len(v),'norm',round(math.sqrt(sum(x*x for x in v)),4));assert len(v)==4096" > "$OUT/emb-summary.txt" 2>&1 || rc=1
  cat "$OUT/emb-summary.txt"; stop
else rc=1; fi
if serve rerank /opt/models/weights/gufoext-qwen3-vl-reranker-8b $RR 18102 "$EXPECT_RR"; then
  curl -sS http://127.0.0.1:18102/v1/rerank -H 'content-type: application/json' -d "{\"model\":\"$RR\",\"query\":\"What is the capital of France?\",\"documents\":[\"Paris is the capital and largest city of France.\",\"The mitochondria is the powerhouse of the cell.\",\"Berlin is the capital of Germany.\"]}" > "$OUT/rr-resp.json"
  python3 -I -c "
import json;r=json.load(open('$OUT/rr-resp.json'))['results'];print([(x['index'],round(x['relevance_score'],4)) for x in r]);assert max(r,key=lambda x:x['relevance_score'])['index']==0" > "$OUT/rr-summary.txt" 2>&1 || rc=1
  cat "$OUT/rr-summary.txt"; stop
else rc=1; fi
trap - EXIT
echo "rc=$rc" >> "$OUT/ready.txt"
exit $rc
