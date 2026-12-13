# Operator recipes for 0.2.0 (Q8_0): staging, build, kit command lines

Operator material: development repository only, never in the published tree (it names the build host and its paths).
Branch `q8` of the development repository. Gates, default rule and result tables are in `docs/QUALITY.md`; the
hardware unit fills `docs/EVIDENCE.md`.

```sh
WT=/tmp/extension-work/wt/q3vl-q8                # worktree (any checkout of branch q8)
W=/var/tmp/extension-tests
K=$W/gpu-kit
E=$W/q3vl-q8                                    # staged checkout on the build host
B=$E.build                                      # build tree
EMB=/opt/models/weights/gufoext-qwen3-vl-embedding-8b
RR=/opt/models/weights/gufoext-qwen3-vl-reranker-8b
```

Never use the build host's `/tmp` (it is emptied at boot). One writer per branch.

## 1. Stage and build (check STOP and disk first)

```sh
ssh compute-host "ls $K/STOP; df -h /nix | tail -1"          # STOP absent, /nix >= 40 GB free
git -C $WT rev-parse HEAD > /tmp/q3vl-q8-head.txt
rsync -a --delete --exclude .git/ $WT/ compute-host:$E/
scp /tmp/q3vl-q8-head.txt compute-host:$E/staged-head.txt     # after the rsync: --delete removes it
remote-exec compute-host --cwd $W -- sh $W/rr8b-p4-build.sh $E $B
```

`rr8b-p4-build.sh EXT B [targets]` takes `locks/build.lock`, runs configure and build with `-j24` under
`MemoryMax=32G` inside the checked SDK profile (about 1 to 6 minutes incremental, longer when the Gufo tree itself has
to rebuild). It stops with 3 when STOP exists.

## 2. CPU tests (`locks/ref.lock`, 16 GiB, GPU hidden)

```sh
remote-exec compute-host --cwd $W -- sh $W/rr8b-p4-ctest.sh $B '^qwen3_vl_retrieval\.'
# with the checkpoints, so the two text tests and the runner tests run in full:
remote-exec compute-host --cwd $W -- sh $W/rr8b-p4-ctest.sh $B '^qwen3_vl_retrieval\.' \
  QWEN3_VL_EMBEDDING_MODEL=$EMB QWEN3_VL_RERANKER_MODEL=$RR
```

Expected: 13 of 13.

## 3. Install the module by the SDK route (compile only, off the lane)

The serve steps need a store installed from the staged tree. Do it before the device job so the lane does not wait
for a compile:

```sh
rsync -a $WT/tools/kit/q3vl-q8-*.sh compute-host:$K/payloads/
remote-exec compute-host --cwd $W -- bash $K/payloads/q3vl-q8-sdk-install.sh
```

M = the printed store path (it holds `home/` and `store/`). Pass it to the device jobs as `Q3VL_STORE=$M`.

## 4. Warm the weights (outside the lane)

```sh
remote-exec compute-host --cwd $W -- sh -c "cat $EMB/*.safetensors > /dev/null"     # about 16.3 GB
remote-exec compute-host --cwd $W -- sh -c "cat $RR/*.safetensors > /dev/null"
```

Run them in the background; the net mount is one hard drive (about 50 MB/s cold). The device loader of the engine
uses a mapping, so the page cache helps, and the Q8_0 staging reads each linear once, serially, from that mapping.

## 5. Diagnostic references (cpu lane; the first thing to drop when short of time)

Install the payloads (also for section 6) and launch each once:

```sh
rsync -a $WT/tools/kit/q3vl-q8-*.sh compute-host:$K/payloads/
L="remote-exec compute-host --cwd $W -- runtime-test -- env LANE=cpu WAIT=3600"
CP="bash --noprofile --norc $K/gpu_job.sh"
$L $CP q3vl-q8-ref-emb $K/payloads/q3vl-q8-ref-emb.sh 3000 40     # FP32 + Q8_0 rounding, 24 cases, about 27 minutes
$L $CP q3vl-q8-ref-rr  $K/payloads/q3vl-q8-ref-rr.sh  3000 44     # 16 pairs
```

need_GiB: the FP32 captures of the same models measured 39.1 GiB (embedding) and 43.4 GiB (reranker) of MemAvailable
drop (max RSS 34.95 and 35.67 GiB); the BF16 reference's 14.75 GiB does not apply, because the rounded linears live in
FP32. Launch in the background (a foreground call is cut at 10 minutes); exit 75 means wait and relaunch. Results:
`$K/out/q3vl-q8-ref-*/q8round-embedding/` and `q8round-rerank/` (`reference.json`, `embeddings.f32`,
`capture.log`); copy them into `tests/fixtures/reference/embedding-q8round/` and `rerank-q8round/` (the README there
says they are diagnostics, not gates). The embedding payload prints the per-case cosine against the FP32 reference;
the reranker payload prints the per-pair score differences.

## 6. Device jobs (GPU lane; one device job at a time, never with the NPU)

```sh
L="remote-exec compute-host --cwd $W -- runtime-test --allow-gpu /dev/dri/renderD128 -- env WAIT=3600"
CP="bash --noprofile --norc $K/gpu_job.sh"
M=<store printed in section 3>
# embedding: ops, golden-q8 (24 cases), serve-q8, golden-bf16.  max_s 1500, need_GiB 18 (the last step loads BF16; 13 without it)
$L Q3VL_WHICH=emb Q3VL_STORE=$M $CP q3vl-q8-gpu-emb $K/payloads/q3vl-q8-gpu-all.sh 1500 18
# reranker: golden-q8 (16 pairs), serve-q8, golden-bf16.  max_s 1200, need_GiB 18 (13 for Q8 only: Q3VL_SKIP=rr-golden-bf16)
$L Q3VL_WHICH=rr Q3VL_STORE_RR=$M $CP q3vl-q8-gpu-rr $K/payloads/q3vl-q8-gpu-all.sh 1200 18
```

Run `ops` first (the payload does, with `emb` or `all`, and stops when it fails; set `Q3VL_OPS=1` to run it with
`rr`). The step names keep one prefix (`q3vl`). Decide the embedding before queueing the reranker, so that a late night
still files 0.2.0 with the embedding alone (`kEmbeddingQ8Offered` stays, `kRerankerQ8Offered=false`).

Every step passes the option explicitly (`--weights q8_0|bf16` on the golden tests, `--qwen3-vl-weights q8_0` on
`gufo serve`), so the compiled default never decides a measurement. A model's golden test prints the planned gate of
0.1.0; read the verdict from the report tool, off the lane:

```sh
O=$K/out/q3vl-q8-gpu-emb-<UTC>
python3 -I $WT/tools/kit/q3vl_q8_report.py emb-golden --log $O/emb-golden-q8/golden.log \
  --ref $WT/tests/fixtures/reference/embedding [--q8round $WT/tests/fixtures/reference/embedding-q8round] --out $O/report.json
python3 -I $WT/tools/kit/q3vl_q8_report.py memory --q8 $O/emb-golden-q8/golden.log --bf16 $O/emb-golden-bf16/golden.log
O=$K/out/q3vl-q8-gpu-rr-<UTC>
python3 -I $WT/tools/kit/q3vl_q8_report.py rr-golden --log $O/rr-golden-q8/golden.log \
  [--q8round $WT/tests/fixtures/reference/rerank-q8round] --out $O/report.json
python3 -I $WT/tools/kit/q3vl_q8_report.py memory --q8 $O/rr-golden-q8/golden.log --bf16 $O/rr-golden-bf16/golden.log
```

The serve steps use `--min 0.997` (embedding check) and `--tolerance 0.04` (rerank check), the loosest gate floors,
so that the exit code never hides a number; the verdict is the one the golden step's gate gives (`docs/QUALITY.md`).
`peak.txt` and `ready.txt` of each serve step give the peak GTT and the server's VmHWM; the load log line carries
`weights=q8_0 quantize_s=...`.

Where to look first if a Q8_0 result is poor: `q8_ops_hip_test` (n < 32 rows use the vector kernels, n >= 32 the
split-FP16 matrix kernels), then the Q8-rounded diagnostic of section 5: if the diagnostic itself is as far from the
FP32 reference as the device, the cost is the rounding, not the engine.

## 7. After the numbers: the default rule

Write the figures into `docs/QUALITY.md` ("Q8_0 results") and `docs/EVIDENCE.md` (scrubbed copies of the kit output
under `docs/evidence/`: host directories replaced by `<kit>`, `<work>`, `<weights>`). Then, per model:

- passes the filed gate: leave `kQ8Offered=true`, `kQ8Default=true`;
- passes only the relaxation: `kQ8Default=false` (opt-in), say so in the README and the PR;
- fails the relaxation, or was not run: `kQ8Offered=false`, `kQ8Default=false`; remove its `-q8` id from `model_ids`
  and its `-q8` entry from `models[]` and `models.lock.json`.

These are the constants in `src/config.hpp`; flipping them needs a CPU rebuild and the CPU tests (section 1 and 2),
then the by-URL smoke. Never edit a gate after a result.

## 8. By-URL smoke of the tag (the filer's last step before filing)

The filer installs the tagged public commit into an empty store:

```sh
remote-exec compute-host --cwd $W -- bash $K/payloads/q3vl-q8-url-install.sh <tag commit>
$L Q3VL_EXPECT=q8_0 $CP q3vl-url-smoke-q8 $K/payloads/q3vl-q8-url-smoke.sh 900 13
```

`Q3VL_EXPECT` is the default the release ended with (`q8_0`, or `bf16` when the default rule turned it off; then
need_GiB 18 is safer). The smoke serves each model without the option and checks the load log and `/v1/models`.
It is its own job (the name contains `url-smoke`, max_s <= 900, so the queue serves it first).

## 9. Payload map

| Payload (`tools/kit/`) | Lane | max_s | need_GiB | What |
|---|---|---|---|---|
| `q3vl-q8-ref-emb.sh` | cpu | 3000 | 40 | FP32 official code with Q8_0-rounded text linears, 24 cases (diagnostic) |
| `q3vl-q8-ref-rr.sh` | cpu | 3000 | 44 | the same, 16 pairs (diagnostic) |
| `q3vl-q8-gpu-all.sh` with `Q3VL_WHICH=emb` | gpu | 1500 | 18 (13 Q8-only) | ops, emb-golden-q8, emb-serve-q8, emb-golden-bf16 |
| `q3vl-q8-gpu-all.sh` with `Q3VL_WHICH=rr` | gpu | 1200 | 18 (13 Q8-only) | rr-golden-q8, rr-serve-q8, rr-golden-bf16 |
| `q3vl-q8-url-smoke.sh` | gpu | 900 | 13 | by-URL install smoke of the tag |
| `q3vl-q8-sdk-install.sh`, `q3vl-q8-url-install.sh` | none (operator scripts, build lock) | | | SDK-route store of the staged tree; install by URL of the tag |
| `q3vl_q8_report.py` | none (run off the lane) | | | gates, per-case table, diagnostic comparison, Q8_0 beside BF16 |
