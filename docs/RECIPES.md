# Recipes for the hardware run (operator document)

This file is for the person or agent who runs the device steps on the build host. It names the host's directories
and tools, so it is **not part of the published tree**: the publish commit leaves out `docs/RECIPES.md` and
`tools/kit/` (they are operational material for one machine). Nothing here has been
run on a GPU. Everything below that builds or tests on the CPU was run as written.

## 0. Variables

```sh
H=<build-host>                                   # the machine with the GPU; see the run's notes
W=/var/tmp/extension-tests                        # shared work area on it (never /tmp: emptied at boot)
K=$W/gpu-kit                                     # the GPU job kit
WT=<path of the integrated checkout>             # on the machine you edit on; branch main
WTR=<path of the checkout of branch rerank>
EMB=/opt/models/weights/gufoext-qwen3-vl-embedding-8b      # read-only network mount; do not copy
RR=/opt/models/weights/gufoext-qwen3-vl-reranker-8b
```

Stages and build trees (the payloads hard-code these names):

| Branch | Stage (`E`) | Build tree | Head file read by the payloads |
|---|---|---|---|
| `main` | `$W/qwen3-vl-retrieval-gufo-extension` | `$E.build` | `$E.staged-head.txt` |
| `rerank` | `$W/qwen3-vl-retrieval-rerank` | `$E.build` | `$E.staged-head.txt` |

Rules that apply to every command: stop if `$K/STOP` exists or `ssh $H` fails (wait for the lane, then rebuild what
was interrupted); never use `/tmp` on the host; builds one at a time under `$W/locks/build.lock`, `-j24`,
`MemoryMax=32G`; CPU tests under `$W/locks/ref.lock`, `MemoryMax=16G`; every GPU job, and every CPU job over 16 GiB,
through `$K/gpu_job.sh`; run long jobs in the background and wait for the completion notice (a foreground call is
cut after ten minutes and takes the job with it).

## 1. Preflight

```sh
ssh $H 'a=$(df --output=avail -BG /nix | tail -1 | tr -dc 0-9); m=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); echo "nix_free=${a}G mem_avail=${m}G"; [ "$a" -ge 40 ] && [ "$m" -ge 30 ] && echo PREFLIGHT-OK || echo PREFLIGHT-STOP'
```

## 2. Stage (clean) and build

Stage a branch from a clean checkout of it, so what is built is what is pushed (`E` and `WT` as above; for `rerank`
use `WTR` and its stage):

```sh
git -C $WT status --porcelain          # must print nothing
rsync -a --delete --exclude .git/ $WT/ $H:$E/
git -C $WT rev-parse HEAD | ssh $H "cat > $E.staged-head.txt"
```

Configure (once per build tree, and after any change to `extension.json`, `extension.cmake` or `cmake/*.cmake`),
then build every target. About 90 s cold, 5 to 7 s incremental, 6.5 GB peak:

```sh
for MODE in configure build; do
  remote-exec $H --cwd $W -- flock -w 3600 $W/locks/build.lock \
    systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
    nix develop $W/sdk/checked-profile --command env JOBS=24 bash $W/sdk/bin/intree.sh $MODE $E $E.build
done
```

Expect `intree.sh: build status=0` and every HIP target linked, including `qwen3_vl_retrieval_engine_smoke_hip_test`,
`..._embedding_golden_hip_test` and, on `rerank`, `..._rerank_golden_hip_test`. The test binaries are under
`$E.build/extensions/build/qwen3_vl_retrieval/build/`.

## 3. CPU tests (GPU hidden)

```sh
remote-exec $H --cwd $W -- flock -w 3600 $W/locks/ref.lock \
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command <runtime-test> -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  QWEN3_VL_EMBEDDING_MODEL=$EMB QWEN3_VL_RERANKER_MODEL=$RR \
  ctest --test-dir $E.build -L cpu -LE 'gpu|hip|npu' -R '^qwen3_vl_retrieval\.' --output-on-failure
```

(`<runtime-test>` is the isolated-runtime wrapper; no GPU option, so no `/dev/dri` or `/dev/kfd` is visible.)
Expected: `100% tests passed, 0 tests failed out of 10` on `main` (12 on `rerank`). Without the two model
variables the two text tests skip. The `reference` test prints `reference_test: passed (64 case checks)`.

## 4. SDK install route (compile check of the module)

```sh
M=$W/qwen3-vl-modules-$(date +%s); ssh $H "mkdir -p $M/home $M/store"
remote-exec $H --cwd $W -- flock -w 3600 $W/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  <runtime-test> -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=16 HOME=$M/home \
  GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$M/store \
  $W/sdk/gufo-0.41.0/bin/gufo extension install $E --yes
```

Expected: `Installed qwen3_vl_retrieval 0.1.0 (... sha256 <12 hex>)`.

## 5. Kit steps (GPU lane)

Launch each step, in the background, from the editing machine as:

```sh
remote-exec $H --cwd $W -- <runtime-test> --allow-gpu /dev/dri/renderD128 -- \
  env WAIT=3600 [VAR=...] bash --noprofile --norc $K/gpu_job.sh <step-id> $K/payloads/<payload>.sh <max_s> <need_GiB>
```

Exit 75 or 76: the lane was busy or production loaded a model; wait a few minutes and retry. The job's output
directory is `$K/out/<step-id>-<utc>/` (`job.log`, `status.json`, `kernel.txt` and the payload's files). If
`kernel.txt` shows an amdgpu reset, ring timeout or page fault, do not create STOP: record it in the incident log,
wait 5 minutes, retry once.

| # | Branch | Step id = payload | Arguments (environment) | need_GiB | max s | Expected output lines | Pass rule |
|---|---|---|---|---|---|---|---|
| 1 | n/a | `q3vl-ref-emb`, `q3vl-ref-rr` | none; **already captured** (the committed reference files). Re-run only if the reference is lost: CPU lane (`LANE=cpu`), run from the `ref` branch stage `$W/qwen3-vl-retrieval.ref/repo` | 44 | 3300 (the network weight load alone took 11 to 24 min) | `wall ... s, max RSS ...`, `capture rc=0` | `capture rc=0`; the acceptance lines of `capture.py` |
| 2 | `main` | `q3vl-gpu-emb-golden` smoke | `GOLDEN_ARGS="--smoke --taps taps"` | 24 | 1800 | `load: <s> s (engine <s> s), resident 16289... bytes (15.17 GiB), ... upload=...`; two case lines (`t01_cat tier A text ... cosine 0.99xxxx ... ids=ref`, `i02_shapes_448x320 tier A image ...`); `cases 2 run, 0 errors, 0 id/grid differences`; `peak gtt_used=...`; `embedding_golden: passed` | exit 0 (both cosines >= 0.999). On a miss go to section 7 |
| 3 | `main` | `q3vl-gpu-emb-golden` full | none | 24 | 900 | 24 case lines; `cosine min X mean Y (gate min >= 0.9990, mean >= 0.9995)`; per tier and per kind lines; `load ...; ... ms per case; ... tokens/s`; `RESULT {... "pass": true}`; `embedding_golden: passed` | exit 0: min >= 0.999 and mean >= 0.9995, 0 errors, 0 id/grid differences |
| 4 | `main` | `q3vl-gpu-emb-serve` | optional `Q3VL_STORE=<dir>` to skip the module compile | 24 | 1500 | `install.log` ends `Installed qwen3_vl_retrieval 0.1.0`; `ready=1 after <s> s`; one JSON line per request (`text`, `image`, `image+text` gated; `prompt_name`, `dimensions`, `batch` reported) each with `"pass": true` for the gated ones; `peak gtt_used=...`; `VmHWM`; `serve_check: passed` | exit 0: three gated requests with cosine >= 0.999 against the reference. The embedding now meets evidence a, b and c: record it |
| 5 | `rerank` | none | stage and build `rerank` (sections 2 to 4) in its own stage and build tree, off the lane | 0 | n/a | build status 0; `ctest` 12 of 12 | |
| 6a | `rerank` | `q3vl-gpu-rr-golden` smoke | `GOLDEN_ARGS="--smoke --taps taps"` | 24 | 1800 | like step 2 for `q1_text_text/d1` and `q3_image_text/d1` with `device ... reference ...` scores; `rerank_golden: passed` | exit 0 |
| 6b | `rerank` | `q3vl-gpu-rr-golden` full | none | 24 | 900 | 16 pair lines; `score difference max X mean Y (gate every pair <= 0.02); 0 over the gate`; `order: N pairs ..., 0 in the wrong order`; `RESULT {... "pass": true}`; `rerank_golden: passed` | exit 0: every pair within 0.02 of the reference, reference order wherever its gap is >= 0.05 |
| 6c | `rerank` | `q3vl-gpu-rr-serve` | optional `Q3VL_STORE` | 24 | 1500 | `ready=1`; JSON lines for the text request (4 documents) and the image-document request, `"pass": true`; the all-image request is reported only; `rerank_check: passed` | exit 0 |
| 6d | `rerank` | `q3vl-gpu-emb-golden` on the `rerank` build | the payload reads the `main` stage, so make a copy that reads the `rerank` stage: `sed 's#^E=.*#E=$W/qwen3-vl-retrieval-rerank#' $K/payloads/q3vl-gpu-emb-golden.sh > $K/payloads/q3vl-gpu-emb-golden-rr.sh` and use step id `q3vl-gpu-emb-golden-rr` | 24 | 900 | as step 3 | same gate: the embedding is unchanged by the branch |
| 7 | both | none | main/rerank procedure below | | | | |

The golden payloads print only the lines matching `RESULT`, `embedding_golden:` / `rerank_golden:`, `load:` and
`cosine`; the full text is `$OUT/golden.log`. `gpu.txt` holds GTT samples every 5 s (the peak is printed). If
`<out>/overlap` exists, the other lane (CPU) was busy: parity is unaffected, speed numbers are not clean.

**Time budget.** The first load of a model reads 16.3 GB from a single hard drive over the network; `upload=` in
the memory report says whether the weights were streamed or loaded through the slower mapped fallback. Give the first
run the full 1800 s; later loads are cached by the page cache only if memory allows.

### Procedure for `main` and `rerank` (plan section 5, step 7)

1. Qualify the embedding on `main` first (steps 2 to 4). Its result is final: the embedding works from here on
   whatever follows, and `main` can be filed with the embedding provider alone.
2. Build and qualify `rerank` (steps 5 to 6d).
3. If every reranker step passes: `git -C $WT merge --ff-only rerank` (after `git fetch` in `$WT`), push `main`,
   and file `main` with both providers (the registry entry's release notes list both models).
4. If the reranker fails or the budget is spent: leave `rerank` pushed, file `main` with the embedding provider
   only, and list the reranker under "not run" or "failed" with its numbers (it ships later as 0.2.0).
5. Any engine fix made during the run goes to `main` first; then `git rebase main` on `rerank` and force-push
   `rerank` with `--force-with-lease` (the branch is the author's own).

## 6. Where things are

- Weights: `$EMB`, `$RR` (read-only network mount; do not copy them to the build host's disk).
- FP32 reference taps: `$W/qwen3-vl-retrieval.ref/taps/embedding/{t01_cat,i02_shapes_448x320}/` and
  `.../taps/rerank/{q1_text_text_d1,q3_image_text_d1}/` (float32 little-endian `<name>.f32`; names: `vision.embedding`,
  `vision.block.N` for N = 8, 16, 24, 26, `vision.output`, `vision.deep.0..2`, `text.embedding`, `text.block.N` for
  N = 0, 1, 2, 17, 35 (before the DeepStack add), `text.block.N.post_deepstack` for N = 0..2, `text.final`).
  Committed summary: `tests/fixtures/reference/{embedding,rerank}/taps_summary.json`.
- The reference run's logs: `tests/fixtures/reference/*/capture.log`.

## 7. A low cosine: compare the taps

Run the smoke step (2 or 6a) with `--taps taps`; the engine writes `<out>/taps/<case>/<name>.f32` plus `<name>.shape`
(a rerank pair id with its slash becomes two directory levels). Off the lane, with the reference environment (numpy):

```sh
$W/venv/python-tf4/bin/python3 -I tools/kit/q3vl_compare_taps.py \
  --engine $K/out/<step>-<utc>/taps --reference $W/qwen3-vl-retrieval.ref/taps/embedding \
  --summary tests/fixtures/reference/embedding/taps_summary.json
# reranker: --reference .../taps/rerank --summary tests/fixtures/reference/rerank/taps_summary.json
# one case only: --case t01_cat   (or --case q1_text_text/d1)
```

It prints each tap in forward order with its cosine, the worst row, the maximum absolute difference and the relative
error, and ends with `first tap below 0.999: <name>`. The engine's `text.final` holds only the last row; the tool
compares it with the reference's last row. Reading the first divergent tap (details in `ENGINE.md`):

| First divergent tap | Look at |
|---|---|
| `vision.embedding` | patch rows (G-pix says they match the processor), conv bias, position-embedding interpolation (a very small difference here is expected) |
| `vision.block.N` | vision rotary pairs, attention through BLAS (head dim 72), hipBLASLt algorithm choice (fallback `hipblasGemmEx`) |
| `vision.deep.K`, `vision.output` | the 2x2 merge shuffle and norm order, GELU variant |
| `text.embedding` | rows at the image positions must equal `vision.output` |
| `text.block.0.post_deepstack` | the DeepStack add in layers 0 to 2 |
| `text.block.N` jump | a kernel path switch (fused attention from 512 keys, packed projections); slow drift is BF16, not a bug |
| `text.final` | the final RMSNorm on the host (FP32) |

A golden line that says `ids DIFFER` or `grids DIFFER` points at the front ends, not the engine: the CPU `reference`
test says they match, so first check that the build is the one staged.

## 8. Failure modes

- Engine out of memory: HTTP 500 and the service stays up. A HIP failure marks the device lost; only a server
  restart recovers it.
- `serve` payload: compiles the module inside the job (about a minute) unless `Q3VL_STORE` names a store installed by
  the same route; its `prompt_name` check expects a cosine of about 1 against the plain request.
- A job killed by a lane stop or a reboot is not a failure of the code: wait for the lane, rebuild, rerun.
