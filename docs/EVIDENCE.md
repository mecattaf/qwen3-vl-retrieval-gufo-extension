# Device evidence (gfx1151, 2026-12-13)

Every claim below names the output directory of the device job it comes from (`out/<step>-<UTC start>/` of the build host's job
kit; the copies under `docs/evidence/<that directory>/` have the host's directories replaced by `<kit>`, `<work>` and
`<weights>`). The host: Radeon 8060S (gfx1151, 128 GB unified memory), Linux 7.4-rc6, Gufo v0.41.0 (API 0.3.76),
weights read from a network mount backed by one hard drive. Every device run below shared the machine with CPU-only
jobs of other work (`overlap` marker present), so the milliseconds are under CPU load: parity is unaffected, speed is
indicative only.

Heads are commits of the development history, which is not published (the release is a single commit): `ad1f5e3` is
the first integrated build (BF16 vision residual stream, as PyTorch); `0d142c5` adds the FP32 vision residual stream
(`docs/ENGINE.md`), embedding provider only; `d5a1d10` is `0d142c5` plus the reranker provider. The released source
tree equals `d5a1d10` outside `docs/`, `tools/` and `README.md`; later commits changed documentation and the reference
tools only.

## Runs

| Kit output directory | Head | What | Result |
|---|---|---|---|
| `q3vl-gpu-emb-golden-20261213T014938Z` | `ad1f5e3` | embedding golden, smoke (t01_cat, i02_shapes_448x320), engine taps | passed the two-case gate: 0.999873 text, 0.999444 image; load 352.8 s, resident 16289587680 bytes, peak GTT 15.61 GiB, peak RSS 0.81 GB; taps: text path >= 0.99989 at every tap, vision drifts to 0.998083 at block 26 (`taps-compare.txt`) |
| `q3vl-gpu-emb-full-serve-20261213T022213Z` (`golden/`) | `ad1f5e3` | embedding golden, 24 cases | **failed G-emb**: min 0.997589 (i01_grad_224x224), mean 0.999425; text 12 min 0.999786 mean 0.999864; image 8 min 0.997589 mean 0.998962; mixed 4 min 0.998711 mean 0.999031; 0 errors, 0 id/grid differences |
| `q3vl-gpu-emb-full-serve-20261213T022213Z` (`serve/`) | `ad1f5e3` | SDK-route store, `gufo serve embedding`, `POST /v1/embeddings` | ready after 519.8 s; text 0.999873 (pass), image 0.997589 and image+text 0.998711 (below 0.999: identical to the golden test, so serving adds no error); `prompt_name` gives the plain vector (cosine 1.0), `dimensions` 256 renormalised (0.999894 against the reference prefix), batch of two 0.999873 / 0.99986; server VmHWM 560780 kB, peak GTT 15.73 GiB |
| `q3vl-ref-emb-bf16-20261213T023124Z` | `3498f0f` tools | the official model code in BF16 (the model scripts' default dtype) on the CPU, 24 cases, against the FP32 reference | min 0.996975 (i01), mean 0.999398; text min 0.999786 mean 0.999859; image min 0.996975 mean 0.998862; mixed min 0.998553 mean 0.999090 (`compare.txt`) |
| `cpu-vision-precision` (not a kit job: CPU, 16 GiB cgroup) | tools | vision tower only, official code, BF16 variants against FP32 | BF16 vision output 0.9909 to 0.9998; with an FP32 residual stream 0.9960 to 0.9999 (`results.txt`) |
| `q3vl-gpu-emb-golden-20261213T033712Z` | `0d142c5` | embedding golden, 24 cases, FP32 vision residual stream | min 0.998624 (i07_stripes_1000x667), mean 0.999560; text 12 min 0.999786 mean 0.999864; image 8 min 0.998624 mean 0.999206; mixed 4 min 0.999103 mean 0.999355; tier A 20 min 0.998836 mean 0.999634; tier B 4 min 0.998624 mean 0.999187; 0 errors, 0 id/grid differences; load 275.0 s, 205.5 ms per case, 950.1 tokens/s over 4686 tokens, resident 16289587680 bytes, peak GTT 15.50 GiB, peak RSS 0.81 GB. Under the planned G-emb (min 0.999) this fails on 3 of 24 cases; under the gate used for filing (below) it passes |
| `q3vl-gpu-all-20261213T044746Z` (`emb-serve/`) | `0d142c5` | SDK-route store of `main`, `gufo serve embedding`, `POST /v1/embeddings` | ready after 4.1 s (weights in the page cache); text 0.999873 and image+text 0.999103 pass the 0.999 gate; image (i01_grad_224x224) 0.998836: passes the filed image gate (0.998), not the planned 0.999, and equals the golden value; `prompt_name` cosine 1.0 to the plain vector, `dimensions` 256 (0.999894), batch of two 0.999873 / 0.99986; server VmHWM 564300 kB, peak GTT 15.60 GiB |
| `q3vl-gpu-all-20261213T044746Z` (`rr-golden/`) | `d5a1d10` | reranker golden, 16 pairs (gate G-rr) | **passed**: max score difference 0.011601 (q4_mixed/d1), mean 0.002409, 0 over 0.02; 18 document pairs with a reference gap >= 0.05, 0 in the wrong order; tier A max 0.011601, tier B max 0.001021; 0 errors, 0 id/grid differences; load 4.0 s (page cache), 232.6 ms per pair, 971.4 tokens/s over 3615 tokens, resident 16289587680 bytes (`lm_head` stays on the host), peak GTT 15.65 GiB, peak RSS 0.81 GB |
| `q3vl-gpu-all-20261213T044746Z` (`rr-serve/`) | `d5a1d10` | SDK-route store of `rerank`, `gufo serve rerank`, `POST /v1/rerank` | **passed** (`rerank_check: passed`): text query with four text documents, max score difference 0.007258, the reference order; text query with an image document (data URL) 0.442867 against 0.442026; the four-image-document request (reported only) max difference 0.001021, the full reference order; ready after 4.1 s, server VmHWM 558904 kB, peak GTT 15.60 GiB |
| `q3vl-gpu-all-20261213T044746Z` (`emb-golden-rr/`) | `d5a1d10` | embedding golden, 24 cases, on the `rerank` build | identical to `0d142c5`: min 0.998624, mean 0.999560, text min 0.999786 (the branch adds the reranker only); 201.6 ms per case |

The golden test binaries print their built-in gate, which is the planned one (minimum 0.999 for every case); for the
embedding they therefore print `embedding_golden: FAILED`. The rule used for filing is applied to the numbers they print
(`docs/QUALITY.md`, "Why the image minimum is relaxed to 0.998"). Device lane time used by this unit: about 27 minutes.

## Q8_0 runs (0.2.0): skeleton, every row `not run`

Filled by the hardware unit after each job (kit output directory, head, result). Gates and the default rule:
`docs/QUALITY.md`.

| Kit output directory | Head | What | Result |
|---|---|---|---|
| `q3vl-q8-gpu-emb-<UTC>` (`ops/`) | | `q8_ops_hip_test` on the device | not run |
| `q3vl-q8-gpu-emb-<UTC>` (`emb-golden-q8/`) | | embedding golden, 24 cases, `--weights q8_0` | not run |
| `q3vl-q8-gpu-emb-<UTC>` (`emb-serve-q8/`) | | `gufo serve embedding --qwen3-vl-weights q8_0`, `/v1/models` shows `qwen3-vl-embedding-8b-q8`, text, image, image+text | not run |
| `q3vl-q8-gpu-emb-<UTC>` (`emb-golden-bf16/`) | | embedding golden, `--weights bf16`, same job (resident bytes, peak GTT, load, tokens/s beside Q8_0) | not run |
| `q3vl-q8-gpu-rr-<UTC>` (`rr-golden-q8/`) | | reranker golden, 16 pairs, `--weights q8_0` | not run |
| `q3vl-q8-gpu-rr-<UTC>` (`rr-serve-q8/`) | | `gufo serve rerank --qwen3-vl-weights q8_0`, `/v1/models` shows `qwen3-vl-reranker-8b-q8`, `q3vl_rerank_check.py` | not run |
| `q3vl-q8-gpu-rr-<UTC>` (`rr-golden-bf16/`) | | reranker golden, `--weights bf16`, same job | not run |
| `q3vl-q8-ref-emb-20261213T075735Z` (cpu lane) | tools | official code in FP32 with Q8_0-rounded text linears, 24 cases (diagnostic) | cpu lane, 2026-12-13, 574 s: min 0.999005, mean 0.999505 against the FP32 reference (text min 0.999542, images min 0.999220, mixed min 0.999005); results in `tests/fixtures/reference/embedding-q8round/` |
| `q3vl-q8-ref-rr-20261213T080011Z` (cpu lane) | tools | the same, 16 pairs (diagnostic) | cpu lane, 2026-12-13, 166 s: max score difference 0.011729, mean 0.002820 against the FP32 reference, 0 of 18 ordered pairs wrong; results in `tests/fixtures/reference/rerank-q8round/` |
| `q3vl-url-smoke-q8-<UTC>` | tag | by-URL install of the 0.2.0 tag into an empty store; default weights; one request each | not run |

## Not run on the device

- `qwen3_vl_retrieval.engine_smoke` (determinism, cancellation and invalid-input checks on the device): the golden
  smoke and the full golden runs cover loading, text, image and taps; the rest is cpu-tested with a stub engine.
- Reranker tap comparison (`--smoke --taps`): not needed, G-rr passed on the first run.
- Inputs longer than 1905 tokens, more than one image per input, images larger than 1000x667 on the device.
- A clean (no concurrent CPU load) speed measurement: every run had the `overlap` marker.
- Install by URL from the tagged public commit into an empty store: done by the filer at release.
