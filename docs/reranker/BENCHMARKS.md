# Qwen3-VL-Reranker-8B benchmarks

Extension `qwen3_vl_retrieval` 0.2.4, measured on Gufo v0.46.0 (`bfb658d4`) built with the extension as a module
(Nix `withExtensionModules`). Host: AMD Strix Halo (`gfx1151`, 125 GiB unified memory, 32 threads), Linux 7.4.0, power profile `balanced`. Date: 2026-12-31.
Model: `Qwen/Qwen3-VL-Reranker-8B`, official safetensors with the text trunk quantized to Q8_0 at load (`--qwen3-vl-weights q8_0`, the reranker's default; served as `qwen3-vl-reranker-8b-q8`). The 40-document request is 42,543 prompt tokens, text only.

All numbers are Gufo only, over HTTP, from gufo's `tools/bench/model-bench.py`. One model server ran at a time
on an otherwise idle GPU, and no model download was running. The numbers in this file come from
`benchmarks.json` beside it.

## Served request

One query ("how do I enable prefix caching and what does it cost in memory") against N documents, each a
600-word section of Gufo's own `docs/*.md` at commit `194db882` (the corpus of gufo's reranker cards). `gufo serve rerank`,
one warm-up request, then three timed requests per row, median. Time is the HTTP round trip of the whole request; at
concurrency 4 four identical requests are sent at once and the median over every request is shown.

<!-- bench:requests -->
| Documents per request | Concurrent requests | Total (s) | Input throughput (tok/s) |
| ---: | ---: | ---: | ---: |
| 8 | 1 | 10.309 | 852 |
| 8 | 4 | 29.568 | 853 |
| 40 | 1 | 48.994 | 868 |
<!-- /bench -->

Input throughput is prompt tokens of one request times the concurrency over the round wall time.

## Loading and memory

Loading is the time from process start to the first HTTP 200 on `/ready`, with the model files dropped from the page cache before each launch (`echo 3 > /proc/sys/vm/drop_caches`). Runtime libraries are not dropped; the figure is one launch.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| Q8_0 text trunk | 6.21 |
<!-- /bench -->

Memory is the peak device-global HIP memory in use (`hipMemGetInfo` total minus free, sampled every 100 ms) during the 40-document workload, minus what was in use before the server started.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| 40 documents | 10.98 |
<!-- /bench -->

## Not measured

- Image documents and image queries were not measured; the rows are text pairs.
- The BF16 form (`--qwen3-vl-weights bf16`) was not measured.
- No reference (llama.cpp) was run.
- Documents per request above 40 and concurrency above 4 were not measured; each row is one warm-up and three timed requests, not repeated sweeps.
