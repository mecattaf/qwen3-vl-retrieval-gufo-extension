# Qwen3-VL-Embedding-8B benchmarks

Extension `qwen3_vl_retrieval` 0.2.4, measured on Gufo v0.46.0 (`bfb658d4`) built with the extension as a module
(Nix `withExtensionModules`). Host: AMD Strix Halo (`gfx1151`, 125 GiB unified memory, 32 threads), Linux 7.4.0, power profile `balanced`. Date: 2026-12-31.
Model: `Qwen/Qwen3-VL-Embedding-8B`, official BF16 safetensors (`--qwen3-vl-weights bf16`, the embedding's default; served as `qwen3-vl-embedding-8b`), 4096-wide embeddings, text inputs.

All numbers are Gufo only, over HTTP, from gufo's `tools/bench/model-bench.py`. One model server ran at a time
on an otherwise idle GPU, and no model download was running. The numbers in this file come from
`benchmarks.json` beside it.

## Served request

`gufo serve embedding`, `POST /v1/embeddings`. Each input is a run of distinct `word<N>` words (the inputs of gufo's embedding cards); the token count is the server's `usage.prompt_tokens`. One warm-up round, then 20 timed rounds of C simultaneous requests per row.

<!-- bench:requests -->
| Concurrent requests | Inputs per request | Words per input | Tokens per request | Median request (ms) | p95 request (ms) | Input throughput (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 16 | 58 | 84.67 | 85.53 | 681 |
| 1 | 1 | 128 | 422 | 253.03 | 257.30 | 1,664 |
| 1 | 1 | 512 | 1,958 | 981.12 | 983.55 | 1,993 |
| 1 | 8 | 128 | 3,639 | 2,105.07 | 2,106.26 | 1,728 |
| 1 | 32 | 128 | 16,246 | 8,451.33 | 8,460.07 | 1,922 |
| 4 | 1 | 128 | 422 | 655.06 | 1,048.37 | 1,608 |
| 4 | 8 | 128 | 3,639 | 6,048.52 | 8,421.16 | 1,729 |
| 16 | 1 | 128 | 422 | 2,223.46 | 4,177.84 | 1,612 |
| 16 | 8 | 128 | 3,639 | 18,794.83 | 33,649.11 | 1,730 |
<!-- /bench -->

Input throughput is C times the tokens of one request over the round wall time, median over rounds; request times are per request.

## Loading and memory

Loading is the time from process start to the first HTTP 200 on `/ready`, with the model files dropped from the page cache before each launch (`echo 3 > /proc/sys/vm/drop_caches`). Runtime libraries are not dropped; the figure is one launch.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| BF16 | 3.53 |
<!-- /bench -->

Memory is the peak device-global HIP memory in use (`hipMemGetInfo` total minus free, sampled every 100 ms) over three requests of 32 inputs of 128 words, minus what was in use before the server started.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| text | 17.15 |
<!-- /bench -->

## Not measured

- Image inputs were not measured; the rows are text inputs.
- The Q8_0 form (`--qwen3-vl-weights q8_0`, served as `qwen3-vl-embedding-8b-q8`) was not measured.
- No reference (llama.cpp) was run.
- Each row is one warm-up round and 20 timed rounds, not repeated sweeps.
