# qwen3-vl-retrieval-gufo-extension

A [Gufo](https://github.com/gufo-org/gufo) extension (`qwen3_vl_retrieval`)
that serves Qwen3-VL-Embedding-8B, and in a later release
Qwen3-VL-Reranker-8B, from the official BF16 safetensors on the GPU (HIP,
gfx1151). Text and image inputs; the embedding is the last-token hidden state
after the final norm, L2-normalised, 4096 wide.

Status: work in progress. Written and CPU-tested: configuration check, probes,
weight index. Everything else is in progress; see `docs/` for what has been
measured. There is no CPU provider: the engine is HIP only.

```
gufo extension install <url>
gufo serve embedding --model <Qwen3-VL-Embedding-8B directory>
```

Licence: MIT for this code, Apache-2.0 for the model files. See `LICENSE`,
`THIRD_PARTY_NOTICES.md` and `UPSTREAM.md`.
