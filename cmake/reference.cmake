# Reference gates G-tok and G-pix (docs/QUALITY.md) on the host: the front ends
# against the FP32 reference captured with the official model code. CPU only.
# The token checks read the tokenizer files named by QWEN3_VL_EMBEDDING_MODEL
# and QWEN3_VL_RERANKER_MODEL and are reported as skipped without them.
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_reference_test
  tests/reference_test.cpp reference TAG reference)
