# Rerank work area: the qwen3-vl-reranker head, runner and provider. This
# fragment exists only on the `rerank` branch; without it the extension is
# the embedding provider alone.
#
# Host library: the yes/no head (two lm_head rows read from the safetensors,
# the sigmoid score) and the runner (front ends to engine sequence, status
# mapping, scoring), which the CPU tests drive with a stub encoder. HIP
# library: src/rerank/provider.cpp (opens the engine and registers the
# provider), added here to the target extension.cmake declares.

if(TARGET gufo_qwen3_vl_retrieval)
  target_sources(gufo_qwen3_vl_retrieval PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/rerank/head.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/rerank/runner.cpp")
endif()
if(TARGET gufo_qwen3_vl_retrieval_hip)
  target_sources(gufo_qwen3_vl_retrieval_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/rerank/provider.cpp")
endif()

# CPU: the head on synthetic rows and the 1_LogitScore config rules.
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_rerank_head_test
  tests/rerank_head_test.cpp rerank_head TAG rerank)

# CPU: part handling, limits, instruction selection and status mapping with a
# stub encoder. The parts that need the checkpoint's tokenizer run when
# QWEN3_VL_RERANKER_MODEL names a directory holding its tokenizer files and
# are reported as skipped otherwise.
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_rerank_runner_test
  tests/rerank_runner_test.cpp rerank_runner TAG rerank)

# GPU gate G-rr (labels hip;gpu;gfx1151;rerank_golden; not run in the CPU
# round): every pair of tests/fixtures/cases/rerank_cases.json through the
# runner on the device against the FP32 reference.
_qwen3_vl_retrieval_gpu_test(qwen3_vl_retrieval_rerank_golden_hip_test
  tests/rerank_golden_hip_test.cpp rerank_golden)
if(TEST qwen3_vl_retrieval.rerank_golden)
  set_tests_properties(qwen3_vl_retrieval.rerank_golden PROPERTIES
    LABELS "qwen3_vl_retrieval;hip;gpu;gfx1151;rerank_golden"
    TIMEOUT 3600)
endif()
