# Embedding work area: the qwen3-vl-embedding runner and provider.
#
# Host library: the runner (front ends to engine sequence, status mapping,
# options, L2 normalisation), which the CPU test drives with a stub encoder.
# HIP library: src/embedding/provider.cpp, named in extension.cmake (it opens
# the engine and registers the provider).

if(TARGET gufo_qwen3_vl_retrieval)
  target_sources(gufo_qwen3_vl_retrieval PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/embedding/runner.cpp")
endif()

# CPU: part handling, limits, status mapping, instruction and image-budget
# rules with a stub encoder. The parts that need the checkpoint's tokenizer
# run when QWEN3_VL_EMBEDDING_MODEL names a directory holding its tokenizer
# files and are reported as skipped otherwise.
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_embedding_runner_test
  tests/embedding_runner_test.cpp embedding_runner TAG embedding)

# GPU gate G-emb (labels hip;gpu;gfx1151;golden; not run in the CPU round):
# every case of tests/fixtures/cases/embedding_cases.json through the runner
# on the device against the FP32 reference.
_qwen3_vl_retrieval_gpu_test(qwen3_vl_retrieval_embedding_golden_hip_test
  tests/embedding_golden_hip_test.cpp embedding_golden)
if(TEST qwen3_vl_retrieval.embedding_golden)
  set_tests_properties(qwen3_vl_retrieval.embedding_golden PROPERTIES
    LABELS "qwen3_vl_retrieval;hip;gpu;gfx1151;golden"
    TIMEOUT 3600)
endif()
