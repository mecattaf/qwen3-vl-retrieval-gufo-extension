# Engine work area: the Qwen3-VL-8B forward on HIP (src/engine), ported from
# Gufo v0.41.0's qwen_image_21 text encoder (see docs/ENGINE.md, UPSTREAM.md).
#
# Host library: the tables, tensor map and Sequence checks (no HIP), which
# the CPU test also covers. HIP library: the runtime, kernels, GEMM, weight
# upload and the forward. Compile options follow the donor's extension.cmake:
# -O3 and -ffp-contract=off for HIP code (no fused multiply-add the PyTorch
# reference does not do), and the iterative-ILP scheduler for attention.hip.

if(TARGET gufo_qwen3_vl_retrieval)
  target_sources(gufo_qwen3_vl_retrieval PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/engine/tables.cpp")
endif()

if(TARGET gufo_qwen3_vl_retrieval_hip)
  target_sources(gufo_qwen3_vl_retrieval_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/engine/weights.cpp")
  gufo_extension_hip_sources(gufo_qwen3_vl_retrieval_hip
    SOURCES
      src/engine/kernels.hip
      src/engine/attention.hip
      src/engine/dense.hip
      src/engine/blas.cpp
      src/engine/memory.cpp
      src/engine/forward.cpp
      src/engine/engine.cpp
      src/q8/ops.hip
  )
  target_compile_options(gufo_qwen3_vl_retrieval_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>
  )
  set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/src/engine/attention.hip"
    APPEND PROPERTY COMPILE_OPTIONS
    "-gline-tables-only;-Xarch_device;-mllvm=-amdgpu-sched-strategy=iterative-ilp")
endif()

# CPU test: rotary tables, patch order, tensor map against both checkpoints'
# staged index files, Sequence checks. Labels qwen3_vl_retrieval;cpu;engine.
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_engine_tables_test
  tests/engine_tables_test.cpp engine_tables TAG engine)

# GPU smoke (labels hip;gpu;gfx1151;engine_smoke; not run in the CPU round):
# opens the engine on QWEN3_VL_EMBEDDING_MODEL, runs a text and an image
# sequence, cancellation and invalid input, and dumps taps with --taps DIR.
# It also proves that the HIP library links into an executable.
_qwen3_vl_retrieval_gpu_test(qwen3_vl_retrieval_engine_smoke_hip_test
  tests/engine_smoke_hip_test.cpp engine_smoke)

# Q8_0 text linears (src/q8, see src/q8/README.md). The quantizer test runs on
# the CPU against a fixture in the ggml layout; the device test of the shared
# kernels (labels hip;gpu;gfx1151;q8_ops) is not run in the CPU round.
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_q8_quantize_test
  tests/q8_quantize_test.cpp q8_quantize)
if(TARGET qwen3_vl_retrieval_q8_quantize_test)
  target_compile_definitions(qwen3_vl_retrieval_q8_quantize_test PRIVATE
    "GUFOEXT_Q8_FIXTURE_DIR=\"${_qwen3_vl_retrieval_fixture_dir}\"")
endif()
_qwen3_vl_retrieval_gpu_test(qwen3_vl_retrieval_q8_ops_hip_test
  tests/q8_ops_hip_test.cpp q8_ops)
