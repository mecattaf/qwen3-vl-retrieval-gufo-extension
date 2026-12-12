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
