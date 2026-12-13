# Image frontend: decode, composite over white, smart resize, Pillow-compatible
# bicubic resize and patchify into the engine's VisionInput. The sources join
# the host library (no device code); the tests are CPU tests.

if(TARGET gufo_qwen3_vl_retrieval)
  target_sources(gufo_qwen3_vl_retrieval PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/image/preprocess.cpp")
  # The resize must follow Pillow's C arithmetic operation by operation: no
  # fused multiply-add in the coefficient computation.
  set_source_files_properties("${GUFO_EXTENSION_BUILD_ROOT}/src/image/preprocess.cpp"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_image_resize_test
  tests/image_resize_test.cpp resize)
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_image_patch_test
  tests/image_patch_test.cpp patch)
