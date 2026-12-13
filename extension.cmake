# Qwen3-VL-Embedding-8B and Qwen3-VL-Reranker-8B (BF16 safetensors) retrieval
# extension for Gufo.
#
# Host library (gufo_qwen3_vl_retrieval): config, probe and weight index, the
# tokenizer and prompt builders, image preprocessing. It builds and probes
# without a GPU. HIP library (gufo_qwen3_vl_retrieval_hip): the Qwen3-VL
# forward and the providers. Each work area adds its sources and tests in
# cmake/<area>.cmake, included below when present.

gufo_extension_target(
  NAME gufo_qwen3_vl_retrieval
  SOURCES
    src/config.cpp
    src/probe.cpp
    src/weights.cpp
    src/extension.cpp
    src/q8/q8_quantize.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    Threads::Threads
)

if(TARGET gufo_qwen3_vl_retrieval)
  target_include_directories(gufo_qwen3_vl_retrieval PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  if(ENGINE_ENABLE_HIP)
    target_compile_definitions(gufo_qwen3_vl_retrieval PRIVATE ENGINE_ENABLE_HIP=1)
  endif()
endif()

gufo_extension_target(
  NAME gufo_qwen3_vl_retrieval_hip
  SOURCES
    src/embedding/provider.cpp
  LINK_LIBRARIES
    gufo_qwen3_vl_retrieval
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    hip::host
    roc::hipblas
    roc::hipblaslt
    Threads::Threads
)

# The Gufo SDK's HIP build finds these ROCm CMake packages (find_package
# hip/hipblas/hipblaslt); the manifest's packages field names only pkg-config
# modules, so the imported targets are checked here at configure. A missing
# one would otherwise fail only at generate time, with a generic CMake error.
if(TARGET gufo_qwen3_vl_retrieval_hip)
  foreach(_qwen3_vl_retrieval_rocm IN ITEMS hip::host roc::hipblas roc::hipblaslt)
    if(NOT TARGET ${_qwen3_vl_retrieval_rocm})
      message(FATAL_ERROR "qwen3_vl_retrieval: gufo_qwen3_vl_retrieval_hip links "
        "${_qwen3_vl_retrieval_rocm}, which this Gufo SDK did not provide. Install "
        "ROCm HIP, hipBLAS and hipBLASLt and use a Gufo SDK whose HIP build "
        "found them.")
    endif()
  endforeach()
  target_compile_definitions(gufo_qwen3_vl_retrieval_hip PRIVATE ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_qwen3_vl_retrieval_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>
  )
  target_include_directories(gufo_qwen3_vl_retrieval_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  set_target_properties(gufo_qwen3_vl_retrieval_hip PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
endif()

# gufo_ext_runtime only declares the public services; tests are executables
# that stand apart from `gufo`, so they link the implementations too. Host
# tests need only the core services; GPU tests add the HIP host.
set(_qwen3_vl_retrieval_test_libs gufo_ext_core)
set(_qwen3_vl_retrieval_gpu_test_libs gufo_ext_core)
if(ENGINE_ENABLE_HIP)
  list(APPEND _qwen3_vl_retrieval_gpu_test_libs gufo_ext_hip)
endif()

# Fixtures are compiled in; the directory is the build root's tests/fixtures.
# Tests that need weights read QWEN3_VL_EMBEDDING_MODEL or
# QWEN3_VL_RERANKER_MODEL and exit 77 (skipped) without them.
set(_qwen3_vl_retrieval_fixture_dir "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")

# Registers qwen3_vl_retrieval.<label>, labelled `cpu` and its TAG (default:
# <label>). Never put a word containing `npu` in a tag (`inputs` does): a
# filter such as -LE 'gpu|hip|npu' would drop the test. EXTRA_SOURCES and
# EXTRA_LIBS name what the test links besides the host library. WITHOUT_MODEL
# also registers qwen3_vl_retrieval.<label>_without_model, the same binary
# with --without-model.
function(_qwen3_vl_retrieval_cpu_test name source label)
  cmake_parse_arguments(PARSE_ARGV 3 _arg "WITHOUT_MODEL" "TAG" "EXTRA_SOURCES;EXTRA_LIBS")
  set(_tag "${label}")
  if(_arg_TAG)
    set(_tag "${_arg_TAG}")
  endif()
  gufo_extension_target(
    NAME ${name}
    SOURCES
      ${source}
      ${_arg_EXTRA_SOURCES}
    LINK_LIBRARIES
      gufo_qwen3_vl_retrieval
      gufo_ext_runtime
      ${_qwen3_vl_retrieval_test_libs}
      ${_arg_EXTRA_LIBS}
      Threads::Threads
  )
  if(TARGET ${name})
    target_compile_definitions(${name} PRIVATE
      "QWEN3_VL_RETRIEVAL_FIXTURE_DIR=\"${_qwen3_vl_retrieval_fixture_dir}\"")
    add_test(NAME qwen3_vl_retrieval.${label} COMMAND ${name})
    set_tests_properties(qwen3_vl_retrieval.${label} PROPERTIES
      LABELS "qwen3_vl_retrieval;cpu;${_tag}"
      SKIP_RETURN_CODE 77)
    if(_arg_WITHOUT_MODEL)
      add_test(NAME qwen3_vl_retrieval.${label}_without_model
               COMMAND ${name} --without-model)
      set_tests_properties(qwen3_vl_retrieval.${label}_without_model PROPERTIES
        LABELS "qwen3_vl_retrieval;cpu;${_tag};without_model")
    endif()
  endif()
endfunction()

# Registers qwen3_vl_retrieval.<label>, labelled hip;gpu;gfx1151 and <label>.
function(_qwen3_vl_retrieval_gpu_test name source label)
  cmake_parse_arguments(PARSE_ARGV 3 _arg "" "" "EXTRA_SOURCES;EXTRA_LIBS")
  gufo_extension_target(
    NAME ${name}
    SOURCES
      ${source}
      ${_arg_EXTRA_SOURCES}
    LINK_LIBRARIES
      gufo_qwen3_vl_retrieval_hip
      gufo_qwen3_vl_retrieval
      gufo_ext_runtime
      ${_qwen3_vl_retrieval_gpu_test_libs}
      ${_arg_EXTRA_LIBS}
      hip::host
      Threads::Threads
  )
  if(TARGET ${name})
    target_compile_definitions(${name} PRIVATE
      ENGINE_ENABLE_HIP=1
      "QWEN3_VL_RETRIEVAL_FIXTURE_DIR=\"${_qwen3_vl_retrieval_fixture_dir}\"")
    add_test(NAME qwen3_vl_retrieval.${label} COMMAND ${name})
    set_tests_properties(qwen3_vl_retrieval.${label} PROPERTIES
      LABELS "qwen3_vl_retrieval;hip;gpu;gfx1151;${label}"
      SKIP_RETURN_CODE 77
      RUN_SERIAL TRUE)
  endif()
endfunction()

_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_config_test tests/config_test.cpp config)
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_probe_test tests/probe_test.cpp probe)
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_weights_test tests/weights_test.cpp weights)

# Work-area fragments (engine, text, image, embedding, rerank). Each adds its
# own sources and tests to the targets above and is optional here.
foreach(_qwen3_vl_retrieval_area IN ITEMS engine text image embedding rerank reference)
  include("${GUFO_EXTENSION_BUILD_ROOT}/cmake/${_qwen3_vl_retrieval_area}.cmake" OPTIONAL)
endforeach()

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/qwen3_vl_retrieval)
