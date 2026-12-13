# Text front end: tokenizer, prompt builders, truncation and mRoPE positions.
# Host-only (no HIP). The tokenizer is Gufo's public Qwen family tokenizer.
if(TARGET gufo_qwen3_vl_retrieval)
  target_sources(gufo_qwen3_vl_retrieval PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/text/tokenizer.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/text/prompt.cpp"
  )
  target_link_libraries(gufo_qwen3_vl_retrieval PUBLIC gufo::qwen_family)
endif()

# Tests read the checkpoints' tokenizer files from QWEN3_VL_EMBEDDING_MODEL and
# QWEN3_VL_RERANKER_MODEL (a full model directory or just its small files) and
# exit 77 (skipped) without them.
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_text_tokenizer_test
  tests/text_tokenizer_test.cpp text_tokenizer TAG tokenizer)
_qwen3_vl_retrieval_cpu_test(qwen3_vl_retrieval_text_prompt_test
  tests/text_prompt_test.cpp text_prompt TAG prompt)
