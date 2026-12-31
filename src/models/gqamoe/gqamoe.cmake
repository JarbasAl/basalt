# src/models/gqamoe/gqamoe.cmake - ordinary attention with many routed experts (Step 3.7 Flash): the model library, its
# kernels and unit tests. Included from cmake/model_libs.cmake under `if(BASALT_MODEL_GQAMOE)`.
add_library(model_gqamoe STATIC src/models/gqamoe/adapter.cpp src/models/gqamoe/pack.cpp src/models/gqamoe/model.cpp
                                src/models/gqamoe/session.cpp src/models/gqamoe/session_head.cpp src/models/gqamoe/indexer.cpp
                                src/models/gqamoe/session_ergo.cpp src/models/gqamoe/session_sparse.cpp
                                src/models/gqamoe/kernels/ops.cu src/models/gqamoe/kernels/indexer.cu
                                src/models/gqamoe/kernels/sparse_attn.cu)
target_include_directories(model_gqamoe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_gqamoe PUBLIC model tokenizer core kernels expert_tier expert_prompt mmq window_gemm ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the model's own kernels and the given-frequency rotation against references (GPU)
  add_executable(gqamoe_ops_parity tests/models/gqamoe/ops_parity.cpp)
  target_include_directories(gqamoe_ops_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(gqamoe_ops_parity PRIVATE model_gqamoe ${_gpu_runtime_target})
  basalt_gpu_test(NAME gqamoe_ops_parity COMMAND gqamoe_ops_parity)
  # the pack's logits for token ids, compared with llama.cpp's on the same GGUF
  add_executable(gqamoe_logits tests/models/gqamoe/logits.cpp)
  target_link_libraries(gqamoe_logits PRIVATE models ${_gpu_runtime_target} warnings)
  basalt_embed_manifest(gqamoe_logits)
endif()
