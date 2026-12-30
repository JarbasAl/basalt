# src/models/mladsa/mladsa.cmake - the MLA-DSA model library (DeepSeek V3.2 style) and its kernels and unit tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_MLADSA)`.
add_library(model_mladsa STATIC src/models/mladsa/adapter.cpp src/models/mladsa/pack.cpp
                                src/models/mladsa/model.cpp src/models/mladsa/session.cpp
                                src/models/mladsa/session_head.cpp
                                src/models/mladsa/session_prompt.cpp
                                src/models/mladsa/kernels/mla.cu)
target_include_directories(model_mladsa PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_mladsa PUBLIC model tokenizer core kernels expert_tier expert_prompt mmq ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the mladsa kernels against double CPU references (GPU)
  add_executable(mladsa_parity tests/models/mladsa/mla_parity.cpp)
  target_include_directories(mladsa_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mladsa_parity PRIVATE model_mladsa ${_gpu_runtime_target})
  basalt_gpu_test(NAME mladsa_parity COMMAND mladsa_parity)
endif()
