find_path(RKNN3_INCLUDE_DIR rknn3_api.h REQUIRED)
find_library(RKNN3_LIBRARY rknn3_api REQUIRED)
add_library(rk1828_graph framework/devices/rk1828/graph/graph.cpp)
target_compile_features(rk1828_graph PUBLIC cxx_std_17)
target_include_directories(rk1828_graph PUBLIC framework)
target_include_directories(rk1828_graph SYSTEM PUBLIC ${RKNN3_INCLUDE_DIR})
target_link_libraries(rk1828_graph PUBLIC ${RKNN3_LIBRARY})
target_compile_options(rk1828_graph PRIVATE -Wall -Wextra -Wpedantic)

add_executable(specferry_rk1828_qwen_generate framework/cli/rk1828_qwen_generate.cpp
               framework/models/qwen3_5/rk1828/generate.cpp)
target_link_libraries(specferry_rk1828_qwen_generate PRIVATE rk1828_graph specferry_generation)
target_compile_options(specferry_rk1828_qwen_generate PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(specferry_rk1828_qwen_generate PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_library(rk1828_session framework/devices/rk1828/session/session.cpp)
target_link_libraries(rk1828_session PUBLIC rk1828_graph specferry_generation)
target_compile_options(rk1828_session PRIVATE -Wall -Wextra -Wpedantic)

foreach(adapter IN ITEMS qwen gemma qwen_segmented)
  set(session_cli specferry_rk1828_${adapter}_session)
  add_executable(${session_cli} framework/cli/rk1828_${adapter}_session.cpp)
  target_link_libraries(${session_cli} PRIVATE rk1828_session)
  target_compile_options(${session_cli} PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(${session_cli} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endforeach()
target_sources(specferry_rk1828_gemma_session PRIVATE framework/models/gemma4/rk1828/session.cpp)

add_library(rk1828_qwen_mixed
            framework/models/qwen3_5/rk1828/mixed/deployment.cpp
            framework/models/qwen3_5/rk1828/mixed/graphs.cpp
            framework/models/qwen3_5/rk1828/mixed/plan.cpp
            framework/models/qwen3_5/rk1828/mixed/runtime.cpp)
target_link_libraries(rk1828_qwen_mixed PUBLIC rk1828_graph specferry_generation Threads::Threads)
target_compile_options(rk1828_qwen_mixed PRIVATE -Wall -Wextra -Wpedantic)

add_executable(specferry_rk1828_qwen_mixed framework/cli/rk1828_qwen_mixed.cpp)
target_link_libraries(specferry_rk1828_qwen_mixed PRIVATE rk1828_qwen_mixed)
target_compile_options(specferry_rk1828_qwen_mixed PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(specferry_rk1828_qwen_mixed PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_library(rk1828_qwen4_delta framework/models/qwen4/rk1828/delta_m1.cpp)
target_link_libraries(rk1828_qwen4_delta PRIVATE Threads::Threads)
target_compile_features(rk1828_qwen4_delta PUBLIC cxx_std_17)
target_include_directories(rk1828_qwen4_delta PUBLIC framework)
target_compile_options(rk1828_qwen4_delta PRIVATE -Wall -Wextra -Wpedantic)

add_executable(specferry_rk1828_qwen4_state tools/validate/rk1828/qwen4_state.cpp)
target_link_libraries(specferry_rk1828_qwen4_state PRIVATE rk1828_graph)
target_compile_options(specferry_rk1828_qwen4_state PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(specferry_rk1828_qwen4_state PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(SPECFERRY_BUILD_RK1828_RUST "Build the Rust RK1828 runners" OFF)
if(SPECFERRY_BUILD_RK1828_RUST)
  find_program(SPECFERRY_CARGO cargo REQUIRED)
  find_program(SPECFERRY_RUSTC rustc REQUIRED)
  set_target_properties(rk1828_graph rk1828_qwen4_delta PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(specferry_rk1828_bridge SHARED framework/devices/rk1828/graph/graph_c_api.cpp
             framework/models/qwen4/rk1828/delta_m1_c_api.cpp)
  target_link_libraries(specferry_rk1828_bridge PRIVATE rk1828_graph rk1828_qwen4_delta)
  target_compile_options(specferry_rk1828_bridge PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(specferry_rk1828_bridge PROPERTIES
                        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

  set(rk1828_rust_manifest "${CMAKE_SOURCE_DIR}/framework/devices/rk1828/rust/Cargo.toml")
  set(rk1828_cargo_target "${CMAKE_BINARY_DIR}/cargo")
  function(specferry_rk1828_runner runner)
    add_custom_target(${runner} ${ARGN}
      COMMAND "${CMAKE_COMMAND}" -E env
              "RUSTC=${SPECFERRY_RUSTC}"
              "SPECFERRY_RK1828_BRIDGE_DIR=$<TARGET_FILE_DIR:specferry_rk1828_bridge>"
              "${SPECFERRY_CARGO}" build --offline --locked --release --bin "${runner}"
              --manifest-path "${rk1828_rust_manifest}" --target-dir "${rk1828_cargo_target}"
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different
              "${rk1828_cargo_target}/release/${runner}" "${CMAKE_BINARY_DIR}/bin"
      BYPRODUCTS "${CMAKE_BINARY_DIR}/bin/${runner}"
      DEPENDS specferry_rk1828_bridge
      USES_TERMINAL VERBATIM)
  endfunction()

  # Keep the aggregate target for full diagnostic builds. Normal builds need only generation.
  specferry_rk1828_runner(specferry_rk1828_qwen4_generate ALL)
  specferry_rk1828_runner(specferry_rk1828_length_report)
  specferry_rk1828_runner(specferry_rk1828_dense_generate)
  specferry_rk1828_runner(specferry_rk1828_gemma_generate)
  set(rk1828_probes specferry_rk1828_projection specferry_rk1828_pipeline
      specferry_rk1828_attention specferry_rk1828_delta specferry_rk1828_output)
  foreach(runner IN LISTS rk1828_probes)
    specferry_rk1828_runner(${runner})
  endforeach()
  add_custom_target(specferry_rk1828_rust DEPENDS specferry_rk1828_qwen4_generate
                    specferry_rk1828_length_report specferry_rk1828_dense_generate
                    specferry_rk1828_gemma_generate ${rk1828_probes})
endif()
