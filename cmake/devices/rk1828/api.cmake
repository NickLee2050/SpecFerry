find_path(RKNN3_INCLUDE_DIR rknn3_api.h REQUIRED)
find_library(RKNN3_LIBRARY rknn3_api REQUIRED)

if(SPECFERRY_CHECK_SDK)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES "${RKNN3_INCLUDE_DIR}")
  set(CMAKE_REQUIRED_LIBRARIES "${RKNN3_LIBRARY}")
  specferry_check_sdk("
#include <rknn3_api.h>
int main() {
  auto volatile shape = &rknn3_set_shape;
  auto volatile sync = &rknn3_mem_sync_range;
  auto volatile close_session = &rknn3_session_destroy;
  if (!shape || !sync || !close_session) return 1;
  rknn3_context context{};
  rknn3_init_extend options{};
  if (rknn3_init(&context, &options)) return 1;
  return rknn3_destroy(context);
}")
  cmake_pop_check_state()
endif()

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
  RUNTIME_OUTPUT_DIRECTORY "${SPECFERRY_RUNTIME_DIR}")

option(SPECFERRY_BUILD_RK1828_RUST "Build the Rust RK1828 runners" OFF)
option(SPECFERRY_NATIVE_RKNN3 "Use direct Rust RKNN3 graphs and sessions" OFF)
if(SPECFERRY_NATIVE_RKNN3)
  set(SPECFERRY_BUILD_RK1828_RUST ON)
  find_program(SPECFERRY_BINDGEN bindgen HINTS ENV BINDGEN_DIR REQUIRED)
  set(rk1828_features --features native-sdk,native-delta)
else()
  add_library(rk1828_session framework/devices/rk1828/session/session.cpp)
  target_link_libraries(rk1828_session PUBLIC rk1828_graph specferry_generation)
  target_compile_options(rk1828_session PRIVATE -Wall -Wextra -Wpedantic)

  foreach(adapter IN ITEMS qwen gemma qwen_segmented)
    set(session_cli specferry_rk1828_${adapter}_session)
    add_executable(${session_cli} framework/cli/rk1828_${adapter}_session.cpp)
    target_link_libraries(${session_cli} PRIVATE rk1828_session)
    target_compile_options(${session_cli} PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(${session_cli} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${SPECFERRY_RUNTIME_DIR}")
  endforeach()
  target_sources(specferry_rk1828_gemma_session PRIVATE framework/models/gemma4/rk1828/session.cpp)
endif()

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
  RUNTIME_OUTPUT_DIRECTORY "${SPECFERRY_RUNTIME_DIR}")

add_library(rk1828_qwen4_delta framework/models/qwen4/rk1828/delta_m1.cpp)
target_link_libraries(rk1828_qwen4_delta PRIVATE Threads::Threads)
target_compile_features(rk1828_qwen4_delta PUBLIC cxx_std_17)
target_include_directories(rk1828_qwen4_delta PUBLIC framework)
target_compile_options(rk1828_qwen4_delta PRIVATE -Wall -Wextra -Wpedantic)

add_executable(specferry_rk1828_qwen4_state tools/validate/rk1828/qwen4_state.cpp)
target_link_libraries(specferry_rk1828_qwen4_state PRIVATE rk1828_graph)
target_compile_options(specferry_rk1828_qwen4_state PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(specferry_rk1828_qwen4_state PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${SPECFERRY_RUNTIME_DIR}")

if(SPECFERRY_BUILD_RK1828_RUST)
  find_program(SPECFERRY_CARGO cargo REQUIRED)
  find_program(SPECFERRY_RUSTC rustc REQUIRED)
  set_target_properties(rk1828_graph rk1828_qwen4_delta PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(NOT SPECFERRY_NATIVE_RKNN3)
    add_library(specferry_rk1828_bridge SHARED
               framework/models/qwen4/rk1828/delta_m1_c_api.cpp)
    target_sources(specferry_rk1828_bridge PRIVATE framework/devices/rk1828/graph/graph_c_api.cpp)
    target_link_libraries(specferry_rk1828_bridge PRIVATE rk1828_graph rk1828_qwen4_delta)
    target_compile_options(specferry_rk1828_bridge PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(specferry_rk1828_bridge PROPERTIES
                          LIBRARY_OUTPUT_DIRECTORY "${SPECFERRY_RUNTIME_DIR}")
    set(bridge_target specferry_rk1828_bridge)
  endif()

  set(rk1828_rust_manifest "${CMAKE_SOURCE_DIR}/framework/devices/rk1828/Cargo.toml")
  set(rk1828_cargo_target "${CMAKE_BINARY_DIR}/cargo")
  function(specferry_rk1828_runner runner)
    add_custom_target(${runner} ${ARGN}
      COMMAND "${CMAKE_COMMAND}" -E env
              "RUSTC=${SPECFERRY_RUSTC}"
              "BINDGEN=${SPECFERRY_BINDGEN}" "RKNN3_INCLUDE_DIR=${RKNN3_INCLUDE_DIR}"
              "RKNN3_LIBRARY=${RKNN3_LIBRARY}"
              "SPECFERRY_RK1828_BRIDGE_DIR=${SPECFERRY_RUNTIME_DIR}"
              "${SPECFERRY_CARGO}" build --offline --locked ${SPECFERRY_CARGO_FLAGS}
              --bin "${runner}"
              ${rk1828_features}
              --manifest-path "${rk1828_rust_manifest}" --target-dir "${rk1828_cargo_target}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPECFERRY_RUNTIME_DIR}"
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different
              "${rk1828_cargo_target}/${SPECFERRY_CARGO_MODE}/${runner}" "${SPECFERRY_RUNTIME_DIR}"
      BYPRODUCTS "${SPECFERRY_RUNTIME_DIR}/${runner}"
      DEPENDS ${bridge_target}
      USES_TERMINAL VERBATIM)
  endfunction()

  if(SPECFERRY_NATIVE_RKNN3)
    foreach(adapter IN ITEMS qwen gemma qwen_segmented)
      specferry_rk1828_runner(specferry_rk1828_${adapter}_session ALL)
    endforeach()
  endif()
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
