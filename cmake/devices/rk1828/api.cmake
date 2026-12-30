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

if(SPECFERRY_RK1828_SDK_ONLY)
  if(NOT SPECFERRY_CHECK_SDK)
    message(FATAL_ERROR "SDK-only configuration requires SPECFERRY_CHECK_SDK")
  endif()
  return()
endif()
find_program(SPECFERRY_BINDGEN bindgen HINTS ENV BINDGEN_DIR REQUIRED)
find_program(SPECFERRY_CARGO cargo REQUIRED)
find_program(SPECFERRY_RUSTC rustc REQUIRED)

# Build a group in a single Cargo process. Keep individual targets available
# for incremental experiments without publishing unrelated executables.
function(specferry_rk1828_runner target package)
  if(ARGN)
    set(binaries ${ARGN})
    set(default_build ALL)
  else()
    set(binaries ${target})
    set(products BYPRODUCTS "${SPECFERRY_RUNTIME_DIR}/${target}")
  endif()
  set(cargo_target "${CMAKE_BINARY_DIR}/cargo")
  set(cargo_output "${cargo_target}")
  if(SPECFERRY_RUST_TARGET)
    set(cargo_output "${cargo_target}/${SPECFERRY_RUST_TARGET}")
    set(target_args --target "${SPECFERRY_RUST_TARGET}")
  endif()
  foreach(runner IN LISTS binaries)
    list(APPEND bins --bin "${runner}")
    list(APPEND sources "${cargo_output}/${SPECFERRY_CARGO_MODE}/${runner}")
  endforeach()
  if(package STREQUAL "specferry-rk1828")
    set(sdk_env "BINDGEN=${SPECFERRY_BINDGEN}" "RKNN3_INCLUDE_DIR=${RKNN3_INCLUDE_DIR}"
        "RKNN3_LIBRARY=${RKNN3_LIBRARY}")
  endif()
  add_custom_target(${target} ${default_build}
    COMMAND "${CMAKE_COMMAND}" -E env "RUSTC=${SPECFERRY_RUSTC}" ${sdk_env}
            "${SPECFERRY_CARGO}" build --offline --locked ${SPECFERRY_CARGO_FLAGS}
            --manifest-path "${CMAKE_SOURCE_DIR}/Cargo.toml" --target-dir "${cargo_target}"
            -p "${package}" ${target_args} ${bins}
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPECFERRY_RUNTIME_DIR}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${sources} "${SPECFERRY_RUNTIME_DIR}"
    ${products}
    USES_TERMINAL VERBATIM)
endfunction()

set(runner_list "${CMAKE_CURRENT_LIST_DIR}/runners.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${runner_list}")
file(STRINGS "${runner_list}" runtime_runners)
specferry_rk1828_runner(specferry_rk1828_runtime specferry-rk1828 ${runtime_runners})

set(probes specferry_rk1828_projection specferry_rk1828_pipeline
           specferry_rk1828_attention specferry_rk1828_delta specferry_rk1828_output)
foreach(runner IN ITEMS ${runtime_runners} specferry_rk1828_gemma_generate ${probes})
  specferry_rk1828_runner(${runner} specferry-rk1828)
endforeach()
foreach(runner IN ITEMS specferry_rk1828_length_report specferry_rk1828_qwen4_state
                        specferry_rk1828_qwen4_kv_handoff specferry_rk1828_dense_reference)
  specferry_rk1828_runner(${runner} specferry-inference)
endforeach()
add_custom_target(specferry_rk1828_rust DEPENDS specferry_rk1828_qwen4_generate
                  specferry_rk1828_length_report specferry_rk1828_dense_generate
                  specferry_rk1828_gemma_generate ${probes})
