# Keep nested Cargo builds in the same profile as their CMake consumers.
set(SPECFERRY_CARGO_MODE release)
set(SPECFERRY_CARGO_FLAGS --release)
if(mode STREQUAL "debug")
  set(SPECFERRY_CARGO_MODE debug)
  set(SPECFERRY_CARGO_FLAGS "")
endif()

if(NOT CMAKE_CXX_COMPILER_LOADED)
  return()
endif()
find_package(Threads REQUIRED)
# RK1828 only needs the shared C++ contracts for offline tests.
if(SPECFERRY_TARGET STREQUAL "rk1828")
  set(standalone_only EXCLUDE_FROM_ALL)
endif()

# Shared data contracts and integrity checks do not depend on the device SDK.
if(NOT SPECFERRY_TARGET STREQUAL "rk1828" OR BUILD_TESTING)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  add_library(np101_data ${standalone_only}
    framework/devices/np101/api/tensor_spec.cpp
    framework/devices/np101/api/weights.cpp
    framework/devices/np101/api/component_spec.cpp
    framework/devices/np101/api/memory_budget.cpp)
  target_compile_features(np101_data PUBLIC cxx_std_17)
  target_include_directories(np101_data PUBLIC framework)
  target_link_libraries(np101_data PUBLIC OpenSSL::Crypto Threads::Threads)
  target_compile_options(np101_data PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(specferry_diagnostics ${standalone_only} framework/inference/sdk_timing.cpp)
target_compile_features(specferry_diagnostics PUBLIC cxx_std_17)
target_include_directories(specferry_diagnostics PUBLIC framework)
target_compile_options(specferry_diagnostics PRIVATE -Wall -Wextra -Wpedantic)

if(NOT SPECFERRY_TARGET STREQUAL "rk1828")
  add_library(qwen_data framework/models/qwen3_5/config.cpp)
  target_link_libraries(qwen_data PUBLIC np101_data)
  target_compile_options(qwen_data PRIVATE -Wall -Wextra -Wpedantic)

  add_library(opt_data framework/models/opt/config.cpp)
  target_link_libraries(opt_data PUBLIC np101_data)
  target_compile_options(opt_data PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(specferry_generation ${standalone_only}
  framework/inference/generation.cpp
  framework/inference/correction.cpp
  framework/inference/correction_execution.cpp
  framework/inference/request.cpp framework/inference/report.cpp framework/io/files.cpp)
target_compile_features(specferry_generation PUBLIC cxx_std_17)
target_include_directories(specferry_generation PUBLIC framework)
target_link_libraries(specferry_generation PUBLIC specferry_diagnostics)
target_compile_options(specferry_generation PRIVATE -Wall -Wextra -Wpedantic)

# Independent process supervision has no SDK or model dependency.
add_library(specferry_supervision ${standalone_only} framework/supervision/process.cpp)
target_compile_features(specferry_supervision PUBLIC cxx_std_17)
target_include_directories(specferry_supervision PUBLIC framework)
target_link_libraries(specferry_supervision PUBLIC Threads::Threads)
# On GCC 8 the archive must follow the static libraries that use std::filesystem.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  foreach(target np101_data specferry_diagnostics specferry_supervision)
    if(TARGET ${target})
      target_link_libraries(${target} PUBLIC stdc++fs)
    endif()
  endforeach()
endif()
target_compile_options(specferry_supervision PRIVATE -Wall -Wextra -Wpedantic)
option(SPECFERRY_RUST_SUPERVISOR "Use the Rust host process supervisor" OFF)
if(SPECFERRY_RUST_SUPERVISOR)
  if(CMAKE_CROSSCOMPILING OR SPECFERRY_TARGET STREQUAL "soc")
    message(FATAL_ERROR "Use the registered C++ supervisor for cross-built SoC packages")
  endif()
  find_program(SPECFERRY_CARGO cargo REQUIRED)
  add_custom_target(specferry_supervise ALL
    COMMAND "${SPECFERRY_CARGO}" build --offline --locked ${SPECFERRY_CARGO_FLAGS}
            -p specferry-supervise
            --manifest-path "${CMAKE_SOURCE_DIR}/Cargo.toml"
            --target-dir "${CMAKE_BINARY_DIR}/cargo"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPECFERRY_RUNTIME_DIR}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_BINARY_DIR}/cargo/${SPECFERRY_CARGO_MODE}/specferry_supervise"
            "${SPECFERRY_RUNTIME_DIR}"
    BYPRODUCTS "${SPECFERRY_RUNTIME_DIR}/specferry_supervise"
    USES_TERMINAL VERBATIM)
else()
  add_executable(specferry_supervise ${standalone_only} framework/cli/supervise.cpp)
  target_link_libraries(specferry_supervise PRIVATE specferry_supervision)
  target_compile_options(specferry_supervise PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(specferry_supervise PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${SPECFERRY_RUNTIME_DIR}")
endif()

# Link an executable even when a cross toolchain normally checks only static libraries.
function(specferry_check_sdk source)
  include(CheckCXXSourceCompiles)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  unset(SPECFERRY_SDK_LINKS CACHE)
  if(CMAKE_VERSION VERSION_LESS 3.26)
    check_cxx_source_compiles("${source}" SPECFERRY_SDK_LINKS)
    set(error_log "${CMAKE_BINARY_DIR}/CMakeFiles/CMakeError.log")
    if(NOT SPECFERRY_SDK_LINKS AND EXISTS "${error_log}")
      file(STRINGS "${error_log}" sdk_errors REGEX "undefined reference|error:|cannot find")
      list(JOIN sdk_errors "\n" sdk_link_log)
    endif()
  else()
    check_cxx_source_compiles("${source}" SPECFERRY_SDK_LINKS OUTPUT_VARIABLE sdk_link_log)
  endif()
  if(NOT SPECFERRY_SDK_LINKS)
    # Preserve symbols and version suffixes when CMake formats long linker messages.
    string(REPLACE "\n" "\n  " sdk_link_log "${sdk_link_log}")
    message(FATAL_ERROR "SDK cannot link for ${SPECFERRY_TARGET}\n  ${sdk_link_log}")
  endif()
endfunction()
