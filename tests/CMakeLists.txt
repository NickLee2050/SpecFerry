function(specferry_test_executable name source)
  add_executable(${name} ${source})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${name} PRIVATE ${ARGN})
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
endfunction()

function(specferry_device_check name source)
  specferry_test_executable(${name} ${source} ${ARGN})
  # Standalone builds keep tests/ beside bin/. Published checks use the runtime's supervisor.
  if(NOT SPECFERRY_RUNTIME_DIR STREQUAL "${CMAKE_BINARY_DIR}/bin")
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPECFERRY_RUNTIME_DIR}")
  endif()
  add_dependencies(${name} specferry_supervise)
endfunction()

function(specferry_native_test name source)
  specferry_device_check(${name} ${source} np101_test_support ${ARGN})
endfunction()

# Device diagnostics remain explicit commands; ordinary CTest must not open NP101.
add_custom_target(specferry_cpu_tests)
function(specferry_cpu_test name source contract)
  specferry_test_executable(${name} ${source} ${ARGN})
  add_dependencies(specferry_cpu_tests ${name})
  if(NOT CMAKE_CROSSCOMPILING)
    add_test(NAME ${contract} COMMAND ${name})
    set_tests_properties(${contract} PROPERTIES LABELS "unit;cpu;${SPECFERRY_TARGET}" TIMEOUT 30)
  endif()
endfunction()

option(SPECFERRY_BUILD_DEVICE_TESTS
  "Build explicit NP101 device checks (never registered with CTest)" OFF)
if(SPECFERRY_BUILD_DEVICE_TESTS AND NOT TARGET np101_context)
  message(FATAL_ERROR "Device checks require an EP or SoC build")
endif()
if(SPECFERRY_BUILD_DEVICE_TESTS)
  add_library(np101_test_support support/np101/test_support.cpp)
  target_link_libraries(np101_test_support PUBLIC np101_context)
  target_include_directories(np101_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(np101_test_support PRIVATE -Wall -Wextra -Wpedantic)
  specferry_native_test(np101_kv_cache_check
    device/np101/operators/kv_cache_check.cpp np101_kv_cache)
  specferry_native_test(np101_cache_append_check
    device/np101/operators/cache_append_check.cpp np101_ops)
  specferry_native_test(np101_decoder_check
    device/np101/models/opt/decoder_check.cpp np101_opt_decoder)

  specferry_native_test(np101_opt_io_check
    device/np101/models/opt/opt_io_check.cpp np101_opt_decoder)
  specferry_native_test(np101_sampling_check device/np101/operators/sampling_check.cpp np101_ops)
  specferry_native_test(np101_lookup_check device/np101/operators/lookup_check.cpp np101_ops)
  specferry_native_test(np101_projection_check
    device/np101/operators/projection_check.cpp np101_ops)
  specferry_native_test(np101_fp16_preservation_check
    device/np101/operators/fp16_preservation_check.cpp np101_ops)
  specferry_native_test(np101_generation_check
    device/np101/models/opt/generation_check.cpp np101_opt_decoder)
  specferry_native_test(np101_compiled_model_check
    device/np101/models/opt/compiled_model_check.cpp np101_opt_decoder)
  specferry_native_test(np101_compiled_graph_check
    device/np101/operators/compiled_graph_check.cpp np101_ops)
  specferry_device_check(np101_memory_check device/np101/operators/memory_check.cpp np101_context)
endif()

if(TARGET np101_context)
  specferry_cpu_test(np101_data_test unit/devices/np101/data_test.cpp
    np101_data_contract np101_context opt_data qwen_data)
endif()
specferry_cpu_test(generation_test unit/inference/generation_test.cpp
  autoregressive_generation_contract specferry_generation)
specferry_cpu_test(correction_test unit/inference/correction_test.cpp
  endpoint_correction_contract specferry_generation)
specferry_cpu_test(correction_execution_test unit/inference/correction_execution_test.cpp
  endpoint_correction_execution_contract specferry_generation)
specferry_cpu_test(diagnostics_test unit/devices/np101/diagnostics_test.cpp
  sdk_timing_contract specferry_generation)
specferry_cpu_test(memory_budget_test unit/devices/np101/memory_budget_test.cpp
  segmented_memory_budget np101_data)
if(TARGET np101_context)
  specferry_cpu_test(request_test unit/inference/request_test.cpp
    native_execution_request_contract np101_opt_decoder np101_decoder)
endif()
