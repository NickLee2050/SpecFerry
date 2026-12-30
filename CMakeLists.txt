cmake_minimum_required(VERSION 3.18)

file(RELATIVE_PATH build_location "${CMAKE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR OR
   build_location MATCHES "^(framework|cli|tools|tests|cmake)(/|$)")
  message(FATAL_ERROR "Configure outside source directories under build/intermediate/cmake")
endif()

set(SPECFERRY_TARGET "" CACHE STRING "Execution platform: host, ep, soc or rk1828")
set_property(CACHE SPECFERRY_TARGET PROPERTY STRINGS host ep soc rk1828)
if(NOT SPECFERRY_TARGET MATCHES "^(host|ep|soc|rk1828)$")
  message(FATAL_ERROR
    "Select -DSPECFERRY_TARGET=host, ep, soc or rk1828 and a separate build directory")
endif()
if(DEFINED SPECFERRY_CONFIGURED_TARGET AND
   NOT SPECFERRY_CONFIGURED_TARGET STREQUAL SPECFERRY_TARGET)
  message(FATAL_ERROR
    "Do not change platforms in an existing build directory; "
    "use a separate platform build directory")
endif()
set(SPECFERRY_CONFIGURED_TARGET "${SPECFERRY_TARGET}" CACHE INTERNAL "Platform bound to this build")

option(BUILD_TESTING "Build and register offline tests" ON)
if(SPECFERRY_TARGET STREQUAL "rk1828" AND
   NOT BUILD_TESTING AND NOT SPECFERRY_CHECK_SDK AND NOT SPECFERRY_RUST_SUPERVISOR)
  project(SpecFerry LANGUAGES NONE)
else()
  project(SpecFerry LANGUAGES CXX)
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()
string(TOLOWER "${CMAKE_BUILD_TYPE}" mode)

# Export compiler flags and include paths for clangd.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Keep experimental trees self-contained. Only standard configurations publish executables.
set(SPECFERRY_RUNTIME_DIR "${CMAKE_BINARY_DIR}/bin")
if(build_location MATCHES "^build/intermediate/cmake/([^/]+)/(default|rust|cpp)/(debug|release)$")
  set(config_target "${CMAKE_MATCH_1}")
  set(config_variant "${CMAKE_MATCH_2}")
  set(config_mode "${CMAKE_MATCH_3}")
  set(expected_target "${SPECFERRY_TARGET}")
  set(expected_variant default)
  if(SPECFERRY_TARGET MATCHES "^(ep|soc)$")
    set(expected_target "np101-${SPECFERRY_TARGET}")
  elseif(SPECFERRY_TARGET STREQUAL "rk1828")
    set(expected_variant rust)
  endif()
  if(NOT config_target STREQUAL expected_target OR NOT config_variant STREQUAL expected_variant
     OR NOT config_mode STREQUAL mode)
    message(FATAL_ERROR "Build directory must match target, implementation and build type")
  endif()
  set(config "${config_target}/${config_variant}/${config_mode}")
  set(SPECFERRY_RUNTIME_DIR "${CMAKE_SOURCE_DIR}/build/runtime/${config}")
  set(clangd_database "${CMAKE_SOURCE_DIR}/build/intermediate/compile_commands.json")
  if(CMAKE_CXX_COMPILER_LOADED AND mode STREQUAL "release" AND
      (IS_SYMLINK "${clangd_database}" OR NOT EXISTS "${clangd_database}"))
    file(CREATE_LINK "cmake/${config}/compile_commands.json" "${clangd_database}" SYMBOLIC)
  endif()
endif()

if(SPECFERRY_TARGET MATCHES "^(ep|soc)$")
  include(cmake/devices/np101/${SPECFERRY_TARGET}.cmake)
endif()
include(cmake/common.cmake)
message(STATUS "SpecFerry target: ${SPECFERRY_TARGET} (${CMAKE_SYSTEM_PROCESSOR})")
if(CMAKE_CXX_COMPILER_LOADED)
  message(STATUS "Compiler: ${CMAKE_CXX_COMPILER}")
endif()
if(SPECFERRY_TARGET MATCHES "^(ep|soc)$")
  include(cmake/devices/np101/api.cmake)
  message(STATUS "Platform implementation: ${SPECFERRY_PLATFORM_SOURCE}")
  message(STATUS "SDK headers: ${LJMICRO_SDK_INCLUDE_DIR}")
  message(STATUS "SDK libraries: ${LJMICRO_SDK_LIBRARY_DIR}")
  include(cmake/targets.cmake)
elseif(SPECFERRY_TARGET STREQUAL "rk1828")
  include(cmake/devices/rk1828/api.cmake)
endif()

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
