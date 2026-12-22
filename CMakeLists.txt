cmake_minimum_required(VERSION 3.18)

file(RELATIVE_PATH build_location "${CMAKE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}")
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR OR
   build_location MATCHES "^(framework|cli|tools|tests|cmake)(/|$)")
  message(FATAL_ERROR "Configure outside source directories, for example with -B build/host")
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

project(SpecFerry LANGUAGES CXX)

# Export compiler flags and include paths for clangd.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(SPECFERRY_TARGET MATCHES "^(ep|soc)$")
  include(cmake/devices/np101/${SPECFERRY_TARGET}.cmake)
endif()
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
include(cmake/common.cmake)
message(STATUS "SpecFerry target: ${SPECFERRY_TARGET} (${CMAKE_SYSTEM_PROCESSOR})")
message(STATUS "Compiler: ${CMAKE_CXX_COMPILER}")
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

# clangd searches build/ from the source tree. Select the last configured platform.
if(CMAKE_BINARY_DIR STREQUAL "${CMAKE_SOURCE_DIR}/build/${SPECFERRY_TARGET}")
  set(clangd_database "${CMAKE_SOURCE_DIR}/build/compile_commands.json")
  if(IS_SYMLINK "${clangd_database}" OR NOT EXISTS "${clangd_database}")
    file(CREATE_LINK "${SPECFERRY_TARGET}/compile_commands.json" "${clangd_database}" SYMBOLIC)
  endif()
endif()
