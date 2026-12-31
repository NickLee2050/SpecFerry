cmake_minimum_required(VERSION 3.21)
project(SpecFerry LANGUAGES NONE)

# Cargo owns Rust compilation, target dependencies and incremental artifacts.
# CMake selects the host tools; the CLI in the source tree need not exist yet.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use cmake --preset cli to keep generated files out of the source tree")
endif()

foreach(dir build build/intermediate build/intermediate/cargo build/intermediate/ccache)
  if(IS_SYMLINK "${CMAKE_SOURCE_DIR}/${dir}")
    message(FATAL_ERROR "Refusing linked build path: ${dir}")
  endif()
endforeach()

find_program(CARGO cargo REQUIRED NO_CACHE)
get_filename_component(rust_bin "${CARGO}" DIRECTORY)
set(host_env "PATH=${rust_bin}:$ENV{PATH}")
if(NOT DEFINED ENV{CARGO_HOME} AND
   IS_DIRECTORY "${CMAKE_SOURCE_DIR}/.cache/specferry/cargo/registry")
  list(APPEND host_env "CARGO_HOME=${CMAKE_SOURCE_DIR}/.cache/specferry/cargo")
endif()

# Keep PATH wrappers such as ccache in front of the selected compiler.
file(GLOB clang_candidates "/usr/bin/clang-[0-9]*")
list(SORT clang_candidates COMPARE NATURAL ORDER DESCENDING)
set(version "")
foreach(candidate IN LISTS clang_candidates)
  if(candidate MATCHES "clang-([0-9]+)$")
    if(NOT EXISTS "/usr/bin/clang++-${CMAKE_MATCH_1}")
      continue()
    endif()
    set(version "-${CMAKE_MATCH_1}")
    break()
  endif()
endforeach()
foreach(lang CC CXX)
  if(NOT DEFINED ENV{${lang}})
    if(lang STREQUAL "CC")
      set(name clang)
    else()
      set(name clang++)
    endif()
    find_program(${lang}_bin NAMES "${name}${version}" "${name}" REQUIRED NO_CACHE)
    list(APPEND host_env "${lang}=${${lang}_bin}")
  endif()
endforeach()

function(add_cli_target action)
  add_custom_target(${action} ${ARGN}
    COMMAND "${CMAKE_COMMAND}" -E env ${host_env}
            "${CARGO}" run --quiet --release --locked -p specferry-build -- "${action}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "SpecFerry ${action}"
    USES_TERMINAL VERBATIM)
endfunction()

add_cli_target(cli ALL)
add_cli_target(cli-debug)
add_cli_target(test-cli)
