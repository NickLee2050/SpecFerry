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

# Bootstrap without relying on SpecFerry or an unversioned distribution symlink.
set(cli_manifest "${CMAKE_SOURCE_DIR}/cli/Cargo.toml")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${cli_manifest}")
file(STRINGS "${cli_manifest}" rust_requirement REGEX "^rust-version *=" LIMIT_COUNT 1)
if(NOT rust_requirement MATCHES "\"([0-9]+[.][0-9]+([.][0-9]+)?)\"")
  message(FATAL_ERROR "Missing CLI rust-version in ${cli_manifest}")
endif()
set(minimum_rust "${CMAKE_MATCH_1}")
cmake_path(CONVERT "$ENV{PATH}" TO_CMAKE_PATH_LIST rust_path)
file(GLOB rust_packages "/usr/lib/rust-[0-9]*/bin")
list(SORT rust_packages COMPARE NATURAL ORDER DESCENDING)
foreach(dir IN LISTS rust_path rust_packages)
  if(NOT IS_ABSOLUTE "${dir}" OR NOT EXISTS "${dir}/cargo" OR NOT EXISTS "${dir}/rustc")
    continue()
  endif()
  set(compatible TRUE)
  foreach(tool cargo rustc)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env RUSTUP_AUTO_INSTALL=0
                    "${dir}/${tool}" --version RESULT_VARIABLE rc
                    OUTPUT_VARIABLE version_text ERROR_QUIET TIMEOUT 5)
    if(NOT rc STREQUAL "0" OR NOT version_text MATCHES "^${tool} ([0-9.]+)"
       OR CMAKE_MATCH_1 VERSION_LESS minimum_rust)
      set(compatible FALSE)
      break()
    endif()
  endforeach()
  if(compatible)
    set(rust_bin "${dir}")
    break()
  endif()
endforeach()
if(NOT rust_bin)
  message(FATAL_ERROR "Expected cargo and rustc >= ${minimum_rust} in PATH or a Rust package")
endif()
set(CARGO "${rust_bin}/cargo")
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
