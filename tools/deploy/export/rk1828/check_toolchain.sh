#!/usr/bin/env bash
# Run inside the final worker environment, before importing RKNN3.
set -euo pipefail
umask 077
if (( $# != 2 )); then
    echo "Usage: check_toolchain.sh TOOLKIT_DIR VERIFIED_PRIVATE_HOME" >&2
    exit 2
fi
shopt -s nullglob
archives=("$1"/rknn/3rdparty/rknrv_toolchain_linux_x64_*.tar.bz2)
if (( ${#archives[@]} != 1 )); then
    echo "Expected exactly one RKNN3 RISC-V toolchain archive in $1" >&2
    exit 1
fi
name=$(basename "${archives[0]}" .tar.bz2)
source_dir=$(realpath -e "$2/.local/$name")
target=${HOME:?}/.local/$name
if [[ ! -e "$target" && ! -L "$target" ]]; then
    # Never install into a login home or replace an existing SDK extraction.
    login_home=$(getent passwd "$(id -u)" | cut -d: -f6)
    if [[ ! -d "$HOME" || -z "$login_home" || "$HOME" -ef "$login_home" ]]; then
        echo "Set HOME to a private worker directory before linking the toolchain" >&2
        exit 1
    fi
    mkdir -p "$HOME/.local"
    ln -sT "$source_dir" "$target" || test "$target" -ef "$source_dir"
fi
if [[ ! "$target" -ef "$source_dir" ]]; then
    echo "Unexpected SDK toolchain at $target. Use a fresh worker HOME." >&2
    exit 1
fi

probe=$(mktemp -d "${TMPDIR:-/tmp}/specferry-rknrv.XXXXXXXX")
trap 'rm -f "$probe"/{input,linked}.o; rmdir "$probe"' EXIT
triple=$("$target/bin/clang" -print-target-triple)
[[ $triple == riscv32-rknrv-* ]] || { echo "Unexpected target: $triple" >&2; exit 1; }
"$target/bin/clang" -x c -c -o "$probe/input.o" - <<<'int sf_probe(void) {return 1;}'
"$target/bin/ld.lld" -r "$probe/input.o" -o "$probe/linked.o"
test -s "$probe/linked.o"
echo "RKNN3 compile and link passed: $triple ($target)"
