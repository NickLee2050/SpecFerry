#!/usr/bin/env bash
# Snapshot only the target development files. Do not copy user or system configuration.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ $(uname -m) == aarch64 ]] || { echo 'Run on the RK board' >&2; exit 1; }
base=.local/share/specferry/rk1828
gcc_version=$(gcc -dumpversion)
lib=usr/lib/aarch64-linux-gnu
sdk=${RKNN3_INCLUDE_DIR:?Use specferry manage env --target rk1828 --exec}
library=${RKNN3_LIBRARY:?Missing RKNN3 library}
test -f "$sdk/rknn3_api.h"
test -f "$library"
ssh fpga03 "mkdir -p -m 700 $base/{cargo,sysroot,include}"
{
  dpkg-query -L libc6-dev linux-libc-dev "libstdc++-$gcc_version-dev" "libgcc-$gcc_version-dev" |
    sed -nE 's@^/(usr/(include/|lib/gcc/aarch64-linux-gnu/|lib/aarch64-linux-gnu/).*)@\1@p'
  (cd / && printf '%s\n' "$lib/ld-linux-aarch64.so.1" \
    "$lib"/lib{c,m,mvec,stdc++,gcc_s,dl,pthread,rt}.so.*)
} | sort -u | tar -C / --no-recursion -czf - -T - |
  ssh fpga03 "cd $base/sysroot && tar xzf - && ln -sfn usr/lib lib &&
    ln -sfn aarch64-linux-gnu/ld-linux-aarch64.so.1 usr/lib/ld-linux-aarch64.so.1"
rsync -rtL "$sdk/" fpga03:"$base/include/"
rsync -tL "$library" fpga03:"$base/librknn3_api.so"
# Only the public crates.io index and compressed packages, never Cargo credentials.
registry=${CARGO_HOME:-.cache/specferry/cargo}/registry
if [[ ! -d $registry/cache ]]; then registry=$HOME/.cargo/registry; fi
rsync -rt --relative "$registry"/./{cache,index}/index.crates.io-*/ \
  fpga03:"$base/cargo/registry/"
