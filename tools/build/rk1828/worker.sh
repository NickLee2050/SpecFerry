#!/usr/bin/env bash
# Runs in an ephemeral source snapshot on fpga03. Only the result archive goes to stdout.
set -euo pipefail
exec 3>&1 >&2
key=$1 kind=$2 profile=$3
sdk=$HOME/.local/share/specferry/rk1828
target=aarch64-unknown-linux-gnu
export PATH="$sdk/active/bin:$sdk/tools/bin:$PATH"
export CARGO_HOME="$sdk/cargo"
export CARGO_BUILD_JOBS=$(nproc)
export CMAKE_BUILD_PARALLEL_LEVEL=$CARGO_BUILD_JOBS
export CC_aarch64_unknown_linux_gnu=clang AR_aarch64_unknown_linux_gnu=llvm-ar
export CFLAGS_aarch64_unknown_linux_gnu="--target=aarch64-linux-gnu --sysroot=$sdk/sysroot"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=clang
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="\
-C link-arg=--target=aarch64-linux-gnu -C link-arg=--sysroot=$sdk/sysroot -C link-arg=-fuse-ld=lld"
export BINDGEN_EXTRA_CLANG_ARGS="$CFLAGS_aarch64_unknown_linux_gnu"
export LIBCLANG_PATH=/usr/lib64
work="/tmp/specferry-rk-$UID-$key"
if ! mkdir -m 700 "$work" 2>/dev/null; then
  [[ ! -L $work && -O $work && -d $work && $(stat -c %a "$work") == 700 ]] || exit 1
fi
exec 9>"$work/build.lock"
flock -x 9
# This mirror contains selected source files only. Never sync over a checkout or a target tree.
rsync -rlc --delete ./ "$work/source/"
result=$PWD/result
mkdir "$result"
cd "$work/source"
echo "fpga03 $(rustc -V) target=$target jobs=$CARGO_BUILD_JOBS" >&2
start=$SECONDS
if [[ $kind == cli ]]; then
  flags=()
  if [[ $profile == release ]]; then flags+=(--release); fi
  cargo build --offline --locked -p specferry --bin specferry --target "$target" \
    --target-dir "$work/cargo" "${flags[@]}" --message-format=json-render-diagnostics \
    > "$result/messages.jsonl"
  cp "$work/cargo/$target/$profile/specferry" "$result/"
else
  [[ $kind == rust ]] || exit 2
  tree="$work/cmake/$kind/$profile"
  cmake -S . -B "$tree" -G Ninja -DCMAKE_BUILD_TYPE="${profile^}" \
    -DSPECFERRY_TARGET=rk1828 -DBUILD_TESTING=OFF -DSPECFERRY_CHECK_SDK=ON \
    -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu \
    -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld \
    -DCMAKE_SYSROOT="$sdk/sysroot" -DRKNN3_INCLUDE_DIR="$sdk/include" \
    -DRKNN3_LIBRARY="$sdk/librknn3_api.so" -DSPECFERRY_RUST_TARGET="$target"
  cmake --build "$tree" --target specferry_rk1828_runtime
  mapfile -t runners < cmake/devices/rk1828/runners.txt
  for binary in "${runners[@]}"; do cp "$tree/bin/$binary" "$result/"; done
fi
echo "fpga03 build_seconds=$((SECONDS-start))"
tar -C "$result" -cf - . >&3
