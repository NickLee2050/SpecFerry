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
[[ $kind == cli ]] || exit 2
flags=()
if [[ $profile == release ]]; then flags+=(--release); fi
cargo build --offline --locked -p specferry --bin specferry --target "$target" \
  --target-dir "$work/cargo" "${flags[@]}" --message-format=json-render-diagnostics \
  > "$result/messages.jsonl"
cp "$work/cargo/$target/$profile/specferry" "$result/"
echo "fpga03 build_seconds=$((SECONDS-start))"
tar -C "$result" -cf - . >&3
