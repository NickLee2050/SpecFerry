#!/usr/bin/env bash
# Keep both stages until the caller has verified and published the binaries.
set -euo pipefail
cd "$(dirname "$0")/../../.."
kind=${1:?expected cli or rust}
profile=${2:?expected release or debug}
dest=${3:?expected a new staging directory}
[[ $kind == cli || $kind == rust ]] || exit 2
[[ $profile == release || $profile == debug ]] || exit 2
[[ $(uname -m) == aarch64 && -d $dest && ! -L $dest ]] || exit 2
# Separate clones and worktrees, even when the branch or the checkout name changes.
key=$(printf '%s\n' "$(hostname)" "$PWD" | cksum | cut -d' ' -f1)
files=$dest/sources
git ls-files -co --exclude-standard -z -- Cargo.toml Cargo.lock CMakeLists.txt cmake \
  cli framework tools/build tools/reference/rk1828_dense.rs \
  tools/validate/rk1828 tools/validate/qwen3_5/tolerances.json \
  tools/deploy/export/rk1828/check_toolchain.sh config/catalog.toml |
  while IFS= read -r -d '' path; do
    case $path in
      *.rs|*.h|*.hpp|*.c|*.cpp|*.cmake|*.sh|*/Cargo.toml|*/CMakeLists.txt|Cargo.*|CMakeLists.txt|\
      cmake/devices/rk1828/runners.txt|cli/platform/np101/host/faults.txt|config/catalog.toml|\
      tools/validate/qwen3_5/tolerances.json)
        if [[ -f $path && ! -L $path ]]; then printf '%s\0' "$path"; fi ;;
    esac
  done > "$files"
# The remote only receives compiler inputs, never .git, local settings, weights or reports.
start=$SECONDS
umask 077
mkdir -p .cache/reports
record=$(mktemp -d ".cache/reports/cross-$kind-$profile-XXXXXXXX")
echo "Cross build evidence: $PWD/$record" >&2
printf '%s\n' "$kind $profile" > "$record/build"
tar --null --no-recursion -czf "$record/source.tar.gz" -T "$files"
stage=$(ssh -T -o BatchMode=yes fpga03 'mktemp -d /tmp/specferry-source.XXXXXXXX')
[[ $stage =~ ^/tmp/specferry-source\.[[:alnum:]]{8}$ ]] || exit 1
echo "Remote stage: fpga03:$stage" >&2
printf '%s' "$stage" > "$dest/remote-stage"
# Return Cargo diagnostics even on failure. An interrupted transfer leaves the remote copy intact.
ssh -T -o BatchMode=yes fpga03 "bash -c '
  set -eu
  cd $stage
  tar xzf -
  bash tools/build/rk1828/worker.sh $key $kind $profile || {
    rc=\$?
    if [[ -f result/messages.jsonl ]]; then
      tar -C result -cf - messages.jsonl
    else
      tar -cf - --files-from /dev/null
    fi
    exit \$rc
  }
'" < "$record/source.tar.gz" 2> >(tee "$record/build.log" >&2) |
  tar -C "$dest" -xf -
if [[ -f $dest/messages.jsonl ]]; then
  gzip -c "$dest/messages.jsonl" > "$record/messages.jsonl.gz"
fi
echo "Cross build with transfer: ${SECONDS}s" >&2
for path in "$dest"/*; do
  case ${path##*/} in
    specferry|specferry_rk1828_*)
      [[ -f $path && ! -L $path && -x $path ]] || exit 1
      LC_ALL=C readelf -h "$path" | grep -q 'Machine:.*AArch64' ;;
    sources|messages.jsonl|remote-stage) ;;
    *) echo "Unexpected cross output: $path" >&2; exit 1 ;;
  esac
done
