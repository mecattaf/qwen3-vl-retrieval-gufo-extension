#!/usr/bin/env bash
# Operator script (build host): the filer's install by URL of the tagged public commit into an empty store, the
# input of the q3vl-q8-url-smoke.sh payload. usage: q3vl-q8-url-install.sh <tag commit sha>
set -u
W=/var/tmp/extension-tests
R=$W/q3vl-q8-url-smoke
rm -rf "$R"; mkdir -p "$R/home" "$R/store" "$R/out"
export HOME=$R/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$R/store
ls $W/gpu-kit/STOP 2>/dev/null && { echo STOP; exit 3; }
s=$(date +%s)
df -h /nix | tail -1 >> "$R/out/install.log"
flock -w 7200 $W/locks/build.lock systemd-run --user --scope -q -p MemoryMax=32G \
  env CMAKE_BUILD_PARALLEL_LEVEL=24 HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  $W/sdk/gufo-0.41.0/bin/gufo extension install "https://github.com/mecattaf/qwen3-vl-retrieval-gufo-extension@${1:?tag commit}" --yes >> "$R/out/install.log" 2>&1
echo "install rc=$? seconds=$(( $(date +%s)-s ))" >> "$R/out/install.log"
tail -n 3 "$R/out/install.log"
