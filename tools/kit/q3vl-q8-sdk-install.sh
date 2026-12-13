#!/usr/bin/env bash
# Operator script (build host, not a lane payload): install the staged q8 branch by the SDK route into a fresh
# store (compile only, GPU hidden), under the build lock. Prints store=<dir>; pass it to the device jobs as
# Q3VL_STORE. usage: q3vl-q8-sdk-install.sh   (run through remote-exec --cwd /var/tmp/extension-tests)
set -u
W=/var/tmp/extension-tests
EXT=$W/q3vl-q8
M=$EXT.modules-$(date +%s)
ls $W/gpu-kit/STOP 2>/dev/null && { echo STOP; exit 3; }
mkdir -p "$M/home" "$M/store" "$M/tmp"
cd $W && flock -w 3600 $W/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=24 TMPDIR=$M/tmp HOME=$M/home \
  GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$M/store \
  $W/sdk/gufo-0.41.0/bin/gufo extension install "$EXT" --yes
rc=$?
echo "install rc=$rc store=$M"
exit $rc
