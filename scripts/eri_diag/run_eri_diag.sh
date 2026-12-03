#!/usr/bin/env bash
# Build and run eri_diag against the ESTUN ERI SDK. Works on any Linux PC with g++, with or
# without Docker and ROS.
#
#   bash run_eri_diag.sh ROBOT_IP [--request-control]
#
# SDK location (the estun_libs folder of estun_ros2, the branch that matches the controller):
#   default: <repo>/src/estun_ros2/estun_libs     or:  ESTUN_LIBS=/path/to/estun_libs bash run_eri_diag.sh ...
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash run_eri_diag.sh ROBOT_IP [--request-control]" >&2
  exit 2
fi
here=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
sdk=${ESTUN_LIBS:-$here/../../src/estun_ros2/estun_libs}
sdk=$(cd -- "$sdk" && pwd)
work=$(mktemp -d /tmp/estun-eri-diag.XXXXXX)

g++ -std=c++17 -Wall -O2 "$here/eri_diag.cpp" -I"$sdk/include" -L"$sdk/lib" \
  -Wl,--no-as-needed -lEstunRobotERI -llog4cpp -pthread \
  "-Wl,--disable-new-dtags,-rpath,$sdk/lib" -o "$work/eri_diag"
cp "$sdk/config/log4cpp.conf" "$work/log4cpp.conf"

echo "SDK: $sdk ($(strings "$sdk/lib/libEstunRobotERI.so" | grep -m1 'ERI-SDK Version' || echo 'version unknown'))"
echo "Logs: $work"
cd -- "$work"
set +e
timeout --signal=TERM --kill-after=2s 40s ./eri_diag "$@"
result=$?
set -e
echo "exit code: $result"
exit "$result"
