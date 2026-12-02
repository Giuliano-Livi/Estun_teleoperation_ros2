#!/usr/bin/env bash
# Helper: ./run.sh build | shell | fake | real <ROBOT_IP>
set -e
cd "$(dirname "$0")"
export USER_UID=$(id -u) USER_GID=$(id -g)
xhost +local:docker >/dev/null 2>&1 || true
C="docker compose run --rm estun"
case "${1:-shell}" in
  image) docker compose build ;;
  build) $C ws-build ;;
  shell) $C bash ;;
  fake)  $C ros2 launch estun_mini_bringup bringup.launch.py use_fake_hardware:=true ;;
  real)  $C ros2 launch estun_mini_bringup bringup.launch.py use_fake_hardware:=false robot_ip:="${2:?robot ip}" ;;
  *) echo "usage: $0 image|build|shell|fake|real <ip>"; exit 1 ;;
esac
