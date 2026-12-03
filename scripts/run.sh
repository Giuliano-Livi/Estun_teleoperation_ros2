#!/usr/bin/env bash
# Open a bash shell inside the ESTUN ROS 2 container (webcam passed through if present).
set -e
cd "$(dirname "$0")/.."
export USER_UID=$(id -u) USER_GID=$(id -g)
export VIDEO_GID=$(getent group video | cut -d: -f3)
xhost +local:docker >/dev/null 2>&1 || true
files=(-f docker-compose.yml)
[ -e /dev/video0 ] && files+=(-f docker-compose.camera.yml)
exec docker compose "${files[@]}" run --rm estun bash
