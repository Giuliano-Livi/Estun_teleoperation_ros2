#!/usr/bin/env bash
# Open a bash shell inside the ESTUN ROS 2 container.
set -e
cd "$(dirname "$0")/.."
export USER_UID=$(id -u) USER_GID=$(id -g)
xhost +local:docker >/dev/null 2>&1 || true
exec docker compose run --rm estun bash
