#!/usr/bin/env bash
source /opt/ros/humble/setup.bash
[ -f /ws/_out/install/setup.bash ] && source /ws/_out/install/setup.bash
exec "$@"
