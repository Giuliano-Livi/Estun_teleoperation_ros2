# ESTUN ER4 hand teleoperation (ROS 2 Humble)

A webcam tracks both hands with MediaPipe. The right hand moves the tool (x, y from the image, z from the
hand size) and pinches the gripper; left-hand gestures jog J4 / J5 / J6 and a left pinch toggles the zoom.
Runs the same in simulation (fake hardware) and on the real ER4-550-MI.

## First-time setup

Requires Ubuntu with Docker + Docker Compose, a webcam on `/dev/video0` and an X display.

```bash
git clone --recurse-submodules https://github.com/Giuliano-Livi/Estun_teleoperation_ros2.git
cd Estun_teleoperation_ros2
USER_UID=$(id -u) USER_GID=$(id -g) docker compose build     # first time only, several minutes
./scripts/run.sh                                               # shell in the container
```

Inside the container (first time and after every pull):

```bash
ws-build
source /ws/_out/install/setup.bash
```

Already cloned without submodules? `git submodule update --init`.
No webcam? Comment out the `/dev/video0` line in `docker-compose.yml`, the container won't start otherwise.

## Run

```bash
ros2 launch teleop_pkg teleop.launch.py                                                  # simulation
ros2 launch teleop_pkg teleop.launch.py use_fake_hardware:=false robot_ip:=192.168.6.63  # real robot
ros2 launch teleop_pkg teleop.launch.py use_camera:=false                                # no camera
```

Real robot: pendant in AUTO, servos ON, no alarm, no program running, PC on the `192.168.6.x` network.
First run on a new camera: calibrate z in the camera window, **N** with the hand near, **F** far.
Two PCs on the same network: give each a different `ROS_DOMAIN_ID`, or they drive each other's nodes.

Camera window keys: Q quit, R reset filters, S skeleton, N / F z calibration, Z lock z, J unlock J4 gestures,
W unlock J5 / J6 gestures, T wrist home, 1 zoom.

## Recording

```bash
ros2 bag record -a --qos-profile-overrides-path /ws/src/bags/qos.yaml -o /ws/src/bags/run_$(date +%H%M%S)
```

`/ws/src` is the only folder shared with the host: bags land in `src/bags/` (ignored by git).

## Package layout (`src/teleop_pkg/teleop_pkg`)

The two nodes are at the top, everything they use is in `lib/`:

| File | What it does |
|---|---|
| `target_assembler.py` | **Node**, camera side: webcam loop, publishes the hand targets, keys |
| `teleop_communication.py` | **Node**, command side: safety box, MoveIt IK, approach, gripper, 250 Hz commands |
| `lib/topics.py` | All topic / service names shared by the two nodes |
| `lib/workspace.py` | Workspace limits, arm reach limits, camera rectangle <-> robot mm |
| `lib/hand_tracker.py` | Webcam + MediaPipe (the only file that talks to MediaPipe) |
| `lib/hand_depth.py` | Palm size -> z, with calibration |
| `lib/filters.py` | One Euro filter, hand speed |
| `lib/gestures.py` | Pinch -> gripper, left-hand jog gestures |
| `lib/zoom.py` | Zoom window: scaled motion around an anchor, edge panning |
| `lib/pinch_lock.py` | Holds xyz while the hand changes shape for a pinch |
| `lib/overlay.py` | Everything drawn on the camera image |
| `lib/joint_ramp.py` | Joint speed / acceleration ramp (`SPEED_SCALE`, `ACC_SCALE`) |
| `lib/wrist_jog.py` | J4 / J5 / J6 jog and wrist home |
| `lib/numeric.py` | `clamp`, `step_towards` |

The nodes only do ROS; the `lib/` modules are plain Python, tested without ROS or a camera:

```bash
cd /ws/src/teleop_pkg && python3 -m pytest test
```

Other packages: `estun_mini` (bringup, MoveIt config, description), `estun_description`, `estun_ros2`
(ESTUN driver and messages, branch `V1.0.0.17`).
