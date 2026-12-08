# estun_hand_teleop

Hand-gesture teleoperation of the ESTUN MINI through MoveIt Servo (ROS 2 Humble).
Ported from `Teleop_folder/HandJog/teleop_gestures`: same gestures, but the robot is driven with
`TwistStamped` on `/servo_node/delta_twist_cmds` (like `cartesian_ramp`) instead of the Estun TCP protocol.

```
webcam -> gesture_vision_node  --/hand/command (String)-->  gesture_twist_node
          (MediaPipe, venv)                                  (TF, limits)  --TwistStamped--> MoveIt Servo
```

| Node | Python | Job |
|---|---|---|
| `gesture_vision_node` | `/opt/handvenv` (numpy 2 + MediaPipe) | camera -> gesture -> command word, 30 Hz |
| `gesture_twist_node` | system | word -> velocity in `base_link`, acceleration limit, stale/box/halt checks |

## Run (simulation)

Terminal 1:
```bash
./scripts/run.sh
ws-build                        # first time / after C++ or setup.py changes
ros2 launch estun_mini_bringup bringup.launch.py use_fake_hardware:=true enable_servo:=true
```
Terminal 2 (`./scripts/run.sh` again):
```bash
ros2 launch estun_hand_teleop gesture_teleop.launch.py            # speed_mps:=0.03 by default
ros2 launch estun_hand_teleop gesture_teleop.launch.py video_file:=/ws/src/clip.mp4 show_window:=false
```
`video_file` is played at its own frame rate and loops (`loop_video:=false` to stop at the end).
No webcam needed to test the robot side:
```bash
ros2 run estun_hand_teleop gesture_twist_node
ros2 topic pub -r 20 /hand/command std_msgs/msg/String "{data: forward}"
```

Gestures (mirror view, right hand): index left/right = +Y/-Y, index up/down = +Z/-Z, thumb up/down = +X/-X.
Anything else, or no hand, stops. The left-hand words (J5, J6, gripper) are published but not used yet.

## Position mode

The hand position, not a gesture, sets the target (port of `HandJog/teleop_position`).

```
webcam -> position_vision_node --/hand/target_mm (Point, mm) + /hand/tracking (Bool)--> position_twist_node --> Servo
          wrist x/y in the work rectangle, palm size -> z, pinch -> /hand/gripper (not used yet)
```
```bash
ros2 launch estun_hand_teleop position_teleop.launch.py              # max_speed_mps:=0.03
ros2 launch estun_hand_teleop position_teleop.launch.py video_file:=/path/clip.mp4 show_window:=false
```
- **x, y:** wrist position inside the work rectangle drawn on the video (x 200..500, y -180..180 mm).
- **z:** palm width (index knuckle to pinky knuckle), linear in 1/width between two calibrated sizes. With the palm
  facing the camera, hold the hand at the nearest distance you want to use and press **N**, at the farthest and press
  **F** (saved in `~/.ros/estun_hand_z_calib.json`). Tilting the palm down does not change the width, so it does not
  move z. Palm turned sideways -> z is held. **Z** locks z, **R** resets the filters, **S** hides the skeleton.
- **Wrist pitch:** palm facing the camera = `pitch_facing_deg` (90 = tool horizontal, pointing away from the base);
  palm facing the floor = tool pointing down; in between, proportional (`/hand/tool_pitch_deg`). Measured from the
  palm shape (length / width), so it does not depend on the distance. Calibrate with N / F (palm facing) and **D**
  (palm facing the floor, fingers towards the camera). **W** locks the wrist. `wrist_control:=false` holds the
  orientation as before.
- **Follower:** one twist with both parts, so all joints move together:
  `v = gain_per_s * (target - follow point)` limited to `max_speed_mps`, 2 mm dead band, and
  `w = wrist_gain_per_s * (wanted pitch - current pitch)` about the J5 axis, limited to `max_wrist_speed_rps`.
  The follow point (`/hand/follow_mm`) is the wrist (J5 axis) + the wrist-TCP distance straight down: the TCP while
  the tool points down. So the hand moves the wrist, and the palm tilt turns the tool about the wrist; the TCP
  swings with it (its position is not held). Hand lost (`/hand/tracking` false or stale) -> the robot stops where
  it is; it does not go to the last target.
- **Singularities are left to MoveIt Servo.** Tilting from down towards horizontal brings J5 towards 0 (tool in line
  with the forearm, wrist singularity): Servo slows the whole twist down and stops before it (in simulation at about
  J5 = 0.25 rad), so position following also slows while the pitch target is beyond that point.
- The target passes the elbow-singularity limiter (`safety_region.limit_target`, shown as `LIMIT` on the video);
  the common safety layers above still apply.
- When a hand first appears the target jumps to the hand position and the robot goes there at up to
  `max_speed_mps` (0.03 m/s by default). Start with the hand near the centre of the rectangle.

Test without a hand: `ros2 topic pub -r 20 /hand/tracking std_msgs/msg/Bool "{data: true}"` plus
`ros2 topic pub -r 20 /hand/target_mm geometry_msgs/msg/Point "{x: 400.0, y: 0.0, z: 250.0}"` with
`ros2 run estun_hand_teleop position_twist_node`.

## Safety in this node
- stale command (0.5 s) -> stop · no fresh `tool0` TF -> stop · Servo halt (singularity, collision, joint
  limit) -> stop · 0.5 m/s^2 acceleration limit · max 0.1 m/s (hard cap in servo_bridge.MAX_SPEED_MPS; raise it for simulation).
- **Estun safety region** (`safety_region.py`, ported from HandJog, numbers in mm in the Estun base frame):
  ellipsoid + box, table floor, distance from the base axis, arm reach. Checked on the TCP, `lookahead_mm`
  (20) ahead in the commanded direction; a refused command stops the robot and the reason is published on
  `/hand/safety`. If the TCP is already outside, only motion towards `home_mm` is allowed.
- The TCP is `tool0` + `tcp_offset_m` (0.09, the 90 mm ESTUN tool) along the tool z axis, plus
  `base_offset_m`. It is published in mm on `/hand/tcp_mm`.

**Check on the real robot before trusting the region:** put the robot in a pose, read the TCP on the
pendant and compare with `ros2 topic echo /hand/tcp_mm`. They must agree (axes, origin and tool
offset). If not, adjust `base_offset_m`, `invert_axes` or `tcp_offset_m`. The region numbers come from
the manual, not from measurements ("Arm numbers NOT verified" in the original file).

In simulation the robot starts outside the region (TCP z = 180 mm), so only gestures towards home work
until it is inside; pass `use_region:=false` to ignore it while testing.
