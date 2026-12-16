"""Command node: hand target -> safety checks -> IK -> joint commands for the ER4.

Works the same in simulation (fake hardware) and on the real robot:
    hand target (mm) -> safety box, dead band, step limit -> MoveIt /compute_ik (tool pointing down)
    -> wrist override (J4, J5 / J6 jog offsets) -> singularity / jump checks -> joint ramp (speed + acceleration
    limits) -> /forward_position_controller/commands at 100 Hz

Subscribes /hand/target_mm, /hand/tracking, /hand/gripper, /hand/j4_jog, /hand/j5_jog, /hand/j6_jog,
           /hand/wrist_home, /joint_states, TF base_link -> tool0
Publishes  /forward_position_controller/commands, /hand/tcp_mm (robot dot in the target_assembler window)
Services   /compute_ik (MoveIt), /estun/set_do (gripper, real robot only)
"""
import math
from dataclasses import dataclass

import rclpy
from estun_msgs.srv import SetDo
from geometry_msgs.msg import PointStamped, PoseStamped
from moveit_msgs.srv import GetPositionIK
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, Float64, Float64MultiArray
from tf2_ros import Buffer, TransformException, TransformListener

from teleop_pkg.limits import WORKSPACE_MM

# --- Node settings ------------------------------------------------------------------------------

RATE_HZ = 250                      # command rate = controller rate: one new command per controller cycle
#                                    (at 100 Hz each command was held for 2 or 3 cycles: uneven steps)
BASE_FRAME = 'base_link'
TOOL_FRAME = 'tool0'
MAP_FRAME_ID = 'estun_world'       # frame name used by target_assembler for the mm points
JOINT_NAMES = [f'joint_{i}' for i in range(1, 7)]
TF_MAX_AGE_S = 0.25                # older tool0 TF = robot state unknown: do not move
TARGET_TIMEOUT = 0.5               # s, hand inputs older than this are ignored (hold)

# --- Cartesian motion ---------------------------------------------------------------------------

BOX = tuple((lo / 1000.0, hi / 1000.0)                 # m, x / y / z limits shared with target_assembler
            for lo, hi in (WORKSPACE_MM[axis] for axis in 'xyz'))
DEAD_BAND = 0.002                  # m, smaller target changes are hand jitter: no new IK
V_MAX = 5.0                        # m/s, set point speed once the hand is reached (5 = joint caps only)
V_APPROACH = 0.05                  # m/s, set point speed until the hand is reached
APPROACH_TOL = 0.01                # m, the approach is over when the set point is this close
REAPPROACH_JUMP_M = 0.05           # m, a bigger goal jump (e.g. leaving the zoom) is approached slowly;
#                                    above a fast hand move per frame

# --- IK and safety ------------------------------------------------------------------------------

IK_GROUP = 'estun_mini_manipulator'
IK_TIMEOUT_S = 0.005               # KDL answers in ~1 ms near the seed; no answer = hold
MAX_JOINT_STEP = 1.5               # rad, larger = IK flip (a real flip is close to pi)
J5_MIN = math.radians(5.0)         # wrist singularity margin

# --- Wrist gestures -----------------------------------------------------------------------------

W_MAX = 5.0                        # rad/s, max speed of J4 while going home
J4_LIMIT = math.radians(170.0)     # |J4| limit (joint limit 190 deg)
J5_LIMIT = math.radians(115.0)     # |J5| limit (URDF 120 deg)
J6_LIMIT = math.radians(350.0)     # |J6| limit (URDF 360 deg)
JOG_SPEED = 0.4                    # rad/s, J4 / J5 / J6 speed while a gesture is held (caps 0.57 / 0.61 / 0.71)
J4_JOG_SIGN = 1.0                  # flip to -1.0 if the J4 gestures turn the wrong way
J5_JOG_SIGN = 1.0                  # flip to -1.0 if the J5 gestures turn the wrong way
J6_JOG_SIGN = 1.0                  # flip to -1.0 if the J6 gestures turn the wrong way

# --- Joint ramp ---------------------------------------------------------------------------------

SPEED_SCALE = 1.0                  # 1.0 = current lab limits (5% of datasheet); 2.0 = twice as fast
ACC_SCALE = 1.0
JOINT_V_MAX = tuple(SPEED_SCALE * v for v in (0.42, 0.35, 0.45, 0.57, 0.61, 0.71))   # rad/s
JOINT_A_MAX = tuple(ACC_SCALE * a for a in (1.18, 0.75, 1.15, 4.53, 2.09, 2.70))     # rad/s^2
GOAL_PERIOD_START = 1.0 / 30.0     # s, first guess of the interval between goals (camera rate)
PERIOD_SMOOTH = 0.2                # smoothing of the measured interval between goals (1 = none)
PERIOD_LIMITS = (0.01, 0.1)        # s, the measured interval is kept inside this range

# --- Gripper ------------------------------------------------------------------------------------

GRIPPER_PORT = 29                  # digital output: True = open, False = closed

Point3 = tuple[float, float, float]


@dataclass
class HandInput:
    """Latest values received from target_assembler."""
    target_mm: Point3 | None = None
    target_stamp: Time | None = None
    is_tracking: bool = False             # right hand seen
    j4_jog: float = 0.0                   # -1, 0, +1 from the left-hand gesture
    j4_jog_stamp: Time | None = None
    j5_jog: float = 0.0
    j5_jog_stamp: Time | None = None
    j6_jog: float = 0.0
    j6_jog_stamp: Time | None = None
    is_gripper_closed: bool = False


@dataclass
class IkAnswer:
    """IK result for one Cartesian set point; joints is None when there is no solution."""
    joints: list[float] | None
    setpoint: Point3


# --- Helpers ------------------------------------------------------------------------------------

def clamp(value: float, low: float, high: float) -> float:
    """value limited to [low, high]."""
    return max(low, min(high, value))


def step_towards(current: float, target: float, max_step: float) -> float:
    """current moved towards target by at most max_step."""
    return current + clamp(target - current, -max_step, max_step)


def synced_velocities(q_from: list[float], q_to: list[float], duration_s: float) -> list[float]:
    """Velocities reaching q_to in duration_s, slowed by one common factor to respect JOINT_V_MAX.

    The common factor keeps the joints in sync, so the motion stays on a straight line in joint space.
    """
    velocities = [(to - frm) / duration_s for frm, to in zip(q_from, q_to)]
    scale = min([1.0] + [v_max / abs(v) for v, v_max in zip(velocities, JOINT_V_MAX) if abs(v) > 1e-9])
    return [scale * v for v in velocities]


def limited_joint_step(q: float, v_prev: float, q_goal: float, v_wanted: float, a_max: float,
                       dt: float) -> tuple[float, float]:
    """One cycle of one joint: braking, acceleration limit and exact landing. Returns (q, v)."""
    distance = q_goal - q
    # braking: never faster than what can still stop at the goal, v^2 = 2 a d
    v_stop = math.sqrt(2.0 * a_max * abs(distance))
    v = clamp(v_wanted, -v_stop, v_stop)
    v = v_prev + clamp(v - v_prev, -a_max * dt, a_max * dt)
    # land exactly on the goal if the acceleration limit allows it now (v_prev -> v_land) and next
    # cycle (v_land -> 0); otherwise the discrete ramp keeps oscillating around the goal
    v_land = distance / dt
    if abs(v_land) <= a_max * dt and abs(v_land - v_prev) <= a_max * dt:
        return q_goal, v_land
    return q + v * dt, v


# --- Joint ramp ---------------------------------------------------------------------------------

class JointRamp:
    """Interpolates the 30 Hz goals into 100 Hz commands with per-joint speed and acceleration limits."""

    def __init__(self):
        self.q_goal: list[float] | None = None    # where the ramp is heading
        self.q_sent: list[float] | None = None    # last command sent
        self.q_vel: list[float] | None = None     # rad/s of the last command
        self.steps_left = 0                       # cycles left to reach q_goal
        self.goal_period = GOAL_PERIOD_START      # measured interval between position goals, s
        self.last_goal_time_s: float | None = None

    def start_at(self, joints: list[float]) -> None:
        """Start from the measured joints, at rest."""
        self.q_sent = list(joints)
        self.q_vel = [0.0] * len(joints)

    def set_goal(self, q: list[float], is_new_position: bool, now_s: float) -> None:
        """New accepted joints: reach them over the time until the next goal is expected."""
        self.q_goal = list(q)
        if not is_new_position:
            self.steps_left = max(self.steps_left, 1)          # wrist only: keep the current ramp
            return
        if self.last_goal_time_s is not None:
            interval = clamp(now_s - self.last_goal_time_s, *PERIOD_LIMITS)
            self.goal_period = PERIOD_SMOOTH * interval + (1.0 - PERIOD_SMOOTH) * self.goal_period
        self.last_goal_time_s = now_s
        self.steps_left = max(1, round(self.goal_period * RATE_HZ))

    def step(self) -> list[float] | None:
        """Next command (rad), or None if no goal was accepted yet."""
        if self.q_goal is None or self.q_sent is None or self.q_vel is None:
            return None
        dt = 1.0 / RATE_HZ
        v_wanted = synced_velocities(self.q_sent, self.q_goal, max(self.steps_left, 1) * dt)
        steps = [limited_joint_step(q, v_prev, q_goal, v, a_max, dt)
                 for q, v_prev, q_goal, v, a_max
                 in zip(self.q_sent, self.q_vel, self.q_goal, v_wanted, JOINT_A_MAX)]
        self.q_sent = [q for q, _ in steps]
        self.q_vel = [v for _, v in steps]
        self.steps_left = max(self.steps_left - 1, 0)
        return self.q_sent


# --- Node ---------------------------------------------------------------------------------------

class TeleopCommunication(Node):

    def __init__(self):
        super().__init__('teleop_communication')

        self.hand = HandInput()

        # robot state
        self.joints: list[float] | None = None
        self.tcp_pos: Point3 | None = None       # m, tool0 in base_link
        self.tcp_rot = None                      # quaternion of tool0
        self.tcp_stamp: Time | None = None

        # Cartesian set point and IK
        self.hold_rot = None                     # tool orientation frozen at startup (tool down)
        self.command: Point3 | None = None       # last accepted Cartesian set point, m
        self.is_ik_pending = False
        self.ik_answer: IkAnswer | None = None
        self.q_base: list[float] | None = None   # last accepted IK solution with the tool pointing down
        self.approached = False                  # False = moving towards the hand: slow (V_APPROACH)

        # wrist commands (rate limited)
        self.j4_cmd: float | None = None         # rad
        self.j5_offset = 0.0                     # rad, added to the IK J5 (jogged by the gestures)
        self.j6_offset = 0.0                     # rad, added to the IK J6
        self.j4_home: float | None = None        # rad, startup J4 (wrist home)
        self.is_homing = False                   # True = wrist going home, hand wrist inputs ignored

        self.ramp = JointRamp()

        self.tf_buffer = Buffer()                # keeps the recent TF so lookups can be answered
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(PointStamped, '/hand/target_mm', self.on_hand_target, 1)
        self.create_subscription(Bool, '/hand/gripper', self.on_gripper, 1)
        self.create_subscription(Bool, '/hand/tracking', self.on_tracking, 1)
        self.create_subscription(JointState, '/joint_states', self.on_joint_states, 1)
        self.create_subscription(Float64, '/hand/j4_jog', self.on_j4_jog, 1)
        self.create_subscription(Float64, '/hand/j5_jog', self.on_j5_jog, 1)
        self.create_subscription(Float64, '/hand/j6_jog', self.on_j6_jog, 1)
        self.create_subscription(Empty, '/hand/wrist_home', self.on_wrist_home, 1)

        self.command_pub = self.create_publisher(Float64MultiArray, '/forward_position_controller/commands', 1)
        self.tcp_pub = self.create_publisher(PointStamped, '/hand/tcp_mm', 1)

        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        self.gripper_client = self.create_client(SetDo, '/estun/set_do')

        self.timer = self.create_timer(1.0 / RATE_HZ, self.update)

    # --- Main loop ------------------------------------------------------------------------------

    def update(self) -> None:
        """One control cycle: accept safe goals, stream the ramp, ask the IK for the next set point."""
        if not self.read_tool_pose():
            self.get_logger().warn("Waiting for tool0 TF", throttle_duration_sec=1.0)
            return
        self.publish_tcp()
        if self.hold_rot is None:
            self.start_from_current_pose()
        if self.joints is None or self.command_pub.get_subscription_count() == 0:
            self.get_logger().warn("Waiting for joint states or forward_position_controller",
                                   throttle_duration_sec=1.0)
            return
        if self.q_base is None:
            self.q_base = list(self.joints)      # startup joints (tool down) = first base solution

        self.accept_new_goal()
        self.stream_command()

        setpoint = self.next_setpoint()
        if setpoint is not None:
            self.request_ik(setpoint)

    def start_from_current_pose(self) -> None:
        """Freeze the startup orientation and start the set point where the robot is."""
        self.hold_rot = self.tcp_rot
        self.command = self.tcp_pos
        self.get_logger().info(f"Holding orientation from startup, start at {self.tcp_pos}")

    # --- Goal acceptance ------------------------------------------------------------------------

    def accept_new_goal(self) -> None:
        """Combine the latest IK answer and the wrist commands into a new ramp goal, if safe."""
        base, command, is_new_position = self.q_base, self.command, False
        answer, self.ik_answer = self.ik_answer, None
        if answer is not None:
            if answer.joints is None:
                self.get_logger().warn("No IK solution: holding position", throttle_duration_sec=1.0)
            else:
                base, command, is_new_position = answer.joints, answer.setpoint, True

        old_wrist = (self.j4_cmd, self.j5_offset, self.j6_offset)
        is_wrist_changed = self.update_wrist(base)
        if base is None or not (is_new_position or is_wrist_changed):
            return

        q = self.wrist_override(base)
        if not self.is_solution_safe(q):
            self.j4_cmd, self.j5_offset, self.j6_offset = old_wrist   # undo the wrist step too
            self.get_logger().warn("Near a singularity or joint jump: holding position",
                                   throttle_duration_sec=1.0)
            return
        self.ramp.set_goal(q, is_new_position, self.now_s())
        self.q_base, self.command = base, command

    def is_solution_safe(self, q_new: list[float]) -> bool:
        """True if q_new has no IK flip and does not move into the wrist singularity."""
        if self.joints is None:
            return False
        if max(abs(new - now) for new, now in zip(q_new, self.joints)) > MAX_JOINT_STEP:
            return False
        j5_now, j5_new = abs(self.joints[4]), abs(q_new[4])
        is_moving_into_singularity = j5_new < J5_MIN and j5_new <= j5_now   # moving away is allowed
        return not is_moving_into_singularity

    # --- Wrist (left hand: J4 / J5 / J6 jogged by gestures) ------------------------------------

    def update_wrist(self, base: list[float] | None) -> bool:
        """Jog j4_cmd and the J5 / J6 offsets with the hand gestures; True if anything changed."""
        max_step = W_MAX / RATE_HZ
        is_changed = False
        if self.j4_cmd is None and self.q_base is not None:
            self.j4_cmd = self.q_base[3]                         # start from the current J4
            self.j4_home = self.j4_cmd                           # startup J4 = wrist home
        if self.is_homing:
            return self.step_home(max_step)

        # J4: absolute command, jogged while the gesture is held and fresh, else hold
        if self.j4_cmd is not None:
            new_j4 = self.jogged_offset(self.j4_cmd, 0.0, J4_JOG_SIGN * self.jog(
                self.hand.j4_jog, self.hand.j4_jog_stamp), J4_LIMIT)
            is_changed |= new_j4 != self.j4_cmd
            self.j4_cmd = new_j4

        # J5 / J6: jog while the gesture is held and fresh, else hold
        if base is not None:
            new_j5 = self.jogged_offset(self.j5_offset, base[4], J5_JOG_SIGN * self.jog(
                self.hand.j5_jog, self.hand.j5_jog_stamp), J5_LIMIT)
            new_j6 = self.jogged_offset(self.j6_offset, base[5], J6_JOG_SIGN * self.jog(
                self.hand.j6_jog, self.hand.j6_jog_stamp), J6_LIMIT)
            is_changed |= new_j5 != self.j5_offset or new_j6 != self.j6_offset
            self.j5_offset, self.j6_offset = new_j5, new_j6
        return is_changed

    def step_home(self, max_step: float) -> bool:
        """One cycle of the wrist home: J4 to the startup J4, J5 / J6 offsets to 0 (IK tool down).

        J4 at the J4 command speed, J5 / J6 at JOG_SPEED; the joint ramp limits all of them further.
        """
        jog_step = JOG_SPEED / RATE_HZ
        old = (self.j4_cmd, self.j5_offset, self.j6_offset)
        if self.j4_cmd is not None and self.j4_home is not None:
            self.j4_cmd = step_towards(self.j4_cmd, self.j4_home, max_step)
        self.j5_offset = step_towards(self.j5_offset, 0.0, jog_step)
        self.j6_offset = step_towards(self.j6_offset, 0.0, jog_step)
        if (self.j4_cmd, self.j5_offset, self.j6_offset) == (self.j4_home, 0.0, 0.0):
            self.is_homing = False
            self.get_logger().info("Wrist home reached")
        return (self.j4_cmd, self.j5_offset, self.j6_offset) != old

    def jog(self, direction: float, stamp: Time | None) -> float:
        """Jog direction (-1, 0, +1) if fresh, else 0 (camera node stopped: stop jogging)."""
        return clamp(direction, -1.0, 1.0) if self.is_fresh(stamp) else 0.0

    @staticmethod
    def jogged_offset(offset: float, base_joint: float, direction: float, limit: float) -> float:
        """offset moved one cycle at JOG_SPEED, kept so that base_joint + offset stays in +-limit.

        Clamping the offset (not only the joint) avoids wind-up: reversing acts at once at a limit.
        """
        joint = clamp(base_joint + offset + direction * JOG_SPEED / RATE_HZ, -limit, limit)
        return joint - base_joint

    def wrist_override(self, q_base: list[float]) -> list[float]:
        """Tool-down IK solution -> joints sent: J4 = commanded J4, J5 / J6 = IK value + jog offset.

        J1-J3 (wrist position) are kept, so the tool turns about the wrist.
        """
        q = list(q_base)
        if self.j4_cmd is not None:
            q[3] = self.j4_cmd
        q[4] = clamp(q_base[4] + self.j5_offset, -J5_LIMIT, J5_LIMIT)
        q[5] = clamp(q_base[5] + self.j6_offset, -J6_LIMIT, J6_LIMIT)
        return q

    # --- Cartesian set point --------------------------------------------------------------------

    def next_setpoint(self) -> Point3 | None:
        """Next Cartesian set point (m) towards the hand target, or None to hold."""
        target_mm = self.hand.target_mm
        is_target_fresh = target_mm is not None and self.is_fresh(self.hand.target_stamp)
        if not is_target_fresh and self.approached:
            self.approached = False                    # hand gone: the next move is slow again
            self.get_logger().info("Hand target lost: next approach at V_APPROACH")
        if target_mm is None or not is_target_fresh or not self.hand.is_tracking or self.command is None:
            return None

        goal = tuple(clamp(v / 1000.0, lo, hi) for v, (lo, hi) in zip(target_mm, BOX))
        distance = math.dist(goal, self.command)
        self.update_approach(distance)
        if distance < DEAD_BAND:
            return None

        speed = V_MAX if self.approached else min(V_MAX, V_APPROACH)
        fraction = min(1.0, speed / RATE_HZ / distance)      # 1.0 = goal close enough to reach now
        x, y, z = (c + fraction * (g - c) for c, g in zip(self.command, goal))
        return x, y, z

    def update_approach(self, distance: float) -> None:
        """Slow approach after a big jump; full speed once the set point has caught up with the hand."""
        if self.approached and distance > REAPPROACH_JUMP_M:
            self.approached = False
            self.get_logger().info(f"Target jumped {distance * 1000:.0f} mm: approaching at V_APPROACH")
        if not self.approached and distance < APPROACH_TOL:
            self.approached = True
            self.get_logger().info("Hand reached: full speed (V_MAX)")

    # --- IK service -----------------------------------------------------------------------------

    def request_ik(self, setpoint: Point3) -> None:
        """Ask MoveIt for the joints putting tool0 at setpoint with the startup orientation."""
        if self.is_ik_pending or not self.ik_client.service_is_ready():
            return
        request = GetPositionIK.Request()
        request.ik_request.group_name = IK_GROUP
        request.ik_request.ik_link_name = TOOL_FRAME
        # seed = last tool-down solution: the measured J4 / J5 include the wrist override
        seed = self.q_base if self.q_base is not None else self.joints
        request.ik_request.robot_state.joint_state.name = JOINT_NAMES
        request.ik_request.robot_state.joint_state.position = list(seed or [])
        pose = PoseStamped()
        pose.header.frame_id = BASE_FRAME
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = setpoint
        pose.pose.orientation = self.hold_rot
        request.ik_request.pose_stamped = pose
        request.ik_request.timeout = Duration(seconds=IK_TIMEOUT_S).to_msg()
        request.ik_request.avoid_collisions = False

        self.is_ik_pending = True
        self.ik_client.call_async(request).add_done_callback(
            lambda future: self.on_ik_answer(future, setpoint))

    def on_ik_answer(self, future, setpoint: Point3) -> None:
        """Store the IK result; accept_new_goal() uses it on the next cycle."""
        self.is_ik_pending = False
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warn(f"IK call failed: {error}", throttle_duration_sec=1.0)
            return
        if response.error_code.val != response.error_code.SUCCESS:
            self.ik_answer = IkAnswer(None, setpoint)
            return
        solution = dict(zip(response.solution.joint_state.name, response.solution.joint_state.position))
        if not all(name in solution for name in JOINT_NAMES):
            self.ik_answer = IkAnswer(None, setpoint)
            return
        self.ik_answer = IkAnswer([solution[name] for name in JOINT_NAMES], setpoint)

    # --- Robot state ----------------------------------------------------------------------------

    def read_tool_pose(self) -> bool:
        """Update tcp_pos / tcp_rot from TF base_link -> tool0; True if valid and fresh."""
        self.tcp_pos = None
        try:
            transform = self.tf_buffer.lookup_transform(BASE_FRAME, TOOL_FRAME, Time())
        except TransformException:
            return False
        stamp = Time.from_msg(transform.header.stamp)
        if stamp.nanoseconds == 0 or self.get_clock().now() - stamp > Duration(seconds=TF_MAX_AGE_S):
            return False
        t = transform.transform.translation
        position = (t.x, t.y, t.z)
        if not all(map(math.isfinite, position)):
            return False
        self.tcp_pos = position
        self.tcp_rot = transform.transform.rotation
        self.tcp_stamp = stamp
        return True

    def on_joint_states(self, msg: JointState) -> None:
        """Measured joints in JOINT_NAMES order (the message order is not guaranteed)."""
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions for name in JOINT_NAMES):
            self.joints = [positions[name] for name in JOINT_NAMES]

    # --- Hand inputs ----------------------------------------------------------------------------

    def on_hand_target(self, msg: PointStamped) -> None:
        self.hand.target_mm = (msg.point.x, msg.point.y, msg.point.z)
        self.hand.target_stamp = Time.from_msg(msg.header.stamp)

    def on_tracking(self, msg: Bool) -> None:
        self.hand.is_tracking = msg.data

    def on_j4_jog(self, msg: Float64) -> None:
        self.hand.j4_jog = msg.data
        self.hand.j4_jog_stamp = self.get_clock().now()

    def on_j5_jog(self, msg: Float64) -> None:
        self.hand.j5_jog = msg.data
        self.hand.j5_jog_stamp = self.get_clock().now()

    def on_j6_jog(self, msg: Float64) -> None:
        self.hand.j6_jog = msg.data
        self.hand.j6_jog_stamp = self.get_clock().now()

    def on_wrist_home(self, _msg: Empty) -> None:
        """Key T in target_assembler: bring J4 / J5 / J6 back to the startup pose."""
        self.is_homing = True
        self.get_logger().info("Wrist home: J4 to startup, J5 / J6 offsets to 0")

    def is_fresh(self, stamp: Time | None) -> bool:
        """True if stamp is newer than TARGET_TIMEOUT."""
        return stamp is not None and self.get_clock().now() - stamp <= Duration(seconds=TARGET_TIMEOUT)

    def now_s(self) -> float:
        """ROS time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    # --- Gripper --------------------------------------------------------------------------------

    def on_gripper(self, msg: Bool) -> None:
        """Send the gripper command on changes only (real robot); in simulation just log it."""
        if msg.data == self.hand.is_gripper_closed:
            return
        self.hand.is_gripper_closed = msg.data
        if not self.gripper_client.service_is_ready():
            self.get_logger().info(f"Gripper {'CLOSE' if msg.data else 'OPEN'}")
            return
        request = SetDo.Request()
        request.port = GRIPPER_PORT
        request.value = not msg.data                        # output True = open
        self.gripper_client.call_async(request).add_done_callback(self.on_gripper_answer)

    def on_gripper_answer(self, future) -> None:
        """Log a failed or refused gripper command."""
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warn(f"Gripper call failed: {error}")
            return
        if not response.success:
            self.get_logger().warn(f"Gripper command refused: {response.message}")

    # --- Publishing -----------------------------------------------------------------------------

    def stream_command(self) -> None:
        """One ramp step towards the goal, published every cycle (also when holding)."""
        if self.ramp.q_sent is None and self.joints is not None:
            self.ramp.start_at(self.joints)
        q = self.ramp.step()
        if q is not None:
            self.publish_joint_command(q)

    def publish_joint_command(self, q: list[float]) -> None:
        """Send 6 joint positions (rad, joint_1..joint_6) to forward_position_controller."""
        msg = Float64MultiArray()
        msg.data = [float(v) for v in q]
        self.command_pub.publish(msg)

    def publish_tcp(self) -> None:
        """Robot tool position in mm, for the target_assembler window."""
        if self.tcp_pos is None or self.tcp_stamp is None:
            return
        msg = PointStamped()
        msg.header.stamp = self.tcp_stamp.to_msg()
        msg.header.frame_id = MAP_FRAME_ID
        msg.point.x, msg.point.y, msg.point.z = (v * 1000.0 for v in self.tcp_pos)
        self.tcp_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TeleopCommunication()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
