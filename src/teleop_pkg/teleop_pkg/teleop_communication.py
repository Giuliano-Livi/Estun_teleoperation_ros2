"""Command node: hand target -> safety checks -> IK -> joint commands for the ER4.

Works the same in simulation (fake hardware) and on the real robot:
    hand target (mm) -> safety box, dead band, step limit -> MoveIt /compute_ik (tool pointing down)
    -> wrist override (J4, J5 / J6 jog offsets) -> singularity / jump checks -> joint ramp (speed + acceleration
    limits) -> /forward_position_controller/commands at 250 Hz

Pure logic lives in lib/joint_ramp.py (speed / acceleration ramp) and lib/wrist_jog.py (J4 / J5 / J6).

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

from teleop_pkg.lib import topics
from teleop_pkg.lib.joint_ramp import JointRamp
from teleop_pkg.lib.numeric import clamp
from teleop_pkg.lib.workspace import WORKSPACE_MM
from teleop_pkg.lib.wrist_jog import WristJog

# --- Node settings ------------------------------------------------------------------------------

RATE_HZ = 250                      # command rate = controller rate: one new command per controller cycle
#                                    (at 100 Hz each command was held for 2 or 3 cycles: uneven steps)
BASE_FRAME = 'base_link'
TOOL_FRAME = 'tool0'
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

        self.wrist = WristJog(RATE_HZ)           # J4 / J5 / J6 from the left-hand gestures
        self.ramp = JointRamp(RATE_HZ)

        self.tf_buffer = Buffer()                # keeps the recent TF so lookups can be answered
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(PointStamped, topics.HAND_TARGET, self.on_hand_target, 1)
        self.create_subscription(Bool, topics.HAND_GRIPPER, self.on_gripper, 1)
        self.create_subscription(Bool, topics.HAND_TRACKING, self.on_tracking, 1)
        self.create_subscription(JointState, topics.JOINT_STATES, self.on_joint_states, 1)
        self.create_subscription(Float64, topics.J4_JOG, self.on_j4_jog, 1)
        self.create_subscription(Float64, topics.J5_JOG, self.on_j5_jog, 1)
        self.create_subscription(Float64, topics.J6_JOG, self.on_j6_jog, 1)
        self.create_subscription(Empty, topics.WRIST_HOME, self.on_wrist_home, 1)

        self.command_pub = self.create_publisher(Float64MultiArray, topics.JOINT_COMMANDS, 1)
        self.tcp_pub = self.create_publisher(PointStamped, topics.ROBOT_TCP, 1)

        self.ik_client = self.create_client(GetPositionIK, topics.COMPUTE_IK)
        self.gripper_client = self.create_client(SetDo, topics.SET_DO)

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

        old_wrist = self.wrist.command
        is_wrist_changed = self.update_wrist(base)
        if base is None or not (is_new_position or is_wrist_changed):
            return

        q = self.wrist.override(base)
        if not self.is_solution_safe(q):
            self.wrist.command = old_wrist                             # undo the wrist step too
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
        """Jog J4 and the J5 / J6 offsets with the fresh hand gestures (or go home); True if anything changed."""
        if self.q_base is not None:
            self.wrist.start_at(self.q_base[3])                  # startup J4 = wrist home
        was_homing = self.wrist.is_homing
        jogs = (self.jog(self.hand.j4_jog, self.hand.j4_jog_stamp),
                self.jog(self.hand.j5_jog, self.hand.j5_jog_stamp),
                self.jog(self.hand.j6_jog, self.hand.j6_jog_stamp))
        is_changed = self.wrist.update(base, jogs)
        if was_homing and not self.wrist.is_homing:
            self.get_logger().info("Wrist home reached")
        return is_changed

    def jog(self, direction: float, stamp: Time | None) -> float:
        """Jog direction (-1, 0, +1) if fresh, else 0 (camera node stopped: stop jogging)."""
        return clamp(direction, -1.0, 1.0) if self.is_fresh(stamp) else 0.0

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
        self.wrist.go_home()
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
        if not self.ramp.is_started and self.joints is not None:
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
        msg.header.frame_id = topics.MAP_FRAME_ID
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
