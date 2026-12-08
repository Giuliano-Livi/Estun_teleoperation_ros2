"""Common part of the teleoperation nodes: desired velocity -> safe TwistStamped for MoveIt Servo.

Subclasses implement desired_velocity(position), the velocity (m/s, base_link) the operator asks
for, and optionally desired_angular(position), the tool angular velocity (rad/s, base_link;
default zero = the tool orientation is held). This class owns everything between those requests
and MoveIt Servo, the same output interface as cartesian_ramp (TwistStamped in base_link on
/servo_node/delta_twist_cmds). Linear and angular go in the SAME twist, so all joints move together.

The linear velocity is the velocity of the WRIST (the point on the J5 axis, link_5 origin): the
tool rotates about the wrist and the TCP simply swings, so a rotation never makes the arm (J1-J3)
move and the wrist does not drift towards a singularity. Servo moves tool0, so the linear part
sent is v + w x (tool0 - wrist). The point that follows the hand (/hand/follow_mm) is the wrist +
the wrist-TCP distance straight down: the TCP while the tool points down, fixed while it turns.
Singularities are left to MoveIt Servo: it slows down and halts near them, and lets through only
motion that leaves them. So a singularity halt does not stop us: we keep sending the hand command.

    - speed above speed_cap_mps (0.1 m/s) / angular_cap_rps     -> scaled down
    - no fresh tool0 position from TF                            -> stop
    - MoveIt Servo reports a collision or joint-limit halt       -> stop
      (a singularity halt is not a stop here: Servo itself blocks motion into it)
    - TCP outside the Estun safety region (safety_region.py), or the point lookahead_mm
      ahead in the commanded direction outside it               -> stop
    - tool0 outside the optional box, moving outwards            -> that axis is zeroed
    - acceleration limits, so a request never gives a velocity step
MoveIt Servo itself also stops 0.1 s after the last command.

Common parameters (metres, seconds, base_link frame):
    max_accel_mps2   0.5        acceleration / deceleration limit
    max_ang_accel_rps2 2.0      angular acceleration / deceleration limit
    rate_hz          50.0       publication rate (must exceed 10 Hz)
    stale_s          0.5        age of an operator input that counts as lost
    use_region       true       enforce safety_region.py on the TCP
    tcp_offset_m     0.09       flange -> TCP distance along the tool z axis (ESTUN tool 90 mm)
    base_offset_m    [0,0,0]    position of the Estun base frame in base_link (check on the robot!)
    lookahead_mm     20.0       how far ahead in the commanded direction the region is checked
    home_mm          Estun pose_home; outside the region only motion towards it is allowed
    enforce_box      false      optional extra axis-aligned box on tool0 [box_min, box_max]
    auto_start_servo true       call /servo_node/start_servo until it succeeds
"""

import math

from geometry_msgs.msg import Point, TwistStamped
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Int8, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from estun_hand_teleop import safety_region

MAX_SPEED_MPS = 0.1     # default cap = real robot, whatever a node asks for
MAX_ANGULAR_RPS = 1.0   # default cap of the tool angular velocity = real robot
SIM_SPEED_MPS = 1.0     # highest speed_cap_mps accepted (simulation only)
SIM_ANGULAR_RPS = 3.0   # highest angular_cap_rps accepted (simulation only)
# moveit_servo::StatusCode in Humble.
HALT_REASONS = {4: "collision", 5: "joint limit"}     # Servo status codes that stop us
SINGULARITY_HALT = 2                                  # left to Servo, see the top of the file


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def quat_x(q):
    """x axis of a frame from its rotation quaternion (1st column of the matrix)."""
    return (1.0 - 2.0 * (q.y * q.y + q.z * q.z), 2.0 * (q.x * q.y + q.w * q.z),
            2.0 * (q.x * q.z - q.w * q.y))


def quat_axes(q):
    """(y axis, z axis) of a frame from its rotation quaternion (2nd, 3rd column of the matrix)."""
    y_axis = (2.0 * (q.x * q.y - q.w * q.z), 1.0 - 2.0 * (q.x * q.x + q.z * q.z),
              2.0 * (q.y * q.z + q.w * q.x))
    z_axis = (2.0 * (q.x * q.z + q.w * q.y), 2.0 * (q.y * q.z - q.w * q.x),
              1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    return y_axis, z_axis


class ServoBridge(Node):
    BASE_FRAME = "base_link"
    TOOL_FRAME = "tool0"
    WRIST_FRAME = "link_5"      # its y axis is the J5 axis
    FOREARM_FRAME = "link_4"    # parent of J5: J5 = rotation link_4 -> link_5 about y
    SHOULDER_FRAME = "link_2"   # origin on the J2 axis
    ELBOW_FRAME = "link_3"      # origin on the J3 axis, x axis = forearm = J4 axis

    def __init__(self, name):
        super().__init__(name)
        self.max_accel = self.declare_parameter("max_accel_mps2", 0.5).value
        self.max_ang_accel = self.declare_parameter("max_ang_accel_rps2", 2.0).value
        rate = self.declare_parameter("rate_hz", 50.0).value
        self.stale_s = self.declare_parameter("stale_s", 0.5).value
        self.use_region = self.declare_parameter("use_region", True).value
        self.tcp_offset = self.declare_parameter("tcp_offset_m", 0.09).value
        self.base_offset = self.declare_parameter("base_offset_m", [0.0, 0.0, 0.0]).value
        self.lookahead_mm = self.declare_parameter("lookahead_mm", 20.0).value
        self.home_mm = self.declare_parameter("home_mm", list(safety_region.HOME)).value
        self.enforce_box = self.declare_parameter("enforce_box", False).value
        self.box_min = self.declare_parameter("box_min", [0.05, -0.15, 0.10]).value
        self.box_max = self.declare_parameter("box_max", [0.30, 0.15, 0.40]).value
        self.auto_start = self.declare_parameter("auto_start_servo", True).value
        # Hard caps. Keep the defaults on the real robot; raise them only in simulation (sim:=true).
        self.speed_cap = self.declare_parameter("speed_cap_mps", MAX_SPEED_MPS).value
        self.angular_cap = self.declare_parameter("angular_cap_rps", MAX_ANGULAR_RPS).value
        if not (0.0 < self.speed_cap <= SIM_SPEED_MPS and 0.0 < self.angular_cap <= SIM_ANGULAR_RPS):
            raise ValueError(f"speed_cap_mps must be in (0, {SIM_SPEED_MPS}], "
                             f"angular_cap_rps in (0, {SIM_ANGULAR_RPS}]")
        if self.speed_cap > MAX_SPEED_MPS or self.angular_cap > MAX_ANGULAR_RPS:
            self.get_logger().warn(f"SIMULATION speed caps: {self.speed_cap} m/s, {self.angular_cap} rad/s "
                                   "- not for the real robot")
        if self.max_accel <= 0.0 or self.max_ang_accel <= 0.0 or rate <= 10.0 or self.stale_s <= 0.0:
            raise ValueError("max_accel_mps2, max_ang_accel_rps2 and stale_s must be positive, "
                             "rate_hz above 10")
        if any(len(v) != 3 for v in (self.box_min, self.box_max, self.base_offset, self.home_mm)):
            raise ValueError("box_min, box_max, base_offset_m, home_mm need 3 values")
        if self.lookahead_mm < 0.0 or not 0.0 <= self.tcp_offset < 0.5:
            raise ValueError("lookahead_mm must be >= 0 and tcp_offset_m in [0, 0.5)")

        self.clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.velocity = [0.0, 0.0, 0.0]         # TCP linear velocity sent (after the ramp)
        self.angular = [0.0, 0.0, 0.0]          # tool angular velocity sent (after the ramp)
        self.tcp_mm = None
        self.tool_z = None                      # tool z axis (flange -> TCP), unit vector, base_link
        self.tool_m = None                      # tool0 position, m, base_link
        self.wrist_axis = None                  # J5 axis, unit vector, base_link (None if no TF)
        self.wrist_m = None                     # point on the J5 axis (link_5 origin), m, base_link
        self.j5 = None                          # J5 angle, rad (0 = tool in line with the forearm)
        self.j4 = None                          # J4 angle, rad (rotation about the forearm)
        self.shoulder_m = self.elbow_m = None   # J2 / J3 points, m, base_link
        self.forearm_x = None                   # forearm (J4) axis, unit vector, base_link
        self.linear_target = [0.0, 0.0, 0.0]    # linear velocity about to be sent (for desired_angular)
        self.linear_scale = 1.0                 # set < 1 by desired_angular to slow the arm down
        self.follow_mm = None                   # point that follows the hand, mm, Estun frame
        self.halt = None
        self.servo_status = None
        self.zero_ticks = 0
        self.period = 1.0 / rate
        self.start_future = None
        self.servo_started = not self.auto_start
        self.blocked = ""

        self.commands = self.create_publisher(TwistStamped, "/servo_node/delta_twist_cmds", 1)
        self.create_subscription(Int8, "/servo_node/status", self.on_servo_status, 1)
        self.safety_pub = self.create_publisher(String, "/hand/safety", 10)
        self.tcp_pub = self.create_publisher(Point, "/hand/tcp_mm", 10)
        self.follow_pub = self.create_publisher(Point, "/hand/follow_mm", 10)
        self.start_client = self.create_client(Trigger, "/servo_node/start_servo")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(self.period, self.update, clock=self.clock)

    # ---- to be provided by the subclass ----
    def desired_velocity(self, position):
        """Velocity [vx, vy, vz] in m/s (base_link) the operator asks for, zeros = stand still.

        `position` is the tool0 position (m) from TF, or None. self.tcp_mm (the TCP) and
        self.follow_mm (see the top of the file), in mm in the Estun frame, are valid when position
        is not None. The velocity moves the wrist (and so the follow point).
        """
        raise NotImplementedError

    def desired_angular(self, position):
        """Tool angular velocity [wx, wy, wz] in rad/s (base_link), zeros = hold the orientation."""
        return [0.0, 0.0, 0.0]

    # ---- feedback ----
    def on_servo_status(self, message):
        if message.data == SINGULARITY_HALT and self.servo_status != SINGULARITY_HALT:
            self.get_logger().warn("MoveIt Servo at a singularity: only motion out of it is allowed")
        self.servo_status = message.data
        reason = HALT_REASONS.get(message.data)
        if reason and self.halt != reason:
            self.get_logger().warn(f"MoveIt Servo halted: {reason}")
        self.halt = reason

    def tool_position(self):
        try:
            transform = self.tf_buffer.lookup_transform(self.BASE_FRAME, self.TOOL_FRAME, Time())
        except TransformException:
            return None
        stamp = Time.from_msg(transform.header.stamp)
        if stamp.nanoseconds == 0 or self.get_clock().now() - stamp > Duration(seconds=0.25):
            return None
        point, q = transform.transform.translation, transform.transform.rotation
        position = (point.x, point.y, point.z)
        if not all(map(math.isfinite, position)):
            return None
        # TCP = tool0 + offset along the tool z axis (third column of the rotation matrix)
        _, self.tool_z = quat_axes(q)
        self.tcp_mm = tuple(1000.0 * (p + self.tcp_offset * a + o)
                            for p, a, o in zip(position, self.tool_z, self.base_offset))
        self.tool_m = position
        try:
            wrist = self.tf_buffer.lookup_transform(self.BASE_FRAME, self.WRIST_FRAME, Time())
        except TransformException:
            wrist = None
        if wrist is None:
            self.wrist_axis = self.wrist_m = None
            self.follow_mm = self.tcp_mm                # no wrist: follow the TCP (orientation held)
            return position
        self.j5 = self.joint5()
        self.j4 = self.joint4()
        self.arm_frames()
        w = wrist.transform.translation
        self.wrist_axis, _ = quat_axes(wrist.transform.rotation)
        self.wrist_m = (w.x, w.y, w.z)
        wrist_mm = tuple(1000.0 * (p + o) for p, o in zip(self.wrist_m, self.base_offset))
        reach = math.dist(self.tcp_mm, wrist_mm)       # wrist -> TCP, constant
        self.follow_mm = (wrist_mm[0], wrist_mm[1], wrist_mm[2] - reach)
        return position

    def arm_frames(self):
        """Shoulder, elbow and forearm axis from TF (None if missing): used to predict J5."""
        try:
            s = self.tf_buffer.lookup_transform(self.BASE_FRAME, self.SHOULDER_FRAME, Time())
            e = self.tf_buffer.lookup_transform(self.BASE_FRAME, self.ELBOW_FRAME, Time())
        except TransformException:
            self.shoulder_m = self.elbow_m = self.forearm_x = None
            return
        a, b = s.transform.translation, e.transform.translation
        self.shoulder_m, self.elbow_m = (a.x, a.y, a.z), (b.x, b.y, b.z)
        self.forearm_x = quat_x(e.transform.rotation)

    def joint4(self):
        """J4 from TF (link_3 -> link_4: offset + rotation about -x), or None."""
        try:
            t = self.tf_buffer.lookup_transform(self.ELBOW_FRAME, self.FOREARM_FRAME, Time())
        except TransformException:
            return None
        q = t.transform.rotation
        sign = 1.0 if q.w >= 0.0 else -1.0
        return -2.0 * math.atan2(sign * q.x, sign * q.w)

    def joint5(self):
        """J5 from TF (link_4 -> link_5 is a pure rotation about y), or None."""
        try:
            t = self.tf_buffer.lookup_transform(self.FOREARM_FRAME, self.WRIST_FRAME, Time())
        except TransformException:
            return None
        q = t.transform.rotation
        return 2.0 * math.atan2(q.y, q.w) if q.w >= 0.0 else 2.0 * math.atan2(-q.y, -q.w)

    def ensure_servo_started(self):
        if self.servo_started:
            return True
        if self.start_future is None:
            if self.start_client.service_is_ready():
                self.start_future = self.start_client.call_async(Trigger.Request())
        elif self.start_future.done():
            result = self.start_future.result()
            self.servo_started = bool(result and result.success)
            self.start_future = None
            if self.servo_started:
                self.get_logger().info("MoveIt Servo started")
        return self.servo_started

    # ---- limits ----
    def limited_velocity(self, desired, position):
        if self.halt or position is None:
            return [0.0, 0.0, 0.0]
        target = list(desired)
        speed = math.hypot(*target)
        if speed > self.speed_cap:
            target = [v * self.speed_cap / speed for v in target]
        if self.use_region and any(target):
            ok, reason = safety_region.check_move(
                target, self.tcp_mm, self.lookahead_mm, tuple(self.home_mm), self.tool_z)
            self.report_region("" if ok else reason)
            if not ok:
                return [0.0, 0.0, 0.0]
        elif self.use_region:
            self.report_region("")
        if self.enforce_box:
            for i in range(3):
                if (target[i] < 0.0 and position[i] <= self.box_min[i]) or \
                        (target[i] > 0.0 and position[i] >= self.box_max[i]):
                    target[i] = 0.0
        return target

    def limited_angular(self, desired, position):
        if self.halt or position is None:
            return [0.0, 0.0, 0.0]
        speed = math.hypot(*desired)
        if speed > self.angular_cap:
            return [w * self.angular_cap / speed for w in desired]
        return list(desired)

    def report_region(self, reason):
        """Publish /hand/safety only when the refusal reason changes ("" = allowed)."""
        if reason != self.blocked:
            self.blocked = reason
            self.safety_pub.publish(String(data=reason))
            if reason:
                self.get_logger().warn(f"Command refused: {reason}")

    def age_s(self, stamp):
        """Seconds since `stamp` (a steady-clock Time taken when the input arrived)."""
        return (self.clock.now() - stamp).nanoseconds / 1e9

    # ---- main loop ----
    def update(self):
        if not self.ensure_servo_started():
            return
        position = self.tool_position()
        if position is not None:
            self.tcp_pub.publish(Point(x=self.tcp_mm[0], y=self.tcp_mm[1], z=self.tcp_mm[2]))
            self.follow_pub.publish(Point(x=self.follow_mm[0], y=self.follow_mm[1], z=self.follow_mm[2]))
        target = self.limited_velocity(self.desired_velocity(position), position)
        self.linear_target, self.linear_scale = target, 1.0
        target_w = self.limited_angular(self.desired_angular(position), position)
        if self.linear_scale < 1.0:                   # desired_angular asked to slow the arm down
            target = [v * self.linear_scale for v in target]
            if math.hypot(*self.velocity) > math.hypot(*target):
                self.velocity = list(target)          # brake now, do not wait for the ramp
        # acceleration limit on the whole vector (per axis it would bend the direction while ramping)
        self.velocity = self.ramp(self.velocity, target, self.max_accel * self.period)
        self.angular = self.ramp(self.angular, target_w, self.max_ang_accel * self.period)
        if position is None or self.halt:
            self.velocity = [0.0, 0.0, 0.0]          # no feedback or Servo halt: stop at once
            self.angular = [0.0, 0.0, 0.0]
        moving = any(abs(v) > 1e-6 for v in self.velocity + self.angular)
        self.zero_ticks = 0 if moving else self.zero_ticks + 1
        if self.commands.get_subscription_count() == 0 or self.zero_ticks > 5:
            return                                    # idle: Servo stops by itself after 0.1 s
        self.publish(self.velocity, self.angular)

    @staticmethod
    def ramp(current, target, step):
        """Move `current` towards `target` by at most `step` (vector norm)."""
        delta = [t - c for t, c in zip(target, current)]
        size = math.hypot(*delta)
        if size > step:
            delta = [d * step / size for d in delta]
        return [c + d for c, d in zip(current, delta)]

    def publish(self, velocity, angular=(0.0, 0.0, 0.0)):
        """velocity = wanted wrist velocity; Servo moves tool0, so add its swing about the wrist."""
        linear = list(velocity)
        if any(angular) and self.wrist_m is not None and self.tool_m is not None:
            r = [t - w for t, w in zip(self.tool_m, self.wrist_m)]   # wrist -> tool0, m
            linear = [v + s for v, s in zip(velocity, cross(angular, r))]
        message = TwistStamped()
        message.header.frame_id = self.BASE_FRAME
        message.header.stamp = self.get_clock().now().to_msg()
        message.twist.linear.x, message.twist.linear.y, message.twist.linear.z = linear
        message.twist.angular.x, message.twist.angular.y, message.twist.angular.z = angular
        self.commands.publish(message)

    def stop(self):
        self.publish((0.0, 0.0, 0.0))
