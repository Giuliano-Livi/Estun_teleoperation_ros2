"""Common part of the teleoperation nodes: desired velocity -> safe TwistStamped for MoveIt Servo.

Subclasses implement desired_velocity(position), the velocity (m/s, base_link) the operator asks
for. This class owns everything between that request and MoveIt Servo, the same output interface
as cartesian_ramp (linear velocity in base_link on /servo_node/delta_twist_cmds, zero angular):

    - speed above MAX_SPEED_MPS (0.1 m/s)                       -> scaled down
    - no fresh tool0 position from TF                            -> stop
    - MoveIt Servo reports a halt (singularity, collision, limit) -> stop
    - TCP outside the Estun safety region (safety_region.py), or the point lookahead_mm
      ahead in the commanded direction outside it               -> stop
    - tool0 outside the optional box, moving outwards            -> that axis is zeroed
    - acceleration limit, so a request never gives a velocity step
MoveIt Servo itself also stops 0.1 s after the last command.

Common parameters (metres, seconds, base_link frame):
    max_accel_mps2   0.5        acceleration / deceleration limit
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

MAX_SPEED_MPS = 0.1     # hard cap for the real robot, whatever a node asks for (raise it for simulation)
# moveit_servo::StatusCode in Humble.
HALT_REASONS = {2: "singularity", 4: "collision", 5: "joint limit"}


class ServoBridge(Node):
    BASE_FRAME = "base_link"
    TOOL_FRAME = "tool0"

    def __init__(self, name):
        super().__init__(name)
        self.max_accel = self.declare_parameter("max_accel_mps2", 0.5).value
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
        if self.max_accel <= 0.0 or rate <= 10.0 or self.stale_s <= 0.0:
            raise ValueError("max_accel_mps2 and stale_s must be positive, rate_hz above 10")
        if any(len(v) != 3 for v in (self.box_min, self.box_max, self.base_offset, self.home_mm)):
            raise ValueError("box_min, box_max, base_offset_m, home_mm need 3 values")
        if self.lookahead_mm < 0.0 or not 0.0 <= self.tcp_offset < 0.5:
            raise ValueError("lookahead_mm must be >= 0 and tcp_offset_m in [0, 0.5)")

        self.clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.velocity = [0.0, 0.0, 0.0]
        self.tcp_mm = None
        self.halt = None
        self.zero_ticks = 0
        self.period = 1.0 / rate
        self.start_future = None
        self.servo_started = not self.auto_start
        self.blocked = ""

        self.commands = self.create_publisher(TwistStamped, "/servo_node/delta_twist_cmds", 1)
        self.create_subscription(Int8, "/servo_node/status", self.on_servo_status, 1)
        self.safety_pub = self.create_publisher(String, "/hand/safety", 10)
        self.tcp_pub = self.create_publisher(Point, "/hand/tcp_mm", 10)
        self.start_client = self.create_client(Trigger, "/servo_node/start_servo")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(self.period, self.update, clock=self.clock)

    # ---- to be provided by the subclass ----
    def desired_velocity(self, position):
        """Velocity [vx, vy, vz] in m/s (base_link) the operator asks for, zeros = stand still.

        `position` is the tool0 position (m) from TF, or None. self.tcp_mm is the TCP in mm in
        the Estun frame, valid when position is not None.
        """
        raise NotImplementedError

    # ---- feedback ----
    def on_servo_status(self, message):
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
        z_axis = (2.0 * (q.x * q.z + q.w * q.y), 2.0 * (q.y * q.z - q.w * q.x),
                  1.0 - 2.0 * (q.x * q.x + q.y * q.y))
        self.tcp_mm = tuple(1000.0 * (p + self.tcp_offset * a + o)
                            for p, a, o in zip(position, z_axis, self.base_offset))
        return position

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
        if speed > MAX_SPEED_MPS:
            target = [v * MAX_SPEED_MPS / speed for v in target]
        if self.use_region and any(target):
            ok, reason = safety_region.check_move(
                target, self.tcp_mm, self.lookahead_mm, tuple(self.home_mm))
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
        target = self.limited_velocity(self.desired_velocity(position), position)
        step = self.max_accel * self.period
        for i in range(3):
            delta = max(-step, min(step, target[i] - self.velocity[i]))
            self.velocity[i] += delta
        if position is None or self.halt:
            self.velocity = [0.0, 0.0, 0.0]          # no feedback or Servo halt: stop at once
        moving = any(abs(v) > 1e-6 for v in self.velocity)
        self.zero_ticks = 0 if moving else self.zero_ticks + 1
        if self.commands.get_subscription_count() == 0 or self.zero_ticks > 5:
            return                                    # idle: Servo stops by itself after 0.1 s
        self.publish(self.velocity)

    def publish(self, velocity):
        message = TwistStamped()
        message.header.frame_id = self.BASE_FRAME
        message.header.stamp = self.get_clock().now().to_msg()
        message.twist.linear.x, message.twist.linear.y, message.twist.linear.z = velocity
        self.commands.publish(message)

    def stop(self):
        self.publish((0.0, 0.0, 0.0))
