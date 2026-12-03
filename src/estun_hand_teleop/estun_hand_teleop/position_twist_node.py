"""/hand/target_mm (target TCP position) -> TwistStamped for MoveIt Servo.

Closes a proportional loop on the real TCP: v = gain * (target - tcp), limited to max_speed_mps.
The TCP comes from TF (tool0 + tcp_offset_m), both in the Estun frame, in mm. Every safety layer
(stale, TF, Servo halt, Estun region, acceleration limit) is in servo_bridge.ServoBridge.
The robot only follows while /hand/tracking is True and the target is fresh; with the hand lost it
stops where it is.

Parameters (besides the ServoBridge ones):
    gain_per_s      3.0     velocity per metre of error (1/s)
    max_speed_mps   0.03    speed limit while following (max 0.1)
    deadband_mm     2.0     errors below this are ignored (no chatter around the target)
"""

import math

import rclpy
from geometry_msgs.msg import Point
from std_msgs.msg import Bool

from estun_hand_teleop.servo_bridge import MAX_SPEED_MPS, ServoBridge


class PositionTwist(ServoBridge):
    def __init__(self):
        super().__init__("position_twist")
        self.gain = self.declare_parameter("gain_per_s", 3.0).value
        self.max_speed = self.declare_parameter("max_speed_mps", 0.03).value
        self.deadband_mm = self.declare_parameter("deadband_mm", 2.0).value
        if self.gain <= 0.0 or self.deadband_mm < 0.0:
            raise ValueError("gain_per_s must be positive and deadband_mm >= 0")
        if not 0.0 < self.max_speed <= MAX_SPEED_MPS:
            raise ValueError(f"max_speed_mps must be in (0, {MAX_SPEED_MPS}] m/s")
        self.target, self.target_time = None, self.clock.now()
        self.tracking, self.tracking_time = False, self.clock.now()
        self.create_subscription(Point, "/hand/target_mm", self.on_target, 10)
        self.create_subscription(Bool, "/hand/tracking", self.on_tracking, 10)
        self.get_logger().info(f"Waiting for /hand/target_mm; max speed {self.max_speed} m/s")

    def on_target(self, message):
        self.target, self.target_time = (message.x, message.y, message.z), self.clock.now()

    def on_tracking(self, message):
        self.tracking, self.tracking_time = message.data, self.clock.now()

    def desired_velocity(self, position):
        stop = [0.0, 0.0, 0.0]
        if (self.target is None or not self.tracking or self.tcp_mm is None
                or self.age_s(self.target_time) > self.stale_s
                or self.age_s(self.tracking_time) > self.stale_s):
            return stop
        error = [(t - p) / 1000.0 for t, p in zip(self.target, self.tcp_mm)]   # m
        distance = math.hypot(*error)
        if distance * 1000.0 < self.deadband_mm:
            return stop
        speed = min(self.gain * distance, self.max_speed)
        return [e / distance * speed for e in error]


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PositionTwist()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except ValueError as error:
        rclpy.logging.get_logger("position_twist").error(str(error))
        return 1
    finally:
        if node is not None:
            if rclpy.ok():
                node.stop()
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
