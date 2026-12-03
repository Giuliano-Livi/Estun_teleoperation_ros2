"""/hand/command (command word) -> TwistStamped for MoveIt Servo.

The word -> constant velocity mapping of the gesture teleoperation; every safety layer
(stale, TF, Servo halt, Estun region, acceleration limit) is in servo_bridge.ServoBridge.

Parameters (besides the ServoBridge ones):
    speed_mps        0.03       speed while a direction is commanded (max 0.1)
    invert_axes      [F,F,F]    flip x, y, z if a gesture moves the wrong way
"""

import rclpy
from std_msgs.msg import String

from estun_hand_teleop.servo_bridge import MAX_SPEED_MPS, ServoBridge

# Command word -> unit direction in base_link (same convention as the Estun gesture jog).
DIRECTIONS = {
    "forward": (1.0, 0.0, 0.0), "backward": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0), "right": (0.0, -1.0, 0.0),
    "up": (0.0, 0.0, 1.0), "down": (0.0, 0.0, -1.0),
}


class GestureTwist(ServoBridge):
    def __init__(self):
        super().__init__("gesture_twist")
        self.speed = self.declare_parameter("speed_mps", 0.03).value
        invert = self.declare_parameter("invert_axes", [False, False, False]).value
        if not 0.0 < self.speed <= MAX_SPEED_MPS:
            raise ValueError(f"speed_mps must be in (0, {MAX_SPEED_MPS}] m/s")
        if len(invert) != 3:
            raise ValueError("invert_axes needs three values")
        self.signs = [-1.0 if flip else 1.0 for flip in invert]
        self.word, self.word_time = "stop", self.clock.now()
        self.create_subscription(String, "/hand/command", self.on_command, 10)
        self.get_logger().info(f"Waiting for /hand/command; speed {self.speed} m/s")

    def on_command(self, message):
        self.word, self.word_time = message.data, self.clock.now()

    def desired_velocity(self, position):
        direction = DIRECTIONS.get(self.word)
        if direction is None or self.age_s(self.word_time) > self.stale_s:
            return [0.0, 0.0, 0.0]
        return [self.speed * sign * axis for sign, axis in zip(self.signs, direction)]


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GestureTwist()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except ValueError as error:
        rclpy.logging.get_logger("gesture_twist").error(str(error))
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
