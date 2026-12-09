"""Webcam + MediaPipe + gesture rules -> /hand/command (std_msgs/String).

Publishes one command word per camera frame: left right forward backward up down stop,
plus open close j5_up j5_down j6_cw j6_ccw (the last six are published but not used yet).
This node never talks to the robot; gesture_twist_node turns the words into velocities.

Runs with the MediaPipe virtualenv, NOT the system Python (see launch/gesture_teleop.launch.py):
    /opt/handvenv/bin/python -m estun_hand_teleop.gesture_vision_node

Parameters:
    camera_index  0            webcam index
    video_file    "none"       play this video instead of the webcam (offline test)
    loop_video    true         restart the video when it ends
    show_window   true         show the annotated video; Q / ESC quits
"""

import time

import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from estun_hand_teleop.gestures import Stabilizer, command_from_hands, draw_status
from estun_hand_teleop.hand_tracker import HandTracker, draw_hands


class GestureVisionNode(Node):
    def __init__(self):
        super().__init__("gesture_vision")
        camera = self.declare_parameter("camera_index", 0).value
        video_file = self.declare_parameter("video_file", "none").value
        video_file = "" if video_file in ("", "none") else video_file
        self.loop_video = self.declare_parameter("loop_video", True).value
        self.show_window = self.declare_parameter("show_window", True).value
        self.publisher = self.create_publisher(String, "/hand/command", 10)
        try:
            self.tracker = HandTracker(video_file or camera, max_hands=2)
        except SystemExit as error:
            raise RuntimeError(str(error)) from error
        # A video file is read as fast as possible: pace it to its frame rate, and loop it.
        self.video_fps = self.tracker.cap.get(cv2.CAP_PROP_FPS) if video_file else 0.0
        self.frame_started = time.monotonic()
        self.stabilizer = Stabilizer()
        self.last_word = None
        self.last_time = time.monotonic()
        self.get_logger().info("Gesture vision started (Q or ESC in the window to quit)")

    def step(self):
        """Process one camera frame. Returns False when the video ends or the user quits."""
        if self.video_fps > 0.0:
            time.sleep(max(0.0, 1.0 / self.video_fps - (time.monotonic() - self.frame_started)))
            self.frame_started = time.monotonic()
        frame, hands = self.tracker.read()
        if frame is None and self.video_fps > 0.0 and self.loop_video:
            self.tracker.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame, hands = self.tracker.read()
        if frame is None:
            self.get_logger().warn("No frame from the camera or video, stopping")
            return False
        now = time.monotonic()
        raw, info = command_from_hands(hands)
        word = self.stabilizer.update(raw, now)
        self.publisher.publish(String(data=word))
        if word != self.last_word:
            self.get_logger().info(f"command: {word}")
            self.last_word = word
        if self.show_window:
            draw_hands(frame, hands, {side: gesture or "" for side, gesture in info.items()})
            draw_status(frame, word, info, 1.0 / max(now - self.last_time, 1e-6))
            cv2.imshow("Hand teleop (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                return False
        self.last_time = now
        return True

    def close(self):
        # Last word is always "stop", so the twist node halts even if it misses the shutdown.
        self.publisher.publish(String(data="stop"))
        self.tracker.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = GestureVisionNode()
        while rclpy.ok() and node.step():
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        rclpy.logging.get_logger("gesture_vision").error(str(error))
        return 1
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
