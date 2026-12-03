"""Webcam + MediaPipe -> hand POSITION target for position teleoperation.

Port of HandJog/teleop_position/teleop_position3.py, with the TCP server replaced by topics:
    wrist position in the work rectangle  -> target x y (mm, Estun base frame)
    apparent palm size                    -> target z (mm), calibrated with keys N / F
    thumb-index pinch                     -> gripper (published, not used yet)

Publishes every camera frame:
    /hand/target_mm  geometry_msgs/Point  target x y z in mm, after the arm limit (elbow singularity)
    /hand/tracking   std_msgs/Bool        a hand is being tracked (False = the robot must not follow)
    /hand/gripper    std_msgs/Bool        True = pinch closed
Subscribes /hand/tcp_mm (published by position_twist_node) to draw the real robot on the video.

Runs with the MediaPipe virtualenv (see launch/position_teleop.launch.py).

Parameters: camera_index (0), video_file ("none"), loop_video (true), show_window (true)
Keys in the window: Q / ESC quit, R reset filters, S skeleton on/off,
                    N / F calibrate z near / far (palm facing the camera), Z lock / unlock z.
"""

import math
import time
from collections import deque

import cv2
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from std_msgs.msg import Bool

from estun_hand_teleop import hand_depth as hd
from estun_hand_teleop import hand_position as hp
from estun_hand_teleop.hand_tracker import HandTracker, draw_hands
from estun_hand_teleop.safety_region import limit_target

BLUE = (255, 140, 0)        # BGR


class PositionVisionNode(Node):
    def __init__(self):
        super().__init__("position_vision")
        camera = self.declare_parameter("camera_index", hp.CAMERA_INDEX).value
        video_file = self.declare_parameter("video_file", "none").value
        video_file = "" if video_file in ("", "none") else video_file
        self.loop_video = self.declare_parameter("loop_video", True).value
        self.show_window = self.declare_parameter("show_window", True).value
        self.show_skeleton = hp.SHOW_SKELETON
        self.target_pub = self.create_publisher(Point, "/hand/target_mm", 10)
        self.tracking_pub = self.create_publisher(Bool, "/hand/tracking", 10)
        self.gripper_pub = self.create_publisher(Bool, "/hand/gripper", 10)
        self.create_subscription(Point, "/hand/tcp_mm", self.on_tcp, 10)
        try:
            self.tracker = HandTracker(video_file or camera, max_hands=1)
        except SystemExit as error:
            raise RuntimeError(str(error)) from error
        # A video file is read as fast as possible: pace it to its frame rate, and loop it.
        self.video_fps = self.tracker.cap.get(cv2.CAP_PROP_FPS) if video_file else 0.0
        self.frame_started = time.monotonic()

        self.fx, self.fy = hp.OneEuro(), hp.OneEuro()
        self.depth = hd.DepthZ()
        self.gripper = hp.Gripper()
        self.speed = hd.HandSpeed3()
        home_x = (hp.WORK_X_MM[0] + hp.WORK_X_MM[1]) / 2
        home_y = (hp.WORK_Y_MM[0] + hp.WORK_Y_MM[1]) / 2
        home_z = min(max(230.7, hd.Z_MIN_MM), hd.Z_MAX_MM)      # pose_home z, inside the Z range
        self.pub_x, self.pub_y, self.pub_z, self.pub_closed = home_x, home_y, home_z, False
        self.z_started = False
        self.history = deque()
        self.t_seen, self.t_prev, self.t_moved = 0.0, time.monotonic(), 0.0
        self.robot_tcp = None          # (x, y, z, time) from /hand/tcp_mm
        self.get_logger().info(
            f"Z calibration: near {self.depth.near:.0f} px -> z{hd.Z_MIN_MM:.0f}, "
            f"far {self.depth.far:.0f} px -> z{hd.Z_MAX_MM:.0f}  (keys N / F to change)")

    def on_tcp(self, message):
        self.robot_tcp = (message.x, message.y, message.z, time.monotonic())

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
        h, w = frame.shape[:2]
        rect = hp.work_rect_px(w, h)
        hp.draw_work_rect(frame, rect)

        tracking, inside, ratio = False, True, None
        if hands:
            lm = hands[0].landmarks
            if now - self.t_seen > hp.LOST_RESET_S:
                self.fx.reset()
                self.fy.reset()
                self.depth.reset_filter()
                self.speed.reset()
            self.t_seen, tracking = now, True
            raw_px, raw_py = lm[hp.WRIST].x * w, lm[hp.WRIST].y * h
            px, py = self.fx(raw_px, now), self.fy(raw_py, now)
            x, y, inside = hp.px_to_robot(px, py, rect)
            z = self.depth.update(lm, w, h, now)
            self.speed.update(x, y, self.depth.z_cont, now)
            moved = False
            if math.hypot(x - self.pub_x, y - self.pub_y) >= hp.MIN_CHANGE_MM:
                self.pub_x, self.pub_y, moved = x, y, True
            if not self.depth.locked and (not self.z_started or z != self.pub_z):
                self.pub_z, self.z_started, moved = z, True, True
            if moved:
                self.t_moved = now
            ratio = hp.pinch_ratio(lm, w, h)
            if self.show_window:
                if self.show_skeleton:
                    draw_hands(frame, hands)
                cv2.circle(frame, (int(raw_px), int(raw_py)), 4, hp.GREY, -1)
                cv2.circle(frame, (int(px), int(py)), 7, hp.WHITE, 2)
        else:
            self.speed.stop()

        closed = self.gripper.update(ratio)
        if closed != self.pub_closed:
            self.get_logger().info(f"Gripper: {'CLOSE' if closed else 'OPEN'} (not used yet)")
            self.pub_closed = closed
        sx, sy, sz, limit = limit_target(self.pub_x, self.pub_y, self.pub_z)

        self.target_pub.publish(Point(x=sx, y=sy, z=sz))
        self.tracking_pub.publish(Bool(data=tracking))
        self.gripper_pub.publish(Bool(data=self.pub_closed))

        if self.show_window:
            self.draw(frame, rect, sx, sy, sz, limit, tracking, inside, ratio, now)
            cv2.imshow("Position teleop (Q = quit)", frame)
            if not self.handle_key(cv2.waitKey(1) & 0xFF):
                return False
        self.t_prev = now
        return True

    def draw(self, frame, rect, sx, sy, sz, limit, tracking, inside, ratio, now):
        f = cv2.FONT_HERSHEY_SIMPLEX
        tx, ty = hp.robot_to_px(sx, sy, rect)
        u = (self.pub_z - hd.Z_MIN_MM) / max(hd.Z_MAX_MM - hd.Z_MIN_MM, 1e-6)
        cv2.circle(frame, (tx, ty), int(13 - 7 * u), hp.RED if self.pub_closed else hp.GREEN, -1)
        robot_z = None
        robot = self.robot_tcp
        if robot is not None and now - robot[3] < 1.0:
            rx, ry = hp.robot_to_px(robot[0], robot[1], rect)
            cv2.line(frame, (rx, ry), (tx, ty), BLUE, 1)
            cv2.circle(frame, (rx, ry), 7, BLUE, -1)
            robot_z = robot[2]
            err = math.dist((sx, sy, sz), robot[:3])
            cv2.putText(frame, f"robot x{robot[0]:.0f} y{robot[1]:.0f} z{robot[2]:.0f}  "
                        f"error {err:.0f} mm", (rect[0] + 6, rect[1] + 20), f, 0.45, BLUE, 1)
        hd.draw_z_gauge(frame, rect, self.pub_z, robot_z, self.depth)
        hp.draw_status(frame, self.pub_x, self.pub_y, self.speed.v, 0.0, self.pub_closed, ratio,
                       tracking, inside, 1.0 / max(now - self.t_prev, 1e-6))
        cv2.putText(frame, f"z {self.pub_z:6.1f} mm", (200, 48), f, 0.6,
                    hp.YELLOW if self.depth.locked else hp.WHITE, 2)
        if limit:
            cv2.putText(frame, f"LIMIT: {limit}", (200, 72), f, 0.6, (0, 165, 255), 2)

    def handle_key(self, key):
        if key in (ord("q"), 27):
            return False
        if key == ord("r"):
            self.fx.reset()
            self.fy.reset()
            self.depth.reset_filter()
        elif key == ord("s"):
            self.show_skeleton = not self.show_skeleton
        elif key == ord("n"):
            self.depth.set_near()
            self.get_logger().info(f"Z calibration: NEAR = {self.depth.near:.0f} px (saved)")
        elif key == ord("f"):
            self.depth.set_far()
            self.get_logger().info(f"Z calibration: FAR = {self.depth.far:.0f} px (saved)")
        elif key == ord("z"):
            self.depth.locked = not self.depth.locked
            state = f"LOCKED at {self.pub_z:.1f}" if self.depth.locked else "free"
            self.get_logger().info(f"Z {state}")
        return True

    def close(self):
        # Tell the follower the hand is gone, even if it misses the shutdown.
        self.tracking_pub.publish(Bool(data=False))
        self.tracker.close()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PositionVisionNode()
        while rclpy.ok() and node.step():
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        rclpy.logging.get_logger("position_vision").error(str(error))
        return 1
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
