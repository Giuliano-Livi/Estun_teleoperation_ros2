"""Webcam + MediaPipe -> hand POSITION target for position teleoperation.

Port of HandJog/teleop_position/teleop_position3.py, with the TCP server replaced by topics.
Two hands, two separate jobs (no coupling between position and orientation):
    RIGHT hand  wrist position in the work rectangle -> tool tip x y (mm, Estun base frame)
                apparent palm LENGTH                 -> tool tip z (mm), calibrated with keys N / F
                turn of the hand about the forearm   -> J4 (deg): hand edge-on (thumb towards the
                    camera) = 0 within +-roll_dead_deg (25); palm facing the camera = +j4_max_deg,
                    back of the hand = -j4_max_deg (reached at +-roll_full_deg, j4_invert flips)
                thumb-index pinch                    -> gripper (published, not used yet)
    LEFT hand   palm tilt (facing camera .. facing floor) -> tool pitch (deg), calibrated with L and D
Which hand is which comes from MediaPipe (hand_tracker.SWAP_HANDEDNESS); if both get the same label,
the one on the left of the (mirror) image is the left hand.

Publishes every camera frame:
    /hand/target_mm         geometry_msgs/Point  tip target x y z in mm, after the arm limit (elbow singularity)
    /hand/tracking          std_msgs/Bool        RIGHT hand tracked (False = the tip must not follow)
    /hand/gripper           std_msgs/Bool        True = pinch closed
    /hand/tool_pitch_deg    std_msgs/Float64     wanted tool pitch: 0 = pointing down, 90 = horizontal,
                                                 pointing away from the base. ONLY while the left hand
                                                 drives it (seen, palm not turned, wrist not locked)
    /hand/orient_tracking   std_msgs/Bool        the left hand drives the orientation (False = hold it)
    /hand/j4_deg            std_msgs/Float64     wanted J4, ONLY while the right hand is tracked and J4
                                                 is not locked (key J)
Subscribes /hand/follow_mm (published by position_twist_node) to draw the robot on the video.

Runs with the MediaPipe virtualenv (see launch/position_teleop.launch.py).

Parameters: camera_index (0), video_file ("none"), loop_video (true), show_window (true),
            wrist_control (true), pitch_facing_deg (90: palm facing the camera), pitch_down_deg (0: palm down)
Keys in the window: Q / ESC quit, R reset filters, S skeleton on/off,
                    N / F calibrate z near / far (RIGHT palm facing the camera), Z lock / unlock z,
                    L / D calibrate the LEFT palm facing the camera / facing the floor,
                    W lock / unlock the wrist, J lock / unlock J4, M full screen on / off.
The window can be resized with the mouse (the image is scaled, the camera stays 640x480).
"""

import math
import time
from collections import deque

import cv2
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from std_msgs.msg import Bool, Float64

from teleop_pkg.teleop_pkg import hand_depth as hd
from estun_hand_teleop import hand_position as hp
from estun_hand_teleop.hand_tracker import HandTracker, draw_hands
from estun_hand_teleop.safety_region import limit_target

BLUE = (255, 140, 0)        # BGR
PITCH_DEAD_DEG = 3.0        # the published pitch changes only by at least this (no wrist jitter)
WINDOW = "Position teleop (Q = quit, M = full screen)"
J4_DEAD_DEG = 2.0           # the published J4 changes only by at least this


def roll_to_j4(roll, dead, full, j4_max):
    """Hand roll (deg) -> J4 (deg): 0 inside +-dead, linear to +-j4_max at +-full."""
    if abs(roll) <= dead:
        return 0.0
    u = min((abs(roll) - dead) / max(full - dead, 1e-6), 1.0)
    return math.copysign(u * j4_max, roll)


def split_hands(hands):
    """(right, left): the Hand of each side, or None. Labels are rewritten to the side chosen.

    MediaPipe sometimes gives both hands the same label: then the one on the left of the mirror
    image (smaller x) is the operator's left hand.
    """
    if len(hands) >= 2 and hands[0].side == hands[1].side:
        a, b = sorted(hands[:2], key=lambda hand: hand.landmarks[hp.WRIST].x)
        return b._replace(side="Right"), a._replace(side="Left")
    right = next((hand for hand in hands if hand.side == "Right"), None)
    left = next((hand for hand in hands if hand.side == "Left"), None)
    return right, left


class PositionVisionNode(Node):
    def __init__(self):
        super().__init__("position_vision")
        camera = self.declare_parameter("camera_index", hp.CAMERA_INDEX).value
        video_file = self.declare_parameter("video_file", "none").value
        video_file = "" if video_file in ("", "none") else video_file
        self.loop_video = self.declare_parameter("loop_video", True).value
        self.show_window = self.declare_parameter("show_window", True).value
        self.fullscreen = self.declare_parameter("fullscreen", True).value
        if self.show_window:
            # resizable, keeps the proportions, no toolbar (Qt builds of OpenCV)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            self.set_fullscreen(self.fullscreen)
        self.show_skeleton = hp.SHOW_SKELETON
        self.wrist_control = self.declare_parameter("wrist_control", True).value
        self.pitch_facing = float(self.declare_parameter("pitch_facing_deg", 90.0).value)
        self.pitch_down = float(self.declare_parameter("pitch_down_deg", 0.0).value)
        self.j4_control = self.declare_parameter("j4_control", True).value
        self.j4_max = float(self.declare_parameter("j4_max_deg", 90.0).value)
        self.roll_dead = float(self.declare_parameter("roll_dead_deg", 25.0).value)
        self.roll_full = float(self.declare_parameter("roll_full_deg", 70.0).value)
        self.j4_sign = -1.0 if self.declare_parameter("j4_invert", False).value else 1.0
        self.j4_pub = self.create_publisher(Float64, "/hand/j4_deg", 10)
        self.target_pub = self.create_publisher(Point, "/hand/target_mm", 10)
        self.tracking_pub = self.create_publisher(Bool, "/hand/tracking", 10)
        self.gripper_pub = self.create_publisher(Bool, "/hand/gripper", 10)
        self.pitch_pub = self.create_publisher(Float64, "/hand/tool_pitch_deg", 10)
        self.orient_tracking_pub = self.create_publisher(Bool, "/hand/orient_tracking", 10)
        self.create_subscription(Point, "/hand/follow_mm", self.on_tcp, 10)
        try:
            self.tracker = HandTracker(video_file or camera, max_hands=2)
        except SystemExit as error:
            raise RuntimeError(str(error)) from error
        # A video file is read as fast as possible: pace it to its frame rate, and loop it.
        self.video_fps = self.tracker.cap.get(cv2.CAP_PROP_FPS) if video_file else 0.0
        self.frame_started = time.monotonic()

        self.fx, self.fy = hp.OneEuro(), hp.OneEuro()
        self.depth = hd.DepthZ()            # right hand: z
        self.tilt = hd.PalmTilt()           # left hand: tool pitch
        self.roll = hd.HandRoll(self.depth) # right hand: J4
        self.pub_j4, self.j4_locked = 0.0, False
        self.gripper = hp.Gripper()
        self.speed = hd.HandSpeed3()
        home_x = (hp.WORK_X_MM[0] + hp.WORK_X_MM[1]) / 2
        home_y = (hp.WORK_Y_MM[0] + hp.WORK_Y_MM[1]) / 2
        home_z = min(max(230.7, hd.Z_MIN_MM), hd.Z_MAX_MM)      # pose_home z, inside the Z range
        self.pub_x, self.pub_y, self.pub_z, self.pub_closed = home_x, home_y, home_z, False
        self.pub_pitch = self.pitch_down       # only shown until the left hand sets it
        self.pitch_started = False
        self.wrist_locked = False
        self.z_started = False
        self.j4_started = False
        self.history = deque()
        self.t_seen, self.t_prev, self.t_moved = 0.0, time.monotonic(), 0.0
        self.t_seen_left = 0.0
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

        right, left = split_hands(hands)
        tracking, inside, ratio = False, True, None
        if right is not None:                       # RIGHT hand: tip position only
            lm = right.landmarks
            if now - self.t_seen > hp.LOST_RESET_S:
                self.fx.reset()
                self.fy.reset()
                self.depth.reset_filter()
                self.roll.reset_filter()
                self.speed.reset()
                self.j4_started = False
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
            roll = self.roll.update(lm, w, h, now)
            if self.j4_control and not self.j4_locked and roll is not None:
                j4 = self.j4_sign * roll_to_j4(roll, self.roll_dead, self.roll_full, self.j4_max)
                if not self.j4_started or abs(j4 - self.pub_j4) >= J4_DEAD_DEG or (j4 == 0.0) != (self.pub_j4 == 0.0):
                    self.pub_j4, self.j4_started = j4, True
            ratio = hp.pinch_ratio(lm, w, h)
            if self.show_window:
                cv2.circle(frame, (int(raw_px), int(raw_py)), 4, hp.GREY, -1)
                cv2.circle(frame, (int(px), int(py)), 7, hp.WHITE, 2)
        else:
            self.speed.stop()

        left_seen, orient_tracking = False, False
        if left is not None and self.wrist_control:  # LEFT hand: tool pitch only
            if now - self.t_seen_left > hp.LOST_RESET_S:
                self.tilt.reset_filter()
                self.pitch_started = False
            self.t_seen_left, left_seen = now, True
            tilt = self.tilt.update(left.landmarks, w, h, now)
            # the left hand drives the orientation only while it is seen, facing, and not locked;
            # otherwise nothing is published and the robot holds its orientation
            if not self.wrist_locked and not self.tilt.turned and tilt is not None:
                orient_tracking = True
                pitch = self.pitch_facing + tilt * (self.pitch_down - self.pitch_facing)
                if not self.pitch_started or abs(pitch - self.pub_pitch) >= PITCH_DEAD_DEG:
                    self.pub_pitch, self.pitch_started = pitch, True
        if self.show_window and self.show_skeleton:
            draw_hands(frame, [hand for hand in (right, left) if hand is not None],
                       {"Right": "POSITION", "Left": "ORIENTATION"})

        closed = self.gripper.update(ratio)
        if closed != self.pub_closed:
            self.get_logger().info(f"Gripper: {'CLOSE' if closed else 'OPEN'} (not used yet)")
            self.pub_closed = closed
        sx, sy, sz, limit = limit_target(self.pub_x, self.pub_y, self.pub_z)

        self.target_pub.publish(Point(x=sx, y=sy, z=sz))
        self.tracking_pub.publish(Bool(data=tracking))
        self.gripper_pub.publish(Bool(data=self.pub_closed))
        if self.j4_control and tracking and self.j4_started and not self.j4_locked:
            self.j4_pub.publish(Float64(data=float(self.pub_j4)))
        if self.wrist_control:
            if orient_tracking:
                self.pitch_pub.publish(Float64(data=float(self.pub_pitch)))
            self.orient_tracking_pub.publish(Bool(data=orient_tracking))

        if self.show_window:
            self.draw(frame, rect, sx, sy, sz, limit, tracking, inside, ratio, now, left_seen)
            cv2.imshow(WINDOW, frame)
            if not self.handle_key(cv2.waitKey(1) & 0xFF):
                return False
        self.t_prev = now
        return True

    def draw(self, frame, rect, sx, sy, sz, limit, tracking, inside, ratio, now, left_seen):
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
        if self.j4_control:
            r = self.roll.roll
            text = f"RIGHT: J4 {self.pub_j4:5.0f} deg" + (f"  (hand roll {r:4.0f} deg)" if r is not None else "")
            col = hp.WHITE
            if self.j4_locked:
                text, col = text + "  LOCKED (J)", hp.YELLOW
            elif r is not None and abs(r) <= self.roll_dead:
                text += "  neutral"
            cv2.putText(frame, text, (10, 140), f, 0.55, col, 2)
        if self.wrist_control:
            tilt = self.tilt.tilt
            text = f"LEFT: pitch {self.pub_pitch:4.0f} deg" + (
                f"  (palm tilt {tilt * 100:3.0f}%)" if tilt is not None else "")
            col = hp.WHITE
            if self.wrist_locked:
                text, col = text + "  LOCKED (W)", hp.YELLOW
            elif not left_seen:
                text, col = text + "  no left hand: held", hp.YELLOW
            elif self.tilt.turned:
                text, col = text + "  palm turned: held", hp.YELLOW
            if self.tilt.down is None:
                text += "  (calibrate: L facing, D down)"
            cv2.putText(frame, text, (10, 116), f, 0.55, col, 2)

    def set_fullscreen(self, on):
        self.fullscreen = on
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
        if not on:
            cv2.resizeWindow(WINDOW, 1280, 960)       # windowed: twice the camera size

    def handle_key(self, key):
        if key in (ord("q"), 27):
            return False
        if key == ord("r"):
            self.fx.reset()
            self.fy.reset()
            self.depth.reset_filter()
            self.tilt.reset_filter()
            self.roll.reset_filter()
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
        elif key == ord("l"):
            self.tilt.set_front()
            if self.tilt.front:
                self.get_logger().info(f"Left tilt calibration: PALM FACING aspect = {self.tilt.front:.2f} (saved)")
        elif key == ord("d"):
            self.tilt.set_down()
            if self.tilt.down:
                self.get_logger().info(f"Left tilt calibration: PALM DOWN aspect = {self.tilt.down:.2f} (saved)")
        elif key == ord("m"):
            self.set_fullscreen(not self.fullscreen)
        elif key == ord("j"):
            self.j4_locked = not self.j4_locked
            state = f"LOCKED at {self.pub_j4:.0f} deg" if self.j4_locked else "free"
            self.get_logger().info(f"J4 {state}")
        elif key == ord("w"):
            self.wrist_locked = not self.wrist_locked
            state = f"LOCKED at {self.pub_pitch:.0f} deg" if self.wrist_locked else "free"
            self.get_logger().info(f"Wrist {state}")
        return True

    def close(self):
        # Tell the follower the hand is gone, even if it misses the shutdown.
        self.tracking_pub.publish(Bool(data=False))
        self.orient_tracking_pub.publish(Bool(data=False))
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
