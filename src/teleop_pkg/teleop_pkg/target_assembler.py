"""Hand tracking node: webcam + MediaPipe -> hand targets for the robot.

Right hand: tool position (x, y from the image, z from the hand size), gripper (pinch).
Left hand:  J4 / J5 / J6 jog gestures (see lib/gestures.py):
            pinky up -> J4 +, pinky down -> J4 -, index up -> J5 +, index down -> J5 -,
            thumb up -> J6 +, thumb down -> J6 -.
            Pinch (thumb + index closed, as for the gripper) toggles the zoom, like key 1.

Per right-hand frame:  wrist px -> One Euro -> workspace mm (lib/workspace.py), palm size -> z (lib/hand_depth.py)
                       -> zoom (lib/zoom.py) -> pinch lock (lib/pinch_lock.py) -> dead band -> arm limits -> publish

Publishes  /hand/target_mm, /hand/tracking, /hand/gripper,
           /hand/j4_jog, /hand/j5_jog, /hand/j6_jog (-1, 0, +1 every frame), /hand/wrist_home (on key T)
Subscribes /hand/tcp_mm (robot tool position, drawn as the blue dot)

Keys: Q/Esc quit, R reset filters, S skeleton, N/F z calibration near/far, Z lock z,
      J lock the J4 gesture, W lock the J5 / J6 gestures, T wrist home (J4 / J5 / J6 back to the startup pose),
      1 zoom (fine xy motion, also the left-hand pinch).
"""
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import Bool, Empty, Float64

from teleop_pkg.lib import gestures, overlay, topics
from teleop_pkg.lib.filters import HandSpeed, OneEuro
from teleop_pkg.lib.hand_depth import DepthZ
from teleop_pkg.lib.hand_tracker import Hand, HandTracker, draw_hands
from teleop_pkg.lib.pinch_lock import PinchLock
from teleop_pkg.lib.workspace import Rect, limit_target, px_to_robot, work_rect_px
from teleop_pkg.lib.zoom import ZOOM_SCALE, ZOOM_SCALE_Z, ZoomWindow

# --- Node settings ------------------------------------------------------------------------------

RATE_HZ = 30                      # one update per webcam frame
CAMERA_INDEX = 0                  # 0 = default webcam, 1 = external USB webcam, ...
SHOW_SKELETON = True              # hand skeleton drawn at startup (key S toggles it)
LOST_RESET_S = 0.5                # hand away longer than this -> its filters restart from scratch
MIN_CHANGE_MM = 1.0               # published xy changes only past this: hand jitter is not published
ROBOT_FEEDBACK_TIMEOUT_S = 1.0    # robot dot hidden if /hand/tcp_mm is older than this
WINDOW_TITLE = "Target assembler (Q = quit)"

Target = tuple[float, float, float]  # x, y, z in mm


def no_jogs() -> dict[str, int]:
    return {"j4": 0, "j5": 0, "j6": 0}


@dataclass
class FrameResult:
    """What the current webcam frame found; shared by tracking, publishing and drawing."""
    tracking: bool = False            # right hand seen
    inside: bool = True               # right wrist inside the work rectangle
    pinch_ratio: float | None = None  # thumb-index distance / hand size
    left_seen: bool = False
    jogs: dict[str, int] = field(default_factory=no_jogs)   # -1, 0, +1 per wrist joint


def split_hands(hands: list[Hand]) -> tuple[Hand | None, Hand | None]:
    """(right, left) hand, each None if not seen.

    If MediaPipe labels both hands the same, the one on the left of the mirror image is the left hand.
    """
    if len(hands) >= 2 and hands[0].side == hands[1].side:
        leftmost, rightmost = sorted(hands[:2], key=lambda hand: hand.landmarks[gestures.WRIST].x)
        return rightmost._replace(side="Right"), leftmost._replace(side="Left")
    right = next((hand for hand in hands if hand.side == "Right"), None)
    left = next((hand for hand in hands if hand.side == "Left"), None)
    return right, left


# --- Node ---------------------------------------------------------------------------------------

class TargetAssembler(Node):

    def __init__(self):
        super().__init__('target_assembler')

        # hand tracking and filters
        self.tracker = HandTracker(CAMERA_INDEX, max_hands=2)
        self.filter_x, self.filter_y = OneEuro(), OneEuro()
        self.depth = DepthZ()
        self.speed = HandSpeed()
        self.gripper = gestures.Gripper()
        self.gesture = gestures.GestureFilter()   # left hand: J4 / J5 / J6 jog
        self.left_pinch = gestures.Gripper()      # left hand: pinch toggles the zoom (same thresholds)
        self.zoom = ZoomWindow()
        self.pinch_lock = PinchLock()

        # timing (0 -> the filters are reset on the first hand frame, that's intended)
        self.t_right_seen = 0.0
        self.t_left_seen = 0.0
        self.t_prev = time.monotonic()

        # last published values: each one changes only past its dead band
        self.pub_xy: tuple[float, float] | None = None   # mm
        self.pub_z: float | None = None                  # mm
        self.pub_closed = False
        self.z_started = False

        # user switches (J4 and J5 / J6 start locked: unlock with J / W once the hands are in view)
        self.show_skeleton = SHOW_SKELETON
        self.j4_locked = True
        self.wrist_locked = True
        self.quit_requested = False

        # robot feedback for the blue dot
        self.robot_tcp: Target | None = None  # mm
        self.robot_tcp_time = 0.0             # time.monotonic() when it arrived

        self.key_actions = {
            ord("q"): self.quit, 27: self.quit,          # 27 = Esc
            ord("r"): self.reset_filters,
            ord("s"): self.toggle_skeleton,
            ord("n"): self.calibrate_z_near,
            ord("f"): self.calibrate_z_far,
            ord("z"): self.toggle_z_lock,
            ord("j"): self.toggle_j4_lock,
            ord("w"): self.toggle_wrist_lock,
            ord("t"): self.home_wrist,
            ord("1"): self.toggle_zoom,
        }

        self.create_subscription(PointStamped, topics.ROBOT_TCP, self.on_robot_tcp, 1)

        self.target_pub = self.create_publisher(PointStamped, topics.HAND_TARGET, 1)
        self.gripper_pub = self.create_publisher(Bool, topics.HAND_GRIPPER, 1)
        self.tracking_pub = self.create_publisher(Bool, topics.HAND_TRACKING, 1)
        self.jog_pubs = {joint: self.create_publisher(Float64, topic, 1)
                         for joint, topic in (("j4", topics.J4_JOG), ("j5", topics.J5_JOG), ("j6", topics.J6_JOG))}
        self.wrist_home_pub = self.create_publisher(Empty, topics.WRIST_HOME, 1)

        self.timer = self.create_timer(1.0 / RATE_HZ, self.update)

    # --- Main loop ------------------------------------------------------------------------------

    def update(self) -> None:
        """One webcam frame: track the hands, publish the targets, draw the interface."""
        frame, hands = self.tracker.read()
        if frame is None:
            self.get_logger().warn("Webcam: no frame", throttle_duration_sec=1.0)
            return
        now = time.monotonic()
        height, width = frame.shape[:2]
        rect = work_rect_px(width, height)
        overlay.draw_work_rect(frame, rect)

        right, left = split_hands(hands)
        result = FrameResult()
        if right is not None:
            self.track_right_hand(right, frame, rect, now, result)
        else:
            self.speed.reset()
            self.zoom.forget_anchor()                # re-anchor where the hand comes back: no jump
        if left is not None:
            self.track_left_hand(left, width, height, now, result)
        else:
            self.gesture.update(None, now)           # the active jog stops after T_LOSS_S
        if self.show_skeleton:
            draw_hands(frame, [hand for hand in (right, left) if hand is not None],
                       {"Right": "POSITION", "Left": "WRIST"})

        self.update_gripper(result.pinch_ratio, now)
        target, limit = self.limited_target()
        self.publish(result, target)

        self.draw_interface(frame, rect, result, target, limit, now)
        self.t_prev = now
        cv2.imshow(WINDOW_TITLE, frame)
        self.handle_key(cv2.waitKey(1) & 0xFF)

    # --- Right hand: position, z, pinch ----------------------------------------------------------

    def track_right_hand(self, hand: Hand, frame: np.ndarray, rect: Rect, now: float,
                         result: FrameResult) -> None:
        """Update x, y, z and the pinch ratio from the right hand."""
        landmarks = hand.landmarks
        height, width = frame.shape[:2]
        if now - self.t_right_seen > LOST_RESET_S:
            self.reset_right_hand_filters()          # hand was away: old filter state is meaningless
        frame_dt = now - self.t_right_seen
        self.t_right_seen = now
        result.tracking = True

        raw_px = (landmarks[gestures.WRIST].x * width, landmarks[gestures.WRIST].y * height)
        filtered_px = (self.filter_x(raw_px[0], now), self.filter_y(raw_px[1], now))
        x, y, result.inside = px_to_robot(*filtered_px, rect)
        z = self.depth.update(landmarks, width, height, now)
        x, y, z = self.zoom.apply((x, y, z), frame_dt, self.zoom_reference((x, y, z)))
        self.speed.update(x, y, self.depth.z_cont, now)
        result.pinch_ratio = gestures.pinch_ratio(landmarks, width, height)
        x, y, z = self.pinch_lock.update((x, y, z), result.pinch_ratio, self.gripper.closed, now)
        self.update_published_xyz(x, y, z)

        overlay.draw_right_hand_markers(frame, landmarks, raw_px, filtered_px, self.gripper.closed)

    def reset_right_hand_filters(self) -> None:
        """Restart every right-hand filter from scratch."""
        self.filter_x.reset()
        self.filter_y.reset()
        self.depth.reset_filter()
        self.speed.reset()

    def zoom_reference(self, hand_mm: Target) -> Target:
        """Where the zoom anchors: the published target without the pinch offset (added again later).

        Before the first published target, the hand itself.
        """
        x, y = self.pub_xy or hand_mm[:2]
        z = self.pub_z if self.pub_z is not None else hand_mm[2]
        return self.pinch_lock.without_offset((x, y, z))

    def update_published_xyz(self, x: float, y: float, z: float) -> None:
        """Accept the new position only past the dead bands, so hand jitter is not published."""
        # in zoom the jitter is already divided by ZOOM_SCALE: a full dead band would waste the precision
        min_change_mm = MIN_CHANGE_MM / ZOOM_SCALE if self.zoom.is_on else MIN_CHANGE_MM
        if self.pub_xy is None or math.dist((x, y), self.pub_xy) >= min_change_mm:
            self.pub_xy = (x, y)
        if not self.depth.locked and (not self.z_started or z != self.pub_z):
            self.pub_z, self.z_started = z, True     # the z dead band is already inside DepthZ

    # --- Left hand: zoom pinch, J4 / J5 / J6 gestures ---------------------------------------------

    def track_left_hand(self, hand: Hand, width: int, height: int, now: float,
                        result: FrameResult) -> None:
        """Zoom toggle from the left pinch, else J4 / J5 / J6 jog from the gesture (0 while locked)."""
        if now - self.t_left_seen > LOST_RESET_S:
            self.gesture.reset()
        self.t_left_seen = now
        result.left_seen = True

        # pinch: the zoom toggles only when it closes (open -> closed), opening does nothing
        landmarks = hand.landmarks
        is_jog_hand = gestures.is_jog_hand(landmarks)
        ratio = gestures.PINCH_OPEN + 1.0 if is_jog_hand else gestures.pinch_ratio(landmarks, width, height)
        was_pinched = self.left_pinch.closed
        is_pinched = self.left_pinch.update(ratio)
        if is_pinched and not was_pinched:
            self.toggle_zoom()                       # same as key 1: re-anchors, no jump
        if is_pinched:
            self.gesture.update(None, now)           # no wrist jog while pinching
            return

        gesture = self.gesture.update(gestures.classify(landmarks), now)
        jog = gestures.jog_directions(gesture)
        if not self.j4_locked:
            result.jogs["j4"] = jog["j4"]
        if not self.wrist_locked:
            result.jogs["j5"], result.jogs["j6"] = jog["j5"], jog["j6"]

    # --- Gripper, target, publishing ------------------------------------------------------------

    def update_gripper(self, pinch_ratio: float | None, now: float) -> None:
        """Open / close from the pinch; log only the changes."""
        closed = self.gripper.update(pinch_ratio)
        if closed == self.pub_closed:
            return
        self.get_logger().info(f"Gripper: {'CLOSE' if closed else 'OPEN'}")
        self.pub_closed = closed
        self.pinch_lock.on_gripper_switched(now)

    def limited_target(self) -> tuple[Target | None, str]:
        """Published position pulled inside the arm limits, plus the active limit name ('' if none)."""
        if self.pub_xy is None or self.pub_z is None:
            return None, ""                          # no target until the first hand frame
        x, y, z, limit = limit_target(*self.pub_xy, self.pub_z)
        return (x, y, z), limit

    def publish(self, result: FrameResult, target: Target | None) -> None:
        """Publish tracking, gripper, target and wrist values for this frame."""
        self.tracking_pub.publish(Bool(data=result.tracking))
        self.gripper_pub.publish(Bool(data=self.pub_closed))
        if result.tracking and target is not None:
            self.publish_target(target)
        for joint, publisher in self.jog_pubs.items():   # every frame (0 = stop)
            publisher.publish(Float64(data=float(result.jogs[joint])))

    def publish_target(self, target_mm: Target) -> None:
        """Hand target as a stamped point in mm."""
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = topics.MAP_FRAME_ID
        msg.point.x, msg.point.y, msg.point.z = target_mm
        self.target_pub.publish(msg)

    # --- Robot feedback -------------------------------------------------------------------------

    def on_robot_tcp(self, msg: PointStamped) -> None:
        """Store the robot tool position (mm) published by teleop_communication."""
        self.robot_tcp = (msg.point.x, msg.point.y, msg.point.z)
        self.robot_tcp_time = time.monotonic()

    def fresh_robot_tcp(self, now: float) -> Target | None:
        """Robot tool position (mm) if it arrived recently, else None."""
        if self.robot_tcp is None or now - self.robot_tcp_time >= ROBOT_FEEDBACK_TIMEOUT_S:
            return None
        return self.robot_tcp

    # --- Drawing --------------------------------------------------------------------------------

    def draw_interface(self, frame: np.ndarray, rect: Rect, result: FrameResult,
                       target: Target | None, limit: str, now: float) -> None:
        """Everything drawn on top of the camera image, in back-to-front order."""
        overlay.draw_zoom_region(frame, rect, self.zoom)
        target_px = overlay.draw_target(frame, rect, target, self.pub_closed) if target is not None else None
        tcp = self.fresh_robot_tcp(now)
        if tcp is not None:
            overlay.draw_robot_tcp(frame, rect, tcp, target, target_px)
        overlay.draw_z_gauge(frame, rect, self.pub_z, tcp[2] if tcp is not None else None, self.depth)
        self.draw_hand_status(frame, result, now)
        overlay.draw_limit(frame, limit)
        overlay.draw_gesture_status(frame, result.jogs, self.gesture.raw, self.j4_locked,
                                    self.wrist_locked, result.left_seen)
        overlay.draw_feedback_label(frame, tcp is not None)

    def draw_hand_status(self, frame: np.ndarray, result: FrameResult, now: float) -> None:
        """Status panel, or a waiting message before the first hand frame."""
        if self.pub_xy is None or self.pub_z is None:
            overlay.draw_waiting_for_hand(frame)
            return
        overlay.draw_hand_status(frame, overlay.HandStatus(
            target_xy=self.pub_xy, z=self.pub_z, hand_speed=self.speed.v,
            is_gripper_closed=self.pub_closed, pinch_ratio=result.pinch_ratio,
            is_tracking=result.tracking, is_inside=result.inside,
            fps=1.0 / max(now - self.t_prev, 1e-6), is_z_locked=self.depth.locked,
            pinch_offset=self.pinch_lock.offset_mm, is_pinch_held=self.pinch_lock.is_held))

    # --- Keyboard -------------------------------------------------------------------------------

    def handle_key(self, key: int) -> None:
        """Run the action bound to the pressed key, if any."""
        action = self.key_actions.get(key)
        if action is not None:
            action()

    def quit(self) -> None:
        self.get_logger().info("Quit requested")
        self.quit_requested = True

    def reset_filters(self) -> None:
        self.filter_x.reset()
        self.filter_y.reset()
        self.gesture.reset()
        self.depth.reset_filter()
        self.pinch_lock.reset()                      # R also clears an accumulated pinch offset

    def toggle_skeleton(self) -> None:
        self.show_skeleton = not self.show_skeleton

    def calibrate_z_near(self) -> None:
        self.depth.set_near()
        self.get_logger().info(f"Z calibration: NEAR = {self.depth.near:.0f} px (saved)")

    def calibrate_z_far(self) -> None:
        self.depth.set_far()
        self.get_logger().info(f"Z calibration: FAR = {self.depth.far:.0f} px (saved)")

    def toggle_z_lock(self) -> None:
        if self.pub_z is None:
            return                                   # nothing to lock before the first hand frame
        self.depth.locked = not self.depth.locked
        state = f"LOCKED at {self.pub_z:.1f}" if self.depth.locked else "free"
        self.get_logger().info(f"Z {state}")

    def toggle_zoom(self) -> None:
        if self.zoom.toggle():
            self.get_logger().info(f"Zoom ON: xy motion / {ZOOM_SCALE:.0f}, z motion / {ZOOM_SCALE_Z:.0f} "
                                   "around the current target")
        else:
            self.get_logger().info("Zoom OFF: back to the global workspace (robot re-approaches slowly)")

    def toggle_j4_lock(self) -> None:
        self.j4_locked = not self.j4_locked
        self.get_logger().info(f"J4 gesture {'LOCKED' if self.j4_locked else 'free'}")

    def toggle_wrist_lock(self) -> None:
        self.wrist_locked = not self.wrist_locked
        self.get_logger().info(f"J5 / J6 gestures {'LOCKED' if self.wrist_locked else 'free'}")

    def home_wrist(self) -> None:
        """Ask teleop_communication to bring J4 / J5 / J6 back to the startup pose."""
        self.wrist_home_pub.publish(Empty())
        self.get_logger().info("Wrist HOME requested")


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TargetAssembler()
        while rclpy.ok() and not node.quit_requested:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.tracker.close()                     # releases the webcam and closes the OpenCV window
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
