"""Hand tracking node: webcam + MediaPipe -> hand targets for the robot.

Right hand: tool position (x, y from the image, z from the hand size), gripper (pinch).
Left hand:  J4 / J5 / J6 jog gestures (see wrist_gestures.py):
            pinky up -> J4 +, pinky down -> J4 -, index up -> J5 +, index down -> J5 -,
            thumb up -> J6 +, thumb down -> J6 -.
            Pinch (thumb + index closed, as for the gripper) toggles the zoom, like key 1.

Publishes  /hand/target_mm, /hand/tracking, /hand/gripper,
           /hand/j4_jog, /hand/j5_jog, /hand/j6_jog (-1, 0, +1 every frame), /hand/wrist_home (on key T)
Subscribes /hand/tcp_mm (robot tool position, drawn as the blue dot)

Keys: Q/Esc quit, R reset filters, S skeleton, N/F z calibration near/far, Z lock z,
      J lock the J4 gesture, W lock the J5 / J6 gestures, T wrist home (J4 / J5 / J6 back to the startup pose),
      1 zoom (fine xy motion, also the left-hand pinch).
"""
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import Bool, Empty, Float64

from teleop_pkg import hand_depth as hd
from teleop_pkg import hand_position as hp
from teleop_pkg import wrist_gestures as wg
from teleop_pkg.hand_tracker import Hand, HandTracker, draw_hands
from teleop_pkg.limits import WORKSPACE_MM, limit_target

# --- Node settings ------------------------------------------------------------------------------

RATE_HZ = 30                      # one update per webcam frame
FRAME_ID = 'estun_world'
ROBOT_FEEDBACK_TIMEOUT_S = 1.0    # robot dot hidden if /hand/tcp_mm is older than this
WINDOW_TITLE = "Target assembler (Q = quit)"

# --- Zoom (fine positioning) --------------------------------------------------------------------

ZOOM_SCALE = 4.0                  # hand xy motion / robot xy motion in zoom: hand jitter shrinks too
ZOOM_SCALE_Z = ZOOM_SCALE         # hand z motion / robot z motion in zoom (z range in zoom = 200 mm / this)
PAN_EDGE_FRACTION = 0.10          # edge band of the box (per side): hand inside it slides the zoom window
V_PAN_MAX_MM_S = 40.0             # zoom window speed with the hand at the box edge; below V_APPROACH
PAN_MAX_DT_S = 0.1                # longer frame gaps count as this: a stalled camera never causes a jump

# --- Pinch compensation (a pinch changes the hand shape: wrist landmark and palm length move) ----

PINCH_HOLD_RATIO_OPEN = 0.6       # gripper open, pinch ratio below this: fingers closing -> hold xyz
#                                   (above PINCH_OPEN 0.45, so the hold starts before the shape change)
PINCH_HOLD_RATIO_CLOSED = 0.3     # gripper closed, pinch ratio above this: fingers opening -> hold xyz
#                                   (just above PINCH_CLOSE 0.25: a firm pinch while carrying keeps it free)
PINCH_SETTLE_S = 0.3              # xyz still held this long after the gripper switched: hand shape settles
PINCH_OFFSET_MAX_MM = 30.0        # per axis: a pinch moves the landmarks ~10-20 mm, more = hand moved in the hold
PINCH_OFFSET_FADE_S = 0.5         # gripper open: the offset fades to 0 with this time constant (~1.5 s to vanish)

# --- Drawing ------------------------------------------------------------------------------------

BLUE = (255, 140, 0)              # BGR
ORANGE = (0, 165, 255)
CYAN = (255, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TARGET_DOT_LOW_PX = 13            # target dot radius at the lowest z: bigger dot = closer to the table
TARGET_DOT_HIGH_PX = 6            # target dot radius at the highest z

Pixel = tuple[int, int]
Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels
Target = tuple[float, float, float]  # x, y, z in mm


@dataclass
class FrameResult:
    """What the current webcam frame found; shared by tracking, publishing and drawing."""
    tracking: bool = False            # right hand seen
    inside: bool = True               # right wrist inside the work rectangle
    pinch_ratio: float | None = None  # thumb-index distance / hand size
    left_seen: bool = False
    j4_jog: int = 0                   # -1, 0, +1 from the left-hand gesture
    j5_jog: int = 0
    j6_jog: int = 0


@dataclass
class ZoomAnchor:
    """Hand and target (mm) when the zoom was anchored; the zoomed target moves relative to them."""
    hand_xy: tuple[float, float]      # hand position in the global (unzoomed) mapping
    target_xy: tuple[float, float]    # published target at that moment
    hand_z: float
    target_z: float


# --- Helpers ------------------------------------------------------------------------------------

def share_workspace_with_hand_modules() -> None:
    """Map the camera rectangle (x, y) and the hand depth (z) onto the robot workspace.

    hand_position / hand_depth read these module values at every call.
    """
    hp.WORK_X_MM = WORKSPACE_MM['x']
    hp.WORK_Y_MM = WORKSPACE_MM['y']
    hd.Z_MIN_MM, hd.Z_MAX_MM = WORKSPACE_MM['z']


def edge_depth(value: float, low: float, high: float) -> float:
    """How deep value is in the edge band of [low, high]: -1..0 at the low edge, 0 in the middle, 0..1 at the high edge."""
    band = PAN_EDGE_FRACTION * (high - low)
    if value > high - band:
        return min((value - (high - band)) / band, 1.0)
    if value < low + band:
        return -min((low + band - value) / band, 1.0)
    return 0.0


def clamp_offset(offset_mm: tuple[float, ...]) -> Target:
    """Pinch offset limited to +-PINCH_OFFSET_MAX_MM per axis."""
    x, y, z = (min(max(value, -PINCH_OFFSET_MAX_MM), PINCH_OFFSET_MAX_MM) for value in offset_mm)
    return x, y, z


def split_hands(hands: list[Hand]) -> tuple[Hand | None, Hand | None]:
    """(right, left) hand, each None if not seen.

    If MediaPipe labels both hands the same, the one on the left of the mirror image is the left hand.
    """
    if len(hands) >= 2 and hands[0].side == hands[1].side:
        leftmost, rightmost = sorted(hands[:2], key=lambda hand: hand.landmarks[hp.WRIST].x)
        return rightmost._replace(side="Right"), leftmost._replace(side="Left")
    right = next((hand for hand in hands if hand.side == "Right"), None)
    left = next((hand for hand in hands if hand.side == "Left"), None)
    return right, left


def landmark_px(landmarks, index: int, width: int, height: int) -> Pixel:
    """Pixel position of one MediaPipe landmark (landmarks are normalised to 0..1)."""
    return int(landmarks[index].x * width), int(landmarks[index].y * height)


# --- Node ---------------------------------------------------------------------------------------

class TargetAssembler(Node):

    def __init__(self):
        super().__init__('target_assembler')
        share_workspace_with_hand_modules()

        # hand tracking and filters
        self.tracker = HandTracker(hp.CAMERA_INDEX, max_hands=2)
        self.filter_x, self.filter_y = hp.OneEuro(), hp.OneEuro()
        self.depth = hd.DepthZ()
        self.gesture = wg.GestureFilter()     # left hand: J4 / J5 / J6 jog
        self.left_pinch = hp.Gripper()        # left hand: pinch toggles the zoom (same thresholds)
        self.gripper = hp.Gripper()
        self.left_pinch = hp.Gripper()        # left hand: pinch toggles the zoom (same thresholds)
        self.speed = hd.HandSpeed3()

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
        self.show_skeleton = hp.SHOW_SKELETON
        self.j4_locked = True
        self.wrist_locked = True
        self.quit_requested = False

        # zoom: anchored on the next right-hand frame, so entering it (or re-finding the hand) never jumps
        self.is_zoomed = False
        self.zoom_anchor: ZoomAnchor | None = None
        self.pan_depth = (0.0, 0.0)           # x / y edge depth of the hand (-1..1), 0 = not panning

        # pinch compensation: xyz frozen while the hand changes shape, then continued with an offset
        self.pinch_held_mm: Target | None = None          # None = the target follows the hand
        self.pinch_offset_mm: Target = (0.0, 0.0, 0.0)    # added to the measured xyz after each pinch
        self.pinch_last_mm: Target | None = None          # output of the previous frame
        self.t_pinch_update = -math.inf                   # time.monotonic() of the last pinch update
        self.t_gripper_switched = -math.inf   # time.monotonic() of the last gripper change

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

        self.create_subscription(PointStamped, '/hand/tcp_mm', self.on_robot_tcp, 1)

        self.target_pub = self.create_publisher(PointStamped, '/hand/target_mm', 1)
        self.gripper_pub = self.create_publisher(Bool, '/hand/gripper', 1)
        self.tracking_pub = self.create_publisher(Bool, '/hand/tracking', 1)
        self.j4_jog_pub = self.create_publisher(Float64, '/hand/j4_jog', 1)
        self.j5_jog_pub = self.create_publisher(Float64, '/hand/j5_jog', 1)
        self.j6_jog_pub = self.create_publisher(Float64, '/hand/j6_jog', 1)
        self.wrist_home_pub = self.create_publisher(Empty, '/hand/wrist_home', 1)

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
        rect = hp.work_rect_px(width, height)
        hp.draw_work_rect(frame, rect)

        right, left = split_hands(hands)
        result = FrameResult()
        if right is not None:
            self.track_right_hand(right, frame, rect, now, result)
        else:
            self.speed.stop()
            self.zoom_anchor = None                  # re-anchor where the hand comes back: no jump
            self.pan_depth = (0.0, 0.0)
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
        if now - self.t_right_seen > hp.LOST_RESET_S:
            self.reset_right_hand_filters()          # hand was away: old filter state is meaningless
        frame_dt = now - self.t_right_seen
        self.t_right_seen = now
        result.tracking = True

        raw_px = (landmarks[hp.WRIST].x * width, landmarks[hp.WRIST].y * height)
        filtered_px = (self.filter_x(raw_px[0], now), self.filter_y(raw_px[1], now))
        x, y, result.inside = hp.px_to_robot(*filtered_px, rect)
        z = self.depth.update(landmarks, width, height, now)
        if self.is_zoomed:
            self.pan_zoom_window(x, y, frame_dt)
            self.anchor_zoom_if_needed(x, y, z)
            x, y = self.zoomed_xy(x, y)
            z = self.zoomed_z(z)
        self.speed.update(x, y, self.depth.z_cont, now)
        result.pinch_ratio = hp.pinch_ratio(landmarks, width, height)
        x, y, z = self.pinch_compensated_xyz((x, y, z), result.pinch_ratio, now)
        self.update_published_xyz(x, y, z)

        self.draw_right_hand_markers(frame, landmarks, raw_px, filtered_px)

    def reset_right_hand_filters(self) -> None:
        """Restart every right-hand filter from scratch."""
        self.filter_x.reset()
        self.filter_y.reset()
        self.depth.reset_filter()
        self.speed.reset()

    def pinch_compensated_xyz(self, measured_mm: Target, pinch_ratio: float | None, now: float) -> Target:
        """Position frozen while the hand changes shape for a pinch, then continued with an offset: no jump.

        The open hand is the reference shape: with the gripper open the offset fades back to 0,
        so hand motion absorbed during the holds can never accumulate.
        """
        frame_dt = now - self.t_pinch_update
        self.t_pinch_update = now
        if self.is_pinch_transition(pinch_ratio, now):
            held = self.pinch_held_mm
            if held is None:
                # previous frame's position: this frame may already contain part of the shape change
                held = self.pinch_last_mm or self.apply_pinch_offset(measured_mm)
            self.pinch_held_mm = self.pinch_last_mm = held
            return held
        if self.pinch_held_mm is not None:
            # new hand shape: continue from the held point (capped: more than a shape change = hand motion)
            self.pinch_offset_mm = clamp_offset(tuple(h - m for h, m in zip(self.pinch_held_mm, measured_mm)))
            self.pinch_held_mm = None
        elif not self.gripper.closed:
            fade = math.exp(-frame_dt / PINCH_OFFSET_FADE_S)
            self.pinch_offset_mm = clamp_offset(tuple(fade * offset for offset in self.pinch_offset_mm))
        self.pinch_last_mm = self.apply_pinch_offset(measured_mm)
        return self.pinch_last_mm

    def is_pinch_transition(self, pinch_ratio: float | None, now: float) -> bool:
        """True while the fingers move towards the other gripper state or just after a switch."""
        if now - self.t_gripper_switched < PINCH_SETTLE_S:
            return True
        if pinch_ratio is None:
            return False
        if self.gripper.closed:
            return pinch_ratio > PINCH_HOLD_RATIO_CLOSED
        return pinch_ratio < PINCH_HOLD_RATIO_OPEN

    def apply_pinch_offset(self, measured_mm: Target) -> Target:
        """Measured position plus the pinch offset, kept inside the workspace."""
        x, y, z = (min(max(value + offset, low), high) for value, offset, (low, high)
                   in zip(measured_mm, self.pinch_offset_mm, (WORKSPACE_MM[axis] for axis in 'xyz')))
        return x, y, z

    def update_published_xyz(self, x: float, y: float, z: float) -> None:
        """Accept the new position only past the dead bands, so hand jitter is not published."""
        # in zoom the jitter is already divided by ZOOM_SCALE: a full dead band would waste the precision
        min_change_mm = hp.MIN_CHANGE_MM / ZOOM_SCALE if self.is_zoomed else hp.MIN_CHANGE_MM
        if self.pub_xy is None or math.dist((x, y), self.pub_xy) >= min_change_mm:
            self.pub_xy = (x, y)
        if not self.depth.locked and (not self.z_started or z != self.pub_z):
            self.pub_z, self.z_started = z, True     # the z dead band is already inside DepthZ

    def anchor_zoom_if_needed(self, hand_x: float, hand_y: float, hand_z: float) -> None:
        """Anchor the zoom at the current hand and target, so entering it (or re-finding the hand) never jumps."""
        if self.zoom_anchor is not None:
            return
        # the published target already contains the pinch offset, added again after the zoom: remove it here
        pub_x, pub_y = self.pub_xy or (hand_x, hand_y)
        pub_z = self.pub_z if self.pub_z is not None else hand_z
        offset_x, offset_y, offset_z = self.pinch_offset_mm
        self.zoom_anchor = ZoomAnchor(hand_xy=(hand_x, hand_y), target_xy=(pub_x - offset_x, pub_y - offset_y),
                                      hand_z=hand_z, target_z=pub_z - offset_z)

    def zoomed_z(self, z: float) -> float:
        """Global hand z -> zoomed target z: hand motion since the anchor divided by ZOOM_SCALE_Z."""
        if self.zoom_anchor is None:
            return z
        zoomed = self.zoom_anchor.target_z + (z - self.zoom_anchor.hand_z) / ZOOM_SCALE_Z
        return min(max(zoomed, hd.Z_MIN_MM), hd.Z_MAX_MM)

    def zoomed_xy(self, x: float, y: float) -> tuple[float, float]:
        """Global hand xy -> zoomed target xy: hand motion since the anchor divided by ZOOM_SCALE."""
        if self.zoom_anchor is None:
            return x, y
        hand_x0, hand_y0 = self.zoom_anchor.hand_xy
        target_x0, target_y0 = self.zoom_anchor.target_xy
        zoomed_x = target_x0 + (x - hand_x0) / ZOOM_SCALE
        zoomed_y = target_y0 + (y - hand_y0) / ZOOM_SCALE
        (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
        return min(max(zoomed_x, x_min), x_max), min(max(zoomed_y, y_min), y_max)

    def pan_zoom_window(self, hand_x: float, hand_y: float, frame_dt: float) -> None:
        """Hand in the edge band of the box: slide the zoom window that way (deeper = faster)."""
        (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
        self.pan_depth = (edge_depth(hand_x, x_min, x_max), edge_depth(hand_y, y_min, y_max))
        if self.zoom_anchor is None:
            return                                   # anchored this frame: nothing to slide yet
        step_mm = V_PAN_MAX_MM_S * min(frame_dt, PAN_MAX_DT_S)
        target_x0, target_y0 = self.zoom_anchor.target_xy
        self.zoom_anchor.target_xy = (
            min(max(target_x0 + self.pan_depth[0] * step_mm, x_min), x_max),
            min(max(target_y0 + self.pan_depth[1] * step_mm, y_min), y_max))

    # --- Left hand: J4 / J5 / J6 gestures -------------------------------------------------------

    def track_left_hand(self, hand: Hand, width: int, height: int, now: float,
                        result: FrameResult) -> None:
        """Zoom toggle from the left pinch, else J4 / J5 / J6 jog from the gesture (0 while locked)."""
        if now - self.t_left_seen > hp.LOST_RESET_S:
            self.gesture.reset()
        self.t_left_seen = now
        result.left_seen = True

        # pinch: the zoom toggles only when it closes (open -> closed), opening does nothing
        # middle folded = a jog gesture (fist): there the thumb touches the index, it is not a pinch
        landmarks = hand.landmarks
        is_jog_hand = wg.folded(landmarks, wg.MIDDLE)
        ratio = hp.PINCH_OPEN + 1.0 if is_jog_hand else hp.pinch_ratio(landmarks, width, height)
        was_pinched = self.left_pinch.closed
        is_pinched = self.left_pinch.update(ratio)
        if is_pinched and not was_pinched:
            self.toggle_zoom()                       # same as key 1: re-anchors, no jump
        if is_pinched:
            self.gesture.update(None, now)           # no wrist jog while pinching
            return

        gesture = self.gesture.update(wg.classify(hand.landmarks), now)
        jog = wg.jog_directions(gesture)
        if not self.j4_locked:
            result.j4_jog = jog["j4"]
        if not self.wrist_locked:
            result.j5_jog, result.j6_jog = jog["j5"], jog["j6"]

    # --- Gripper, target, publishing ------------------------------------------------------------

    def update_gripper(self, pinch_ratio: float | None, now: float) -> None:
        """Open / close from the pinch; log only the changes."""
        closed = self.gripper.update(pinch_ratio)
        if closed == self.pub_closed:
            return
        self.get_logger().info(f"Gripper: {'CLOSE' if closed else 'OPEN'}")
        self.pub_closed = closed
        self.t_gripper_switched = now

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
        # wrist: J4 / J5 / J6 jog every frame (0 = stop)
        self.j4_jog_pub.publish(Float64(data=float(result.j4_jog)))
        self.j5_jog_pub.publish(Float64(data=float(result.j5_jog)))
        self.j6_jog_pub.publish(Float64(data=float(result.j6_jog)))

    def publish_target(self, target_mm: Target) -> None:
        """Hand target as a stamped point in mm."""
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = FRAME_ID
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
        self.draw_zoom_region(frame, rect)
        target_px = self.draw_target(frame, rect, target) if target is not None else None
        robot_z = self.draw_robot_tcp(frame, rect, target, target_px, now)
        hd.draw_z_gauge(frame, rect, self.pub_z, robot_z, self.depth)
        self.draw_hand_status(frame, result, limit, now)
        self.draw_gesture_status(frame, result)
        self.draw_feedback_label(frame, now)

    def draw_right_hand_markers(self, frame: np.ndarray, landmarks, raw_px: tuple[float, float],
                                filtered_px: tuple[float, float]) -> None:
        """Raw wrist (grey), filtered wrist (white ring) and the pinch line."""
        height, width = frame.shape[:2]
        cv2.circle(frame, (int(raw_px[0]), int(raw_px[1])), 4, hp.GREY, -1)
        cv2.circle(frame, (int(filtered_px[0]), int(filtered_px[1])), 7, hp.WHITE, 2)
        pinch_colour = hp.RED if self.gripper.closed else hp.YELLOW
        cv2.line(frame, landmark_px(landmarks, hp.THUMB_TIP, width, height),
                 landmark_px(landmarks, hp.INDEX_TIP, width, height), pinch_colour, 2)

    def draw_zoom_region(self, frame: np.ndarray, rect: Rect) -> None:
        """In zoom: the robot area the whole screen box now covers (cyan) and the zoom label."""
        if not self.is_zoomed:
            return
        cv2.putText(frame, f"ZOOM x{ZOOM_SCALE:.0f} (1)", (rect[0] + 6, rect[3] - 10), FONT, 0.6, CYAN, 2)
        if self.zoom_anchor is None:
            return                                   # anchored on the next right-hand frame
        (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
        corner_a = hp.robot_to_px(*self.zoomed_xy(x_min, y_min), rect)
        corner_b = hp.robot_to_px(*self.zoomed_xy(x_max, y_max), rect)
        cv2.rectangle(frame, corner_a, corner_b, CYAN, 1)
        self.draw_pan_band(frame, rect)

    def draw_pan_band(self, frame: np.ndarray, rect: Rect) -> None:
        """Inner border of the edge band (thin) and the side the window is sliding towards (thick)."""
        (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
        band_x = PAN_EDGE_FRACTION * (x_max - x_min)
        band_y = PAN_EDGE_FRACTION * (y_max - y_min)
        cv2.rectangle(frame, hp.robot_to_px(x_min + band_x, y_min + band_y, rect),
                      hp.robot_to_px(x_max - band_x, y_max - band_y, rect), CYAN, 1)
        depth_x, depth_y = self.pan_depth
        if depth_x:
            edge_x = x_max if depth_x > 0 else x_min
            cv2.line(frame, hp.robot_to_px(edge_x, y_min, rect), hp.robot_to_px(edge_x, y_max, rect), CYAN, 4)
        if depth_y:
            edge_y = y_max if depth_y > 0 else y_min
            cv2.line(frame, hp.robot_to_px(x_min, edge_y, rect), hp.robot_to_px(x_max, edge_y, rect), CYAN, 4)

    def draw_target(self, frame: np.ndarray, rect: Rect, target: Target) -> Pixel:
        """Target dot: size shows z, colour shows the gripper. Returns its pixel position."""
        x, y, z = target
        target_px = hp.robot_to_px(x, y, rect)
        z_fraction = (z - hd.Z_MIN_MM) / max(hd.Z_MAX_MM - hd.Z_MIN_MM, 1e-6)
        radius = int(TARGET_DOT_LOW_PX + (TARGET_DOT_HIGH_PX - TARGET_DOT_LOW_PX) * z_fraction)
        cv2.circle(frame, target_px, radius, hp.RED if self.pub_closed else hp.GREEN, -1)
        return target_px

    def draw_robot_tcp(self, frame: np.ndarray, rect: Rect, target: Target | None,
                       target_px: Pixel | None, now: float) -> float | None:
        """Blue robot dot, line to the target and tracking error. Returns the robot z (None if stale)."""
        tcp = self.fresh_robot_tcp(now)
        if tcp is None:
            return None
        robot_px = hp.robot_to_px(tcp[0], tcp[1], rect)
        cv2.circle(frame, robot_px, 7, BLUE, -1)
        if target is not None and target_px is not None:
            cv2.line(frame, robot_px, target_px, BLUE, 1)
            error_mm = math.dist(target, tcp)
            cv2.putText(frame, f"robot x{tcp[0]:.0f} y{tcp[1]:.0f} z{tcp[2]:.0f}  error {error_mm:.0f} mm",
                        (rect[0] + 6, rect[1] + 20), FONT, 0.45, BLUE, 1)
        return tcp[2]

    def draw_hand_status(self, frame: np.ndarray, result: FrameResult, limit: str, now: float) -> None:
        """Position, speed, gripper and fps panel, the z value and the active arm limit."""
        if self.pub_xy is None or self.pub_z is None:
            cv2.putText(frame, "waiting for a hand...", (10, 24), FONT, 0.6, hp.YELLOW, 2)
        else:
            fps = 1.0 / max(now - self.t_prev, 1e-6)
            hp.draw_status(frame, *self.pub_xy, self.speed.v, 0.0, self.pub_closed,
                           result.pinch_ratio, result.tracking, result.inside, fps)
            is_pinch_held = self.pinch_held_mm is not None
            z_colour = hp.YELLOW if self.depth.locked or is_pinch_held else hp.WHITE
            offset_x, offset_y, offset_z = self.pinch_offset_mm
            z_text = f"z {self.pub_z:6.1f} mm  (pinch offset {offset_x:+.0f} {offset_y:+.0f} {offset_z:+.0f})"
            if is_pinch_held:
                z_text += "  HELD: pinch"
            cv2.putText(frame, z_text, (200, 48), FONT, 0.6, z_colour, 2)
        if limit:
            cv2.putText(frame, f"LIMIT: {limit}", (200, 72), FONT, 0.6, ORANGE, 2)

    def draw_gesture_status(self, frame: np.ndarray, result: FrameResult) -> None:
        """Left-hand line: active jog, the gesture seen and the lock states."""
        jogs = [f"{joint} {'+' if jog > 0 else '-'}"
                for joint, jog in (("J4", result.j4_jog), ("J5", result.j5_jog), ("J6", result.j6_jog))
                if jog]
        text = f"LEFT: {', '.join(jogs) or 'wrist hold'}  (gesture {self.gesture.raw or '-'})"
        colour = hp.GREEN if jogs else hp.WHITE
        locks = [name for name, locked in (("J4 (J)", self.j4_locked), ("J5/J6 (W)", self.wrist_locked))
                 if locked]
        if locks:
            text, colour = text + f"  LOCKED {' '.join(locks)}", hp.YELLOW
        elif not result.left_seen:
            text, colour = text + "  no left hand", hp.YELLOW
        cv2.putText(frame, text, (10, 116), FONT, 0.55, colour, 2)

    def draw_feedback_label(self, frame: np.ndarray, now: float) -> None:
        """Bottom-right label: is the robot position arriving?"""
        height, width = frame.shape[:2]
        if self.fresh_robot_tcp(now) is not None:
            text, colour = "robot feedback OK", hp.GREEN
        else:
            text, colour = "no robot feedback", hp.RED
        cv2.putText(frame, text, (width - 300, height - 15), FONT, 0.5, colour, 2)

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
        self.pinch_offset_mm = (0.0, 0.0, 0.0)       # R also clears an accumulated pinch offset
        self.pinch_held_mm = None
        self.pinch_last_mm = None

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
        self.is_zoomed = not self.is_zoomed
        self.zoom_anchor = None
        self.pan_depth = (0.0, 0.0)
        if self.is_zoomed:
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
