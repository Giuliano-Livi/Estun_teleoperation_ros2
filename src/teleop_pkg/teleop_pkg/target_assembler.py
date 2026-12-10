"""Hand tracking node: webcam + MediaPipe -> hand targets for the robot.

Right hand: tool position (x, y from the image, z from the hand size), gripper (pinch), J4 (hand roll).
Left hand:  tool pitch (palm tilt).

Publishes  /hand/target_mm, /hand/tracking, /hand/gripper, /hand/j4_deg, /hand/tool_pitch_deg,
           /hand/orient_tracking
Subscribes /hand/tcp_mm (robot tool position, drawn as the blue dot)

Keys: Q/Esc quit, R reset filters, S skeleton, N/F z calibration near/far, Z lock z,
      L/D left palm calibration facing/down, J lock J4, W lock wrist pitch, 1 zoom (fine xy motion).
"""
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from std_msgs.msg import Bool, Float64

from teleop_pkg import hand_depth as hd
from teleop_pkg import hand_position as hp
from teleop_pkg.hand_tracker import Hand, HandTracker, draw_hands
from teleop_pkg.limits import WORKSPACE_MM, limit_target

# --- Node settings ------------------------------------------------------------------------------

RATE_HZ = 30                      # one update per webcam frame
FRAME_ID = 'estun_world'
ROBOT_FEEDBACK_TIMEOUT_S = 1.0    # robot dot hidden if /hand/tcp_mm is older than this
WINDOW_TITLE = "Target assembler (Q = quit)"

# --- Wrist gestures (from estun_hand_teleop/position_vision_node.py) ----------------------------

J4_MAX_DEG = 90.0                 # J4 reached with the hand fully turned
ROLL_DEAD_DEG = 25.0              # hand roll inside +-this -> J4 = 0 (hand edge-on)
ROLL_FULL_DEG = 70.0              # hand roll at which J4 = +-J4_MAX_DEG
J4_SIGN = 1.0                     # -1.0 to invert the J4 direction
J4_DEAD_DEG = 2.0                 # published J4 changes only by at least this
PITCH_FACING_DEG = 90.0           # left palm facing the camera -> tool horizontal
PITCH_DOWN_DEG = 0.0              # left palm facing the floor  -> tool pointing down
PITCH_DEAD_DEG = 3.0              # published pitch changes only by at least this

# --- Zoom (fine positioning) --------------------------------------------------------------------

ZOOM_SCALE = 4.0                  # hand xy motion / robot xy motion in zoom: hand jitter shrinks too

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
    orient_tracking: bool = False     # left hand is driving the tool pitch


@dataclass
class ZoomAnchor:
    """Hand and target xy (mm) when the zoom was anchored; the zoomed target moves relative to them."""
    hand_xy: tuple[float, float]      # hand position in the global (unzoomed) mapping
    target_xy: tuple[float, float]    # published target at that moment


# --- Helpers ------------------------------------------------------------------------------------

def share_workspace_with_hand_modules() -> None:
    """Map the camera rectangle (x, y) and the hand depth (z) onto the robot workspace.

    hand_position / hand_depth read these module values at every call.
    """
    hp.WORK_X_MM = WORKSPACE_MM['x']
    hp.WORK_Y_MM = WORKSPACE_MM['y']
    hd.Z_MIN_MM, hd.Z_MAX_MM = WORKSPACE_MM['z']


def roll_to_j4(roll_deg: float, dead_deg: float, full_deg: float, j4_max_deg: float) -> float:
    """Hand roll -> J4 (deg): 0 inside +-dead_deg, linear up to +-j4_max_deg at +-full_deg."""
    if abs(roll_deg) <= dead_deg:
        return 0.0
    fraction = min((abs(roll_deg) - dead_deg) / max(full_deg - dead_deg, 1e-6), 1.0)
    return math.copysign(fraction * j4_max_deg, roll_deg)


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
        self.roll = hd.HandRoll(self.depth)   # right hand: J4
        self.tilt = hd.PalmTilt()             # left hand: tool pitch
        self.gripper = hp.Gripper()
        self.speed = hd.HandSpeed3()

        # timing (0 -> the filters are reset on the first hand frame, that's intended)
        self.t_right_seen = 0.0
        self.t_left_seen = 0.0
        self.t_prev = time.monotonic()

        # last published values: each one changes only past its dead band
        self.pub_xy: tuple[float, float] | None = None   # mm
        self.pub_z: float | None = None                  # mm
        self.pub_closed = False
        self.pub_j4 = 0.0
        self.pub_pitch = PITCH_DOWN_DEG
        self.z_started = self.j4_started = self.pitch_started = False

        # user switches (J4 and wrist start locked: unlock with J / W once the hands are in view)
        self.show_skeleton = hp.SHOW_SKELETON
        self.j4_locked = True
        self.wrist_locked = True
        self.quit_requested = False

        # zoom: anchored on the next right-hand frame, so entering it (or re-finding the hand) never jumps
        self.is_zoomed = False
        self.zoom_anchor: ZoomAnchor | None = None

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
            ord("l"): self.calibrate_palm_facing,
            ord("d"): self.calibrate_palm_down,
            ord("j"): self.toggle_j4_lock,
            ord("w"): self.toggle_wrist_lock,
            ord("1"): self.toggle_zoom,
        }

        self.create_subscription(PointStamped, '/hand/tcp_mm', self.on_robot_tcp, 1)

        self.target_pub = self.create_publisher(PointStamped, '/hand/target_mm', 1)
        self.gripper_pub = self.create_publisher(Bool, '/hand/gripper', 1)
        self.tracking_pub = self.create_publisher(Bool, '/hand/tracking', 1)
        self.j4_pub = self.create_publisher(Float64, '/hand/j4_deg', 1)
        self.pitch_pub = self.create_publisher(Float64, '/hand/tool_pitch_deg', 1)
        self.orient_tracking_pub = self.create_publisher(Bool, '/hand/orient_tracking', 1)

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
        if left is not None:
            self.track_left_hand(left, width, height, now, result)
        if self.show_skeleton:
            draw_hands(frame, [hand for hand in (right, left) if hand is not None],
                       {"Right": "POSITION", "Left": "WRIST"})

        self.update_gripper(result.pinch_ratio)
        target, limit = self.limited_target()
        self.publish(result, target)

        self.draw_interface(frame, rect, result, target, limit, now)
        self.t_prev = now
        cv2.imshow(WINDOW_TITLE, frame)
        self.handle_key(cv2.waitKey(1) & 0xFF)

    # --- Right hand: position, z, pinch, J4 -----------------------------------------------------

    def track_right_hand(self, hand: Hand, frame: np.ndarray, rect: Rect, now: float,
                         result: FrameResult) -> None:
        """Update x, y, z, J4 and the pinch ratio from the right hand."""
        landmarks = hand.landmarks
        height, width = frame.shape[:2]
        if now - self.t_right_seen > hp.LOST_RESET_S:
            self.reset_right_hand_filters()          # hand was away: old filter state is meaningless
        self.t_right_seen = now
        result.tracking = True

        raw_px = (landmarks[hp.WRIST].x * width, landmarks[hp.WRIST].y * height)
        filtered_px = (self.filter_x(raw_px[0], now), self.filter_y(raw_px[1], now))
        x, y, result.inside = hp.px_to_robot(*filtered_px, rect)
        if self.is_zoomed:
            x, y = self.zoomed_xy(x, y)
        z = self.depth.update(landmarks, width, height, now)
        self.speed.update(x, y, self.depth.z_cont, now)
        self.update_published_xyz(x, y, z)

        roll = self.roll.update(landmarks, width, height, now)
        if not self.j4_locked and roll is not None:
            self.update_published_j4(roll)

        result.pinch_ratio = hp.pinch_ratio(landmarks, width, height)
        self.draw_right_hand_markers(frame, landmarks, raw_px, filtered_px)

    def reset_right_hand_filters(self) -> None:
        """Restart every right-hand filter from scratch."""
        self.roll.reset_filter()
        self.j4_started = False
        self.filter_x.reset()
        self.filter_y.reset()
        self.depth.reset_filter()
        self.speed.reset()

    def update_published_xyz(self, x: float, y: float, z: float) -> None:
        """Accept the new position only past the dead bands, so hand jitter is not published."""
        # in zoom the jitter is already divided by ZOOM_SCALE: a full dead band would waste the precision
        min_change_mm = hp.MIN_CHANGE_MM / ZOOM_SCALE if self.is_zoomed else hp.MIN_CHANGE_MM
        if self.pub_xy is None or math.dist((x, y), self.pub_xy) >= min_change_mm:
            self.pub_xy = (x, y)
        if not self.depth.locked and (not self.z_started or z != self.pub_z):
            self.pub_z, self.z_started = z, True     # the z dead band is already inside DepthZ

    def zoomed_xy(self, x: float, y: float) -> tuple[float, float]:
        """Global hand xy -> zoomed target xy: hand motion since the anchor divided by ZOOM_SCALE."""
        if self.zoom_anchor is None:
            self.zoom_anchor = ZoomAnchor(hand_xy=(x, y), target_xy=self.pub_xy or (x, y))
        hand_x0, hand_y0 = self.zoom_anchor.hand_xy
        target_x0, target_y0 = self.zoom_anchor.target_xy
        zoomed_x = target_x0 + (x - hand_x0) / ZOOM_SCALE
        zoomed_y = target_y0 + (y - hand_y0) / ZOOM_SCALE
        (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
        return min(max(zoomed_x, x_min), x_max), min(max(zoomed_y, y_min), y_max)

    def update_published_j4(self, roll_deg: float) -> None:
        """Hand roll -> J4, accepted only past the dead band."""
        j4 = J4_SIGN * roll_to_j4(roll_deg, ROLL_DEAD_DEG, ROLL_FULL_DEG, J4_MAX_DEG)
        neutral_changed = (j4 == 0.0) != (self.pub_j4 == 0.0)    # always publish entering / leaving 0
        if not self.j4_started or abs(j4 - self.pub_j4) >= J4_DEAD_DEG or neutral_changed:
            self.pub_j4, self.j4_started = j4, True

    # --- Left hand: tool pitch ------------------------------------------------------------------

    def track_left_hand(self, hand: Hand, width: int, height: int, now: float,
                        result: FrameResult) -> None:
        """Update the tool pitch from the left palm tilt; held while locked or the palm is turned."""
        if now - self.t_left_seen > hp.LOST_RESET_S:
            self.tilt.reset_filter()
            self.pitch_started = False
        self.t_left_seen = now
        result.left_seen = True

        tilt = self.tilt.update(hand.landmarks, width, height, now)
        if self.wrist_locked or self.tilt.turned or tilt is None:
            return
        result.orient_tracking = True
        pitch = PITCH_FACING_DEG + tilt * (PITCH_DOWN_DEG - PITCH_FACING_DEG)
        if not self.pitch_started or abs(pitch - self.pub_pitch) >= PITCH_DEAD_DEG:
            self.pub_pitch, self.pitch_started = pitch, True

    # --- Gripper, target, publishing ------------------------------------------------------------

    def update_gripper(self, pinch_ratio: float | None) -> None:
        """Open / close from the pinch; log only the changes."""
        closed = self.gripper.update(pinch_ratio)
        if closed == self.pub_closed:
            return
        self.get_logger().info(f"Gripper: {'CLOSE' if closed else 'OPEN'}")
        self.pub_closed = closed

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
        # wrist: J4 only while the right hand drives it, pitch only while the left hand drives it
        if result.tracking and self.j4_started and not self.j4_locked:
            self.j4_pub.publish(Float64(data=float(self.pub_j4)))
        if result.orient_tracking:
            self.pitch_pub.publish(Float64(data=float(self.pub_pitch)))
        self.orient_tracking_pub.publish(Bool(data=result.orient_tracking))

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
        self.draw_j4_status(frame)
        self.draw_pitch_status(frame, result.left_seen)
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
            z_colour = hp.YELLOW if self.depth.locked else hp.WHITE
            cv2.putText(frame, f"z {self.pub_z:6.1f} mm", (200, 48), FONT, 0.6, z_colour, 2)
        if limit:
            cv2.putText(frame, f"LIMIT: {limit}", (200, 72), FONT, 0.6, ORANGE, 2)

    def draw_j4_status(self, frame: np.ndarray) -> None:
        """Right-hand line: commanded J4, hand roll and lock state."""
        roll = self.roll.roll
        text = f"RIGHT: J4 {self.pub_j4:5.0f} deg"
        if roll is not None:
            text += f"  (hand roll {roll:4.0f} deg)"
        colour = hp.WHITE
        if self.j4_locked:
            text, colour = text + "  LOCKED (J)", hp.YELLOW
        elif roll is not None and abs(roll) <= ROLL_DEAD_DEG:
            text += "  neutral"
        cv2.putText(frame, text, (10, 140), FONT, 0.55, colour, 2)

    def draw_pitch_status(self, frame: np.ndarray, left_seen: bool) -> None:
        """Left-hand line: commanded pitch, palm tilt, why it is held and the calibration hint."""
        tilt = self.tilt.tilt
        text = f"LEFT: pitch {self.pub_pitch:4.0f} deg"
        if tilt is not None:
            text += f"  (palm tilt {tilt * 100:3.0f}%)"
        colour = hp.WHITE
        if self.wrist_locked:
            text, colour = text + "  LOCKED (W)", hp.YELLOW
        elif not left_seen:
            text, colour = text + "  no left hand: held", hp.YELLOW
        elif self.tilt.turned:
            text, colour = text + "  palm turned: held", hp.YELLOW
        if self.tilt.down is None:
            text += "  (calibrate: L facing, D down)"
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
        self.tilt.reset_filter()
        self.roll.reset_filter()
        self.depth.reset_filter()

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

    def calibrate_palm_facing(self) -> None:
        self.tilt.set_front()
        if self.tilt.front:
            self.get_logger().info(f"Left tilt calibration: PALM FACING aspect = {self.tilt.front:.2f} (saved)")

    def calibrate_palm_down(self) -> None:
        self.tilt.set_down()
        if self.tilt.down:
            self.get_logger().info(f"Left tilt calibration: PALM DOWN aspect = {self.tilt.down:.2f} (saved)")

    def toggle_zoom(self) -> None:
        self.is_zoomed = not self.is_zoomed
        self.zoom_anchor = None
        if self.is_zoomed:
            self.get_logger().info(f"Zoom ON: xy motion / {ZOOM_SCALE:.0f} around the current target")
        else:
            self.get_logger().info("Zoom OFF: back to the global workspace (robot re-approaches slowly)")

    def toggle_j4_lock(self) -> None:
        self.j4_locked = not self.j4_locked
        state = f"LOCKED at {self.pub_j4:.0f} deg" if self.j4_locked else "free"
        self.get_logger().info(f"J4 {state}")

    def toggle_wrist_lock(self) -> None:
        self.wrist_locked = not self.wrist_locked
        state = f"LOCKED at {self.pub_pitch:.0f} deg" if self.wrist_locked else "free"
        self.get_logger().info(f"Wrist {state}")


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
