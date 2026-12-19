"""Everything target_assembler draws on top of the camera image (OpenCV)."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from teleop_pkg.lib.gestures import INDEX_TIP, PINCH_CLOSE, PINCH_OPEN, THUMB_TIP
from teleop_pkg.lib.hand_depth import Z_MAX_MM, Z_MIN_MM, DepthZ
from teleop_pkg.lib.workspace import WORKSPACE_MM, Rect, px_to_robot, robot_to_px
from teleop_pkg.lib.zoom import ZOOM_SCALE, ZoomWindow, pan_band_mm

# --- Style --------------------------------------------------------------------------------------

GREEN = (0, 200, 0)               # BGR
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)
GREY = (160, 160, 160)
BLUE = (255, 140, 0)
ORANGE = (0, 165, 255)
CYAN = (255, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TARGET_DOT_LOW_PX = 13            # target dot radius at the lowest z: bigger dot = closer to the table
TARGET_DOT_HIGH_PX = 6            # target dot radius at the highest z

Pixel = tuple[int, int]
Target = tuple[float, float, float]  # x, y, z in mm


@dataclass
class HandStatus:
    """Values shown in the top-left status panel."""
    target_xy: tuple[float, float]
    z: float
    hand_speed: float                 # mm/s
    is_gripper_closed: bool
    pinch_ratio: float | None
    is_tracking: bool
    is_inside: bool                   # right wrist inside the work rectangle
    fps: float
    is_z_locked: bool
    pinch_offset: Target
    is_pinch_held: bool


def landmark_px(landmarks, index: int, width: int, height: int) -> Pixel:
    """Pixel position of one MediaPipe landmark (landmarks are normalised to 0..1)."""
    return int(landmarks[index].x * width), int(landmarks[index].y * height)


# --- Workspace ----------------------------------------------------------------------------------

def draw_work_rect(frame: np.ndarray, rect: Rect) -> None:
    """Green work rectangle with its corners labelled in robot coordinates."""
    x0, y0, x1, y1 = rect
    cv2.rectangle(frame, (x0, y0), (x1, y1), GREEN, 2)
    for (px, py), (dx, dy) in (((x0, y0), (4, -6)), ((x1, y0), (-110, -6)),
                               ((x0, y1), (4, 16)), ((x1, y1), (-110, 16))):
        robot_x, robot_y, _ = px_to_robot(px, py, rect)
        cv2.putText(frame, f"x{robot_x:.0f} y{robot_y:.0f}", (px + dx, py + dy), FONT, 0.45, GREEN, 1)


def draw_zoom_region(frame: np.ndarray, rect: Rect, zoom: ZoomWindow) -> None:
    """In zoom: the robot area the whole screen box now covers (cyan) and the zoom label."""
    if not zoom.is_on:
        return
    cv2.putText(frame, f"ZOOM x{ZOOM_SCALE:.0f} (1)", (rect[0] + 6, rect[3] - 10), FONT, 0.6, CYAN, 2)
    if zoom.anchor is None:
        return                                       # anchored on the next right-hand frame
    (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
    corner_a = robot_to_px(*zoom.map_xy(x_min, y_min), rect)
    corner_b = robot_to_px(*zoom.map_xy(x_max, y_max), rect)
    cv2.rectangle(frame, corner_a, corner_b, CYAN, 1)
    draw_pan_band(frame, rect, zoom.pan_depth)


def draw_pan_band(frame: np.ndarray, rect: Rect, pan_depth: tuple[float, float]) -> None:
    """Inner border of the edge band (thin) and the side the window is sliding towards (thick)."""
    (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
    band_x, band_y = pan_band_mm()
    cv2.rectangle(frame, robot_to_px(x_min + band_x, y_min + band_y, rect),
                  robot_to_px(x_max - band_x, y_max - band_y, rect), CYAN, 1)
    depth_x, depth_y = pan_depth
    if depth_x:
        edge_x = x_max if depth_x > 0 else x_min
        cv2.line(frame, robot_to_px(edge_x, y_min, rect), robot_to_px(edge_x, y_max, rect), CYAN, 4)
    if depth_y:
        edge_y = y_max if depth_y > 0 else y_min
        cv2.line(frame, robot_to_px(x_min, edge_y, rect), robot_to_px(x_max, edge_y, rect), CYAN, 4)


# --- Hand, target and robot ---------------------------------------------------------------------

def draw_right_hand_markers(frame: np.ndarray, landmarks, raw_px: tuple[float, float],
                            filtered_px: tuple[float, float], is_gripper_closed: bool) -> None:
    """Raw wrist (grey), filtered wrist (white ring) and the pinch line."""
    height, width = frame.shape[:2]
    cv2.circle(frame, (int(raw_px[0]), int(raw_px[1])), 4, GREY, -1)
    cv2.circle(frame, (int(filtered_px[0]), int(filtered_px[1])), 7, WHITE, 2)
    pinch_colour = RED if is_gripper_closed else YELLOW
    cv2.line(frame, landmark_px(landmarks, THUMB_TIP, width, height),
             landmark_px(landmarks, INDEX_TIP, width, height), pinch_colour, 2)


def draw_target(frame: np.ndarray, rect: Rect, target: Target, is_gripper_closed: bool) -> Pixel:
    """Target dot: size shows z, colour shows the gripper. Returns its pixel position."""
    x, y, z = target
    target_px = robot_to_px(x, y, rect)
    z_fraction = (z - Z_MIN_MM) / max(Z_MAX_MM - Z_MIN_MM, 1e-6)
    radius = int(TARGET_DOT_LOW_PX + (TARGET_DOT_HIGH_PX - TARGET_DOT_LOW_PX) * z_fraction)
    cv2.circle(frame, target_px, radius, RED if is_gripper_closed else GREEN, -1)
    return target_px


def draw_robot_tcp(frame: np.ndarray, rect: Rect, tcp: Target, target: Target | None,
                   target_px: Pixel | None) -> None:
    """Blue robot dot, line to the target and tracking error."""
    robot_px = robot_to_px(tcp[0], tcp[1], rect)
    cv2.circle(frame, robot_px, 7, BLUE, -1)
    if target is None or target_px is None:
        return
    cv2.line(frame, robot_px, target_px, BLUE, 1)
    error_mm = math.dist(target, tcp)
    cv2.putText(frame, f"robot x{tcp[0]:.0f} y{tcp[1]:.0f} z{tcp[2]:.0f}  error {error_mm:.0f} mm",
                (rect[0] + 6, rect[1] + 20), FONT, 0.45, BLUE, 1)


def draw_z_gauge(frame: np.ndarray, rect: Rect, z_hand: float | None, z_robot: float | None,
                 depth: DepthZ) -> None:
    """Vertical gauge right of the work rectangle: white = hand z, blue = robot z, plus the depth state."""
    x1, y0, y1 = rect[2], rect[1], rect[3]
    gauge_x = min(x1 + 18, frame.shape[1] - 30)
    cv2.rectangle(frame, (gauge_x, y0), (gauge_x + 12, y1), GREY, 1)

    def z_to_py(z: float) -> int:
        return int(y1 - (z - Z_MIN_MM) / (Z_MAX_MM - Z_MIN_MM) * (y1 - y0))

    cv2.putText(frame, f"z{Z_MAX_MM:.0f}", (gauge_x - 8, y0 - 6), FONT, 0.4, GREY, 1)
    cv2.putText(frame, f"z{Z_MIN_MM:.0f}", (gauge_x - 8, y1 + 14), FONT, 0.4, GREY, 1)
    if z_robot is not None:
        cv2.rectangle(frame, (gauge_x + 1, z_to_py(z_robot) - 2), (gauge_x + 11, z_to_py(z_robot) + 2), BLUE, -1)
    if z_hand is not None:
        colour = YELLOW if depth.locked else WHITE
        cv2.line(frame, (gauge_x - 6, z_to_py(z_hand)), (gauge_x + 18, z_to_py(z_hand)), colour, 2)
    if depth.size:
        tilt_text = f"  upright {depth.facing:.2f}" if depth.aspect_front else "  tilt check OFF: press N / F"
        lock_text = "  Z LOCKED" if depth.locked else ""
        size_text = f"length {depth.size:.0f}px  near {depth.near:.0f} far {depth.far:.0f}"
        cv2.putText(frame, size_text + tilt_text + lock_text,
                    (rect[0], y1 + 30), FONT, 0.45, YELLOW if depth.locked else GREY, 1)
    if depth.turned:
        cv2.putText(frame, "PALM TILTED: z held, keep the fingers pointing up",
                    (rect[0], y1 + 50), FONT, 0.5, YELLOW, 2)


# --- Text panels --------------------------------------------------------------------------------

def draw_waiting_for_hand(frame: np.ndarray) -> None:
    cv2.putText(frame, "waiting for a hand...", (10, 24), FONT, 0.6, YELLOW, 2)


def draw_hand_status(frame: np.ndarray, status: HandStatus) -> None:
    """Target, gripper, tracking state, hand speed, z with the pinch offset, pinch ratio and fps."""
    x, y = status.target_xy
    grip_text, grip_colour = ("CLOSED", RED) if status.is_gripper_closed else ("OPEN", GREEN)
    cv2.putText(frame, f"TARGET  x {x:6.1f}  y {y:6.1f} mm", (10, 24), FONT, 0.6, WHITE, 2)
    cv2.putText(frame, f"GRIPPER {grip_text}", (10, 48), FONT, 0.6, grip_colour, 2)
    cv2.putText(frame, f"hand {status.hand_speed:5.0f} mm/s", (10, 92), FONT, 0.55, WHITE, 2)
    if not status.is_tracking:
        state, colour = "no hand: holding last target", RED
    elif not status.is_inside:
        state, colour = "wrist outside the rectangle: target on the border", YELLOW
    else:
        state, colour = "tracking", GREEN
    cv2.putText(frame, state, (10, 70), FONT, 0.55, colour, 2)
    ratio_text = f"{status.pinch_ratio:.2f}" if status.pinch_ratio is not None else "-"
    cv2.putText(frame, f"pinch {ratio_text} (close <{PINCH_CLOSE} open >{PINCH_OPEN})   FPS {status.fps:.0f}",
                (10, frame.shape[0] - 15), FONT, 0.5, GREY, 1)

    offset_x, offset_y, offset_z = status.pinch_offset
    z_text = f"z {status.z:6.1f} mm  (pinch offset {offset_x:+.0f} {offset_y:+.0f} {offset_z:+.0f})"
    if status.is_pinch_held:
        z_text += "  HELD: pinch"
    z_colour = YELLOW if status.is_z_locked or status.is_pinch_held else WHITE
    cv2.putText(frame, z_text, (200, 48), FONT, 0.6, z_colour, 2)


def draw_limit(frame: np.ndarray, limit: str) -> None:
    """Active arm limit (elbow stretched / arm folded), if any."""
    if limit:
        cv2.putText(frame, f"LIMIT: {limit}", (200, 72), FONT, 0.6, ORANGE, 2)


def draw_gesture_status(frame: np.ndarray, jogs: dict[str, int], raw_gesture: str | None,
                        is_j4_locked: bool, is_wrist_locked: bool, is_left_seen: bool) -> None:
    """Left-hand line: active jog, the gesture seen and the lock states."""
    active = [f"{joint.upper()} {'+' if jog > 0 else '-'}" for joint, jog in jogs.items() if jog]
    text = f"LEFT: {', '.join(active) or 'wrist hold'}  (gesture {raw_gesture or '-'})"
    colour = GREEN if active else WHITE
    locks = [name for name, is_locked in (("J4 (J)", is_j4_locked), ("J5/J6 (W)", is_wrist_locked))
             if is_locked]
    if locks:
        text, colour = text + f"  LOCKED {' '.join(locks)}", YELLOW
    elif not is_left_seen:
        text, colour = text + "  no left hand", YELLOW
    cv2.putText(frame, text, (10, 116), FONT, 0.55, colour, 2)


def draw_feedback_label(frame: np.ndarray, is_feedback_ok: bool) -> None:
    """Bottom-right label: is the robot position arriving?"""
    height, width = frame.shape[:2]
    text, colour = ("robot feedback OK", GREEN) if is_feedback_ok else ("no robot feedback", RED)
    cv2.putText(frame, text, (width - 300, height - 15), FONT, 0.5, colour, 2)
