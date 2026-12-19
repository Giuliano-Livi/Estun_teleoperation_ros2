"""Workspace mapping, zoom and pinch lock. No ROS, no camera needed."""
import math

from teleop_pkg.lib.pinch_lock import PINCH_OFFSET_MAX_MM, PINCH_SETTLE_S, PinchLock
from teleop_pkg.lib.workspace import WORKSPACE_MM, limit_target, px_to_robot, robot_to_px, work_rect_px
from teleop_pkg.lib.zoom import V_PAN_MAX_MM_S, ZOOM_SCALE, ZoomWindow

FRAME_DT_S = 1.0 / 30.0            # camera frame period
OPEN_RATIO = 1.0                   # pinch ratio of an open hand (well above every threshold)
CLOSED_RATIO = 0.1                 # pinch ratio of a firm pinch


# --- Workspace ----------------------------------------------------------------------------------

def test_rectangle_corners_map_to_workspace_corners():
    rect = work_rect_px(640, 480)
    x, y, is_inside = px_to_robot(rect[0], rect[1], rect)            # top-left corner
    assert is_inside
    assert (x, y) == (WORKSPACE_MM['x'][1], WORKSPACE_MM['y'][1])


def test_robot_to_px_inverts_px_to_robot():
    rect = work_rect_px(640, 480)
    x, y, _ = px_to_robot(300, 250, rect)
    px, py = robot_to_px(x, y, rect)
    assert abs(px - 300) <= 1 and abs(py - 250) <= 1


def test_limit_target_pulls_far_points_in_and_keeps_z():
    x, y, z, reason = limit_target(550.0, 0.0, 300.0)
    assert reason and x < 550.0 and z == 300.0
    assert limit_target(350.0, 0.0, 200.0)[3] == ""


# --- Zoom ---------------------------------------------------------------------------------------

def test_zoom_never_jumps_and_divides_motion():
    zoom = ZoomWindow()
    zoom.toggle()
    target = (300.0, 0.0, 150.0)
    first = zoom.apply((380.0, 0.0, 200.0), FRAME_DT_S, target)     # anchors here
    assert first == target
    moved = zoom.apply((380.0 + 40.0, 0.0, 200.0), FRAME_DT_S, target)
    assert math.isclose(moved[0], target[0] + 40.0 / ZOOM_SCALE)


def test_zoom_pans_at_the_edge():
    zoom = ZoomWindow()
    zoom.toggle()
    edge_x = WORKSPACE_MM['x'][1]
    zoom.apply((edge_x, 0.0, 200.0), FRAME_DT_S, (300.0, 0.0, 150.0))
    zoomed = zoom.apply((edge_x, 0.0, 200.0), 1.0 / 10, (300.0, 0.0, 150.0))
    assert math.isclose(zoomed[0], 300.0 + V_PAN_MAX_MM_S * 0.1)


def test_zoom_off_passes_the_hand_through():
    assert ZoomWindow().apply((300.0, 10.0, 100.0), FRAME_DT_S, (0.0, 0.0, 0.0)) == (300.0, 10.0, 100.0)


# --- Pinch lock ---------------------------------------------------------------------------------

def test_pinch_holds_then_continues_without_jump():
    lock = PinchLock()
    hand = (300.0, 0.0, 150.0)
    t = 0.0
    before = lock.update(hand, OPEN_RATIO, is_gripper_closed=False, now=t)
    shape_change = (5.0, -3.0, 12.0)                 # landmarks move when the fingers close
    pinched = tuple(h + d for h, d in zip(hand, shape_change))
    t += FRAME_DT_S
    held = lock.update(pinched, CLOSED_RATIO, is_gripper_closed=False, now=t)
    assert held == before and lock.is_held
    lock.on_gripper_switched(t)
    t += PINCH_SETTLE_S + FRAME_DT_S
    after = lock.update(pinched, CLOSED_RATIO, is_gripper_closed=True, now=t)
    assert after == before and not lock.is_held


def test_pinch_offset_is_capped_and_fades_when_open():
    lock = PinchLock()
    lock.update((300.0, 0.0, 150.0), OPEN_RATIO, is_gripper_closed=False, now=0.0)
    lock.update((400.0, 0.0, 150.0), CLOSED_RATIO, is_gripper_closed=False, now=FRAME_DT_S)
    lock.update((400.0, 0.0, 150.0), OPEN_RATIO, is_gripper_closed=False, now=2 * FRAME_DT_S)
    assert lock.offset_mm[0] == -PINCH_OFFSET_MAX_MM
    t = 2 * FRAME_DT_S
    for _ in range(300):                              # 10 s with the gripper open
        t += FRAME_DT_S
        lock.update((400.0, 0.0, 150.0), OPEN_RATIO, is_gripper_closed=False, now=t)
    assert abs(lock.offset_mm[0]) < 1e-3
