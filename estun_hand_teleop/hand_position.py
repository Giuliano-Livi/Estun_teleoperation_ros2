"""
hand_position.py - Hand POSITION -> robot position in the XY plane, pinch -> gripper.

    webcam -> hand_tracker -> wrist position (filtered) -> robot x, y in mm
                           -> thumb-index distance       -> gripper open / closed

STEP 1 of the position teleoperation: NO ROBOT YET. The script shows on the video what it
would send (x, y in mm and gripper state). The values are kept in a thread-safe
TargetState (same idea as SharedCommand in teleop_hands.py), ready for the TCP server of the
next step.

How it works
    1. TRACKED POINT  the wrist (landmark 0): it does not move when you pinch, so closing the
                      gripper never drags the robot.
    2. FILTER         One Euro filter on the wrist pixels: strong smoothing when the hand is
                      still (no jitter), little smoothing when it moves fast (little lag).
    3. WORK RECTANGLE a rectangle drawn on the image = the SAFE rectangle in robot
                      coordinates (WORK_X_MM, WORK_Y_MM). Its shape on the image has the same
                      proportions as in mm, so 1 cm of hand motion is the same in x and y.
                      Wrist outside the rectangle -> target stays on the border.
    4. PINCH          distance thumb tip (4) - index tip (8) divided by the hand size
                      (wrist - middle knuckle). Two thresholds (hysteresis) + a few confirm
                      frames, so the gripper never flickers around a single threshold.
    5. HAND LOST      the target and the gripper KEEP their last value (never drop the part).
    6. SPEED          speed of the white ring in mm/s (distance between two frames / time,
                      lightly smoothed). Sent speed = that speed, capped at V_MAX, at least
                      V_MIN while the target is moving, 0 when it is still. Plot top-right:
                      grey raw, white smoothed, red sent -> tune VEL_SMOOTH by looking at it.

Mapping (mirror view, as in front of a mirror, same convention as gestures.py):
    hand to the LEFT of the screen  -> robot +Y        hand UP on the screen -> robot +X (away)
    If a direction comes out reversed on the robot, flip FLIP_X / FLIP_Y below.

Keys in the video window:  Q / ESC quit   R reset the filter   S show/hide the hand skeleton

Usage (walter venv):   python hand_position.py
"""

import math
import threading
import time
from collections import deque

import cv2

# ==== SETTINGS ===========================================================================
CAMERA_INDEX = 0

# SAFE work rectangle in ROBOT coordinates (mm, base frame, TCP). Today = box of Teleop_Gesti.
# Change these numbers when the working region grows (see plot_region.py).
WORK_X_MM = (200.0, 500.0)      # x min, x max (forward, away from the base). SAME as R_BX_XMIN/XMAX
#                                 x min 200 is safe only with Z_MIN_MM >= 140 (hand_depth.py): low and
#                                 close to the base the forearm hangs vertical = J5 = 0 (wrist singularity)
#                                 in Teleop_Pos3. Far points are also limited by the reach check in
#                                 pos_server3.limit_target (elbow singularity), so x 500 is reached
#                                 only where the arm is not stretched (low and near y = 0).
WORK_Y_MM = (-180.0, 180.0)     # y min, y max (sideways)

# Where the rectangle sits on the image. Its width follows from the mm proportions.
RECT_CENTER = (0.50, 0.55)      # centre, fraction of image width / height
RECT_HEIGHT = 0.65              # height, fraction of image height (shrunk if too wide)
FLIP_X = False                  # True: hand up on the screen -> robot -X
FLIP_Y = False                  # True: hand left on the screen -> robot -Y

# One Euro filter (pixel units). More MIN_CUTOFF = less smoothing when still (more jitter).
# More BETA = less lag when moving fast.
MIN_CUTOFF = 1.5                # Hz
BETA = 0.02
D_CUTOFF = 1.0                  # Hz, filter of the speed estimate (leave it)
LOST_RESET_S = 0.5              # hand away longer than this -> filter restarts from scratch

MIN_CHANGE_MM = 2.0             # published target changes only if it moves more than this

# Hand SPEED = speed of the filtered wrist (white ring), in mm/s on the robot plane.
# Computed frame by frame from the filtered position, then lightly smoothed.
VEL_SMOOTH = 0.4                # 1.0 = no extra smoothing, smaller = smoother but later
V_MAX = 250.0                   # mm/s, the speed sent to the robot never goes above this
V_MIN = 20.0                    # mm/s, floor of the SENT speed while the target is still
#                                 moving, so the robot never crawls the last millimetres
PLOT_SECONDS = 3.0              # length of the speed plot in the corner

# Pinch -> gripper (ratio = thumb-index distance / hand size)
PINCH_CLOSE = 0.25              # ratio below this -> close
PINCH_OPEN = 0.45               # ratio above this -> open (gap between the two = hysteresis)
PINCH_CONFIRM = 4               # identical frames needed to switch (~0.13 s at 30 fps)

SHOW_SKELETON = True
# =========================================================================================

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9

GREEN, RED, YELLOW, WHITE, GREY = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255), (160, 160, 160)


# ---- filter ------------------------------------------------------------------------------
class OneEuro:
    """One Euro filter for one coordinate (Casiez et al., CHI 2012)."""

    def __init__(self, min_cutoff=MIN_CUTOFF, beta=BETA, d_cutoff=D_CUTOFF):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x_prev, self.dx_prev, self.t_prev = None, 0.0, None

    @staticmethod
    def _alpha(dt, cutoff):
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt                                   # speed, px/s
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev                # smoothed speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)            # fast hand -> less smoothing
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


# ---- image rectangle <-> robot rectangle ------------------------------------------------
def work_rect_px(width, height):
    """Rectangle on the image (x0, y0, x1, y1) in pixels, same proportions as the mm one.

    Image vertical = robot X, image horizontal = robot Y.
    """
    span_x = WORK_X_MM[1] - WORK_X_MM[0]
    span_y = WORK_Y_MM[1] - WORK_Y_MM[0]
    h = RECT_HEIGHT * height
    w = h * span_y / span_x
    if w > 0.95 * width:                    # too wide for the image: shrink both
        w = 0.95 * width
        h = w * span_x / span_y
    cx, cy = RECT_CENTER[0] * width, RECT_CENTER[1] * height
    return int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)


def px_to_robot(px, py, rect):
    """Pixel -> robot (x, y) in mm, clamped to the work rectangle. Also returns 'inside'."""
    x0, y0, x1, y1 = rect
    u = (px - x0) / (x1 - x0)               # 0 left edge .. 1 right edge
    v = (py - y0) / (y1 - y0)               # 0 top edge  .. 1 bottom edge
    inside = 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0
    u, v = min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)
    if FLIP_Y:
        u = 1.0 - u
    if FLIP_X:
        v = 1.0 - v
    x = WORK_X_MM[1] - v * (WORK_X_MM[1] - WORK_X_MM[0])      # top of the rectangle = x max
    y = WORK_Y_MM[1] - u * (WORK_Y_MM[1] - WORK_Y_MM[0])      # left of the rectangle = y max
    return x, y, inside


def robot_to_px(x, y, rect):
    """Inverse of px_to_robot, used to draw the target point."""
    x0, y0, x1, y1 = rect
    v = (WORK_X_MM[1] - x) / (WORK_X_MM[1] - WORK_X_MM[0])
    u = (WORK_Y_MM[1] - y) / (WORK_Y_MM[1] - WORK_Y_MM[0])
    if FLIP_Y:
        u = 1.0 - u
    if FLIP_X:
        v = 1.0 - v
    return int(x0 + u * (x1 - x0)), int(y0 + v * (y1 - y0))


# ---- pinch -------------------------------------------------------------------------------
def pinch_ratio(landmarks, width, height):
    """Thumb-index distance / hand size, in PIXELS (normalised x and y have different scales)."""
    def p(i):
        return landmarks[i].x * width, landmarks[i].y * height
    size = math.dist(p(WRIST), p(MIDDLE_MCP))
    if size < 1e-6:
        return None
    return math.dist(p(THUMB_TIP), p(INDEX_TIP)) / size


class Gripper:
    """Open / closed with hysteresis and confirm frames. Starts open."""

    def __init__(self):
        self.closed = False
        self._count = 0

    def update(self, ratio):
        if ratio is None:                       # no hand: keep the state
            self._count = 0
            return self.closed
        want = self.closed
        if not self.closed and ratio < PINCH_CLOSE:
            want = True
        elif self.closed and ratio > PINCH_OPEN:
            want = False
        if want != self.closed:
            self._count += 1
            if self._count >= PINCH_CONFIRM:
                self.closed, self._count = want, 0
        else:
            self._count = 0
        return self.closed


# ---- shared target (for the robot server of the next step) ------------------------------
class TargetState:
    """Latest target, written by the camera loop, read by a server thread (with a lock)."""

    def __init__(self, x, y):
        self._lock = threading.Lock()
        self._x, self._y, self._v, self._closed, self._tracking = x, y, 0.0, False, False
        self._time = time.monotonic()

    def write(self, x, y, v, closed, tracking):
        with self._lock:
            self._x, self._y, self._v, self._closed, self._tracking = x, y, v, closed, tracking
            self._time = time.monotonic()

    def read(self):
        """(x_mm, y_mm, speed_mm_s, gripper_closed, hand_tracked, time_of_last_write)."""
        with self._lock:
            return self._x, self._y, self._v, self._closed, self._tracking, self._time


# ---- hand speed --------------------------------------------------------------------------
class HandSpeed:
    """Speed of the filtered wrist in mm/s: distance between two frames / time, smoothed."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev, self.raw, self.v = None, 0.0, 0.0

    def update(self, x, y, t):
        if self.prev is not None:
            px, py, pt = self.prev
            dt = max(t - pt, 1e-3)
            self.raw = math.hypot(x - px, y - py) / dt
            self.v = VEL_SMOOTH * self.raw + (1.0 - VEL_SMOOTH) * self.v
        self.prev = (x, y, t)
        return self.v

    def stop(self):
        """No hand: speed goes to zero (the next update restarts from the new position)."""
        self.prev, self.raw, self.v = None, 0.0, 0.0


def speed_to_send(v, target_still):
    """Speed for the robot: clamped to V_MAX, never below V_MIN unless the target is still."""
    if target_still:
        return 0.0
    return min(max(v, V_MIN), V_MAX)


# ---- drawing -----------------------------------------------------------------------------
def draw_work_rect(frame, rect):
    x0, y0, x1, y1 = rect
    cv2.rectangle(frame, (x0, y0), (x1, y1), GREEN, 2)
    font, s = cv2.FONT_HERSHEY_SIMPLEX, 0.45
    # corner labels in robot coordinates (top = x max, left = y max unless flipped)
    for (px, py), (dx, dy) in (((x0, y0), (4, -6)), ((x1, y0), (-110, -6)),
                               ((x0, y1), (4, 16)), ((x1, y1), (-110, 16))):
        rx, ry, _ = px_to_robot(px, py, rect)
        cv2.putText(frame, f"x{rx:.0f} y{ry:.0f}", (px + dx, py + dy), font, s, GREEN, 1)


def draw_speed_plot(frame, history):
    """Small plot in the top-right corner: grey = raw speed, white = smoothed, red = sent."""
    h, w = frame.shape[:2]
    pw, ph = 220, 70
    x0, y0 = w - pw - 10, 10
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (40, 40, 40), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), GREY, 1)
    if len(history) < 2:
        return
    t_end = history[-1][0]
    for idx, col in ((1, GREY), (2, WHITE), (3, RED)):
        pts = []
        for row in history:
            px = x0 + pw - (t_end - row[0]) / PLOT_SECONDS * pw
            py = y0 + ph - min(row[idx], V_MAX) / V_MAX * ph
            pts.append((int(px), int(py)))
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, col, 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"{V_MAX:.0f}", (x0 + 3, y0 + 12), font, 0.35, GREY, 1)
    cv2.putText(frame, "raw", (x0 + 40, y0 + 12), font, 0.35, GREY, 1)
    cv2.putText(frame, "smoothed", (x0 + 75, y0 + 12), font, 0.35, WHITE, 1)
    cv2.putText(frame, "sent", (x0 + 140, y0 + 12), font, 0.35, RED, 1)
    cv2.putText(frame, f"{PLOT_SECONDS:.0f} s", (x0 + pw - 28, y0 + 12), font, 0.35, GREY, 1)


def draw_status(frame, x, y, v_hand, v_sent, closed, ratio, tracking, inside, fps):
    font = cv2.FONT_HERSHEY_SIMPLEX
    grip_txt, grip_col = ("CLOSED", RED) if closed else ("OPEN", GREEN)
    cv2.putText(frame, f"TARGET  x {x:6.1f}  y {y:6.1f} mm", (10, 24), font, 0.6, WHITE, 2)
    cv2.putText(frame, f"GRIPPER {grip_txt}", (10, 48), font, 0.6, grip_col, 2)
    cv2.putText(frame, f"hand {v_hand:5.0f} mm/s   sent {v_sent:5.0f} mm/s", (10, 92),
                font, 0.55, WHITE, 2)
    if not tracking:
        state, col = "no hand: holding last target", RED
    elif not inside:
        state, col = "wrist outside the rectangle: target on the border", YELLOW
    else:
        state, col = "tracking", GREEN
    cv2.putText(frame, state, (10, 70), font, 0.55, col, 2)
    r_txt = f"{ratio:.2f}" if ratio is not None else "-"
    cv2.putText(frame, f"pinch {r_txt} (close <{PINCH_CLOSE} open >{PINCH_OPEN})   FPS {fps:.0f}",
                (10, frame.shape[0] - 15), font, 0.5, GREY, 1)


# ---- main --------------------------------------------------------------------------------
def main():
    from estun_hand_teleop.hand_tracker import HandTracker, draw_hands     # imported here: MediaPipe only when run

    global SHOW_SKELETON
    tracker = HandTracker(CAMERA_INDEX, max_hands=1)
    fx, fy = OneEuro(), OneEuro()
    gripper = Gripper()
    home_x = (WORK_X_MM[0] + WORK_X_MM[1]) / 2
    home_y = (WORK_Y_MM[0] + WORK_Y_MM[1]) / 2
    target = TargetState(home_x, home_y)
    pub_x, pub_y, pub_closed = home_x, home_y, False
    speed = HandSpeed()
    history = deque()                                    # (t, raw, smoothed, sent) for the plot
    t_seen, t_prev, t_moved = 0.0, time.monotonic(), 0.0
    try:
        while True:
            frame, hands = tracker.read()
            if frame is None:
                print("Webcam: no frame, closing.")
                break
            now = time.monotonic()
            h, w = frame.shape[:2]
            rect = work_rect_px(w, h)
            draw_work_rect(frame, rect)

            tracking, inside, ratio = False, True, None
            if hands:
                lm = hands[0].landmarks
                if now - t_seen > LOST_RESET_S:          # hand back after a while: no smearing
                    fx.reset()
                    fy.reset()
                    speed.reset()
                t_seen, tracking = now, True
                raw_px, raw_py = lm[WRIST].x * w, lm[WRIST].y * h
                px, py = fx(raw_px, now), fy(raw_py, now)
                x, y, inside = px_to_robot(px, py, rect)
                speed.update(x, y, now)                  # mm/s of the filtered, clamped wrist
                if math.hypot(x - pub_x, y - pub_y) >= MIN_CHANGE_MM:
                    pub_x, pub_y, t_moved = x, y, now
                ratio = pinch_ratio(lm, w, h)
                if SHOW_SKELETON:
                    draw_hands(frame, hands)
                cv2.circle(frame, (int(raw_px), int(raw_py)), 4, GREY, -1)      # raw wrist
                cv2.circle(frame, (int(px), int(py)), 7, WHITE, 2)              # filtered wrist
                tip_t = (int(lm[THUMB_TIP].x * w), int(lm[THUMB_TIP].y * h))
                tip_i = (int(lm[INDEX_TIP].x * w), int(lm[INDEX_TIP].y * h))
                cv2.line(frame, tip_t, tip_i, RED if gripper.closed else YELLOW, 2)

            if not tracking:
                speed.stop()
            # target still = it has not changed for a moment -> sent speed 0 (robot does nothing)
            v_sent = speed_to_send(speed.v, now - t_moved > 0.2)

            closed = gripper.update(ratio)
            if closed != pub_closed:
                print(f"Gripper: {'CLOSE' if closed else 'OPEN'}")
                pub_closed = closed
            target.write(pub_x, pub_y, v_sent, pub_closed, tracking)

            history.append((now, speed.raw, speed.v, v_sent))
            while history and now - history[0][0] > PLOT_SECONDS:
                history.popleft()
            draw_speed_plot(frame, history)

            # target point = where the robot would go (clamped inside the rectangle)
            tx, ty = robot_to_px(pub_x, pub_y, rect)
            cv2.circle(frame, (tx, ty), 9, RED if pub_closed else GREEN, -1)

            draw_status(frame, pub_x, pub_y, speed.v, v_sent, pub_closed, ratio, tracking, inside,
                        1.0 / max(now - t_prev, 1e-6))
            t_prev = now
            cv2.imshow("Hand position (Q = quit)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                fx.reset()
                fy.reset()
            if key == ord("s"):
                SHOW_SKELETON = not SHOW_SKELETON
    except KeyboardInterrupt:
        print("Interrupted (Ctrl+C).")
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
