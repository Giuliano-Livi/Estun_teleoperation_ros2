"""
hand_depth.py - Z of the robot from the APPARENT SIZE of the hand (one camera, no extra hardware).

The closer the hand is to the camera, the bigger it looks. The hand size in pixels is the palm
WIDTH (index knuckle - pinky knuckle): palm bones do not bend, so pinching or moving the fingers
does not change it, and tilting the palm down (wrist control, below) does not shorten it either,
because the tilt axis runs along the knuckles. Distance from the camera is proportional to
1 / size, so the mapping to Z is linear in 1 / size between two calibrated sizes:

    SIZE_NEAR  size (px) with the hand NEAR the camera  -> Z_MIN_MM (robot low)
    SIZE_FAR   size (px) with the hand FAR from it      -> Z_MAX_MM (robot high)

Calibration in teleop_position3.py: hold the hand near the camera and press N, far and press F.
The two values are saved in ~/.ros/estun_hand_z_calib.json and loaded at the next start.

A pure change of distance changes the SCALE of the palm but not its SHAPE; a rotation squeezes
one direction only (foreshortening). So the shape tells the rotations apart:
    aspect = palm width (index knuckle - pinky knuckle) / palm length (wrist - middle knuckle)
    turned around the vertical axis by an angle a -> width x cos(a)  -> aspect x cos(a)  (smaller)
    tilted palm-down by an angle b                -> length x cos(b) -> aspect / cos(b)  (larger)

Two hands, two jobs (position_vision_node):
    RIGHT hand  DepthZ    palm LENGTH -> z of the tool tip (x, y come from the wrist, hand_position.py)
                HandRoll  rotation of the hand about the forearm -> J4
    LEFT hand   PalmTilt  palm tilt  -> tool pitch (orientation only)

RIGHT HAND: z uses the palm LENGTH (wrist 0 - middle knuckle 9), not the width: turning the hand
about the forearm (J4 control) shrinks the width but not the length, so z and J4 do not interfere.
Tilting the palm forwards / backwards shrinks the length: then aspect > aspect_front / MIN_FACING
and z is HELD (keep the fingers pointing up). HandRoll measures the turn about the forearm from
the knuckles 5 (index) and 17 (pinky), signed, perpendicular to the hand axis:
    roll = asin(signed width / (length x aspect_front))
    +90 palm facing the camera   0 hand edge-on (thumb towards the camera)   -90 back of the hand

HAND TURNED (aspect smaller). The width shrinks, which would read as "farther" and move the robot
up. facing = aspect / aspect_front ~ cos(a); below MIN_FACING z is HELD (right hand) or the tilt
is HELD (left hand). aspect_front (palm facing the camera) is measured when you press N or F
(right hand) or L (left hand) and saved with the calibration. Until then the check is OFF for the
right hand (every hand has its own proportions).

PALM TILT (aspect larger) = WRIST CONTROL, LEFT HAND. The palm length seen by the camera, relative
to the width, goes from 1 / front (left palm facing the camera, key L) to 1 / down (left palm
facing the floor, key D). tilt = 0 .. 1 is linear in that length:
    tilt = (1 / front - 1 / aspect) / (1 / front - 1 / down)
The vision node maps tilt to the tool pitch (palm facing -> tool horizontal, palm down -> down).
Until L and D are pressed, the right-hand values of an older calibration file are used, else
ASPECT_FRONT / ASPECT_DOWN below.

Used by teleop_position3.py together with hand_position.py (which is only imported, not changed).
"""

import json
import math
import threading
import time
from pathlib import Path

import cv2

from estun_hand_teleop import hand_position as hp

# ==== SETTINGS ===========================================================================
# Z range of the robot TCP (mm, base frame). SAME numbers as R_BX_ZMIN / R_BX_ZMAX in
# R_BX_ZMAX in Teleop_Pos3. Home z is 230.7. Z_MIN is the floor: keep it well above the table
# and the objects. High and far, the reach check (pos_server3.limit_target) pulls x y in.
Z_MIN_MM = 60.0            # = R_BX_ZMIN in Teleop_Pos3. With x min 200: J5 >= ~19 deg (wrist singularity
#                            J5 = 0 is near x 200 z 40). Lower it only together with a larger x min
Z_MAX_MM = 410.0
# Which way: True = hand NEAR the camera -> robot LOW (Z_MIN), far -> high.
NEAR_IS_LOW = True
# Default calibration (px, image 640x480), replaced by z_calib.json after N / F
SIZE_NEAR = 110.0
SIZE_FAR = 55.0
# Filter of the hand size (One Euro, units px). Size is noisier than position: filter more.
MIN_CUTOFF_Z = 0.7
BETA_Z = 0.05
Z_DEAD_MM = 3.0             # changes of Z smaller than this are ignored (no robot jitter)
# Hand turned (see the top of this file): left tilt held if facing < MIN_FACING; right z held if
# the palm is tilted (aspect > aspect_front / MIN_FACING).
MIN_FACING = 0.80           # 0.80 = palm turned by less than ~37 deg (cos 37 = 0.8)
ASPECT_SMOOTH = 0.3         # smoothing of the aspect saved by N / F / D (1 = none)
# Left palm tilt -> wrist. Defaults measured on one hand, replaced by L (facing) and D (palm down).
ASPECT_FRONT = 0.95         # width / length, palm facing the camera
ASPECT_DOWN = 1.75          # width / length, palm facing the floor (fingers towards the camera)
MIN_CUTOFF_TILT = 1.0       # One Euro filter of the tilt (units 0..1)
BETA_TILT = 0.3
MIN_CUTOFF_ROLL = 1.0       # One Euro filter of the right-hand roll (units deg)
BETA_ROLL = 0.01
CALIB_FILE = Path.home() / ".ros" / "estun_hand_z_calib.json"   # persists in the ~/.ros volume
# =========================================================================================


def _read_calib():
    try:
        d = json.loads(CALIB_FILE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_calib(**values):
    """Update some keys of the calibration file, keep the others (both hands share the file)."""
    d = _read_calib()
    d.update(values)
    try:
        CALIB_FILE.write_text(json.dumps(d))
    except OSError:
        pass


def _seg(landmarks, a, b, width, height):
    return math.hypot((landmarks[a].x - landmarks[b].x) * width,
                      (landmarks[a].y - landmarks[b].y) * height)


def palm_size(landmarks, width, height):
    """Palm width in pixels (index knuckle 5 - pinky knuckle 17): unchanged by a palm-down tilt."""
    return _seg(landmarks, 5, 17, width, height)


def palm_length(landmarks, width, height):
    """Palm length in pixels (wrist 0 - middle knuckle 9): unchanged by a turn about the forearm."""
    return _seg(landmarks, 0, 9, width, height)


def palm_aspect(landmarks, width, height):
    """Palm width (index knuckle 5 - pinky knuckle 17) / palm length (wrist 0 - middle knuckle 9).

    Independent of the distance from the camera (both lengths scale together), changed by rotation.
    """
    return _seg(landmarks, 5, 17, width, height) / max(_seg(landmarks, 0, 9, width, height), 1e-6)


class DepthZ:
    """RIGHT hand: palm length -> filtered size -> Z in mm, with calibration and dead band."""

    def __init__(self):
        self.near, self.far = SIZE_NEAR / ASPECT_FRONT, SIZE_FAR / ASPECT_FRONT     # lengths, px
        self.aspect_front = None    # palm aspect facing the camera, set by N / F (None = check off)
        self.load()
        self.filter = hp.OneEuro(MIN_CUTOFF_Z, BETA_Z)
        self.size = None            # filtered palm length, px
        self.z = None               # published z, mm (with dead band)
        self.z_cont = None          # z without dead band (for the speed estimate)
        self.locked = False         # Z frozen (key Z)
        self.aspect = None          # smoothed palm aspect of the current frames
        self.facing = 1.0           # fraction of the palm facing the camera (1 = flat to it)
        self.turned = False         # True = palm tilted forwards / backwards, z held

    # ---- calibration ----
    def load(self):
        d = _read_calib()
        try:
            if d.get("aspect_front"):
                self.aspect_front = float(d["aspect_front"])
            if d.get("near_len") and d.get("far_len"):
                self.near, self.far = float(d["near_len"]), float(d["far_len"])
            elif d.get("near") and d.get("far"):      # older file: widths -> lengths
                a = self.aspect_front or ASPECT_FRONT
                self.near, self.far = float(d["near"]) / a, float(d["far"]) / a
        except (ValueError, TypeError):
            pass

    def save(self):
        _write_calib(near_len=self.near, far_len=self.far, aspect_front=self.aspect_front)

    def set_near(self):
        """N: hand at the nearest distance, palm FACING the camera (also sets aspect_front)."""
        if self.size:
            self.near = self.size
            if self.aspect:
                self.aspect_front = self.aspect
            self.save()

    def set_far(self):
        """F: hand at the farthest distance, palm FACING the camera (also sets aspect_front)."""
        if self.size:
            self.far = self.size
            if self.aspect:
                self.aspect_front = self.aspect
            self.save()

    # ---- mapping ----
    def size_to_z(self, size):
        """Linear in 1/size: near -> 0, far -> 1, clamped, then to mm."""
        inv, inv_n, inv_f = 1.0 / size, 1.0 / self.near, 1.0 / self.far
        if abs(inv_f - inv_n) < 1e-9:
            return (Z_MIN_MM + Z_MAX_MM) / 2
        u = min(max((inv - inv_n) / (inv_f - inv_n), 0.0), 1.0)
        if not NEAR_IS_LOW:
            u = 1.0 - u
        return Z_MIN_MM + u * (Z_MAX_MM - Z_MIN_MM)

    def update(self, landmarks, width, height, t):
        """New frame with the right hand: returns the published z in mm."""
        # 1) Is the palm tilted forwards / backwards? The length shrinks: hold z.
        #    A turn about the forearm (J4) only shrinks the width: aspect smaller, z still valid.
        a = palm_aspect(landmarks, width, height)
        self.aspect = a if self.aspect is None else ASPECT_SMOOTH * a + (1.0 - ASPECT_SMOOTH) * self.aspect
        if self.aspect_front:
            # decided on THIS frame (not the smoothed aspect), so z never jumps for a few frames
            self.facing = min(self.aspect_front / a, 1.0) if a > self.aspect_front else 1.0
        self.turned = self.facing < MIN_FACING
        if self.turned and self.z is not None:
            return self.z
        # 2) Palm length -> z
        self.size = self.filter(palm_length(landmarks, width, height), t)
        z_new = self.size_to_z(self.size)
        self.z_cont = z_new
        if self.z is None:
            self.z = z_new
        elif not self.locked and abs(z_new - self.z) >= Z_DEAD_MM:
            self.z = z_new
        return self.z

    def reset_filter(self):
        self.filter.reset()
        self.aspect = None


class HandRoll:
    """RIGHT hand: turn about the forearm, deg. +90 palm facing the camera, 0 edge-on, -90 back."""

    def __init__(self, depth):
        self.depth = depth          # DepthZ of the same hand: its aspect_front is the full width
        self.filter = hp.OneEuro(MIN_CUTOFF_ROLL, BETA_ROLL)
        self.roll = None            # filtered roll, deg

    def update(self, landmarks, width, height, t):
        def p(i):
            return landmarks[i].x * width, landmarks[i].y * height
        (x0, y0), (x9, y9) = p(0), p(9)
        length = math.hypot(x9 - x0, y9 - y0)
        if length < 1e-6:
            return self.roll
        ux, uy = (x9 - x0) / length, (y9 - y0) / length      # hand axis, wrist -> fingers
        nx, ny = -uy, ux                                     # across the hand (right if fingers up)
        (x5, y5), (x17, y17) = p(5), p(17)
        signed_width = (x17 - x5) * nx + (y17 - y5) * ny     # > 0: pinky right of index = palm facing
        full = length * (self.depth.aspect_front or ASPECT_FRONT)
        s = min(max(signed_width / full, -1.0), 1.0)
        self.roll = self.filter(math.degrees(math.asin(s)), t)
        return self.roll

    def reset_filter(self):
        self.filter.reset()


class PalmTilt:
    """LEFT hand: palm tilt 0 (facing the camera) .. 1 (facing the floor) -> tool pitch.

    Independent of the distance from the camera and of where the hand is: only the palm shape.
    """

    def __init__(self):
        self.front = None           # aspect, left palm facing the camera (key L)
        self.down = None            # aspect, left palm facing the floor (key D)
        self.load()
        self.filter = hp.OneEuro(MIN_CUTOFF_TILT, BETA_TILT)
        self.aspect = None          # smoothed palm aspect (for the calibration keys)
        self.tilt = None            # filtered tilt 0 .. 1, None until the first good frame
        self.facing = 1.0
        self.turned = False         # True = hand turned sideways, tilt held

    def load(self):
        d = _read_calib()
        try:
            # older files: a single hand did everything, its values are a good start
            front = d.get("left_aspect_front") or d.get("aspect_front")
            down = d.get("left_aspect_down") or d.get("aspect_down")
            self.front = float(front) if front else None
            self.down = float(down) if down else None
        except (ValueError, TypeError):
            pass

    def tilt_range(self):
        """(aspect facing, aspect down), calibrated or default."""
        return self.front or ASPECT_FRONT, self.down or ASPECT_DOWN

    def set_front(self):
        """L: left palm FACING the camera (= tool at pitch_facing_deg)."""
        if self.aspect:
            self.front = self.aspect
            _write_calib(left_aspect_front=self.front)

    def set_down(self):
        """D: left palm facing the FLOOR, fingers towards the camera (= tool pointing down)."""
        if self.aspect:
            self.down = self.aspect
            _write_calib(left_aspect_down=self.down)

    def update(self, landmarks, width, height, t):
        """New frame with the left hand: returns the tilt 0 .. 1 (held while turned), or None."""
        a = palm_aspect(landmarks, width, height)
        self.aspect = a if self.aspect is None else ASPECT_SMOOTH * a + (1.0 - ASPECT_SMOOTH) * self.aspect
        front, down = self.tilt_range()
        if self.front:              # turn check only with a calibrated front aspect
            self.facing = min(a / self.front, 1.0)
        self.turned = self.facing < MIN_FACING
        if self.turned or down <= front * 1.05:
            return self.tilt
        u = (1.0 - front / max(a, 1e-6)) / (1.0 - front / down)
        self.tilt = min(max(self.filter(min(max(u, 0.0), 1.0), t), 0.0), 1.0)
        return self.tilt

    def reset_filter(self):
        self.filter.reset()
        self.aspect = None


class TargetState3:
    """Latest 3D target, written by the camera loop, read by the server thread."""

    def __init__(self, x, y, z):
        self._lock = threading.Lock()
        self._v = (x, y, z, 0.0, False, False)
        self._time = time.monotonic()

    def write(self, x, y, z, v, closed, tracking):
        with self._lock:
            self._v = (x, y, z, v, closed, tracking)
            self._time = time.monotonic()

    def read(self):
        """(x, y, z, speed, gripper_closed, hand_tracked, time_of_last_write)."""
        with self._lock:
            return (*self._v, self._time)


class HandSpeed3:
    """Like hand_position.HandSpeed, in 3D (x, y, z in mm)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev, self.raw, self.v = None, 0.0, 0.0

    def update(self, x, y, z, t):
        if self.prev is not None:
            px, py, pz, pt = self.prev
            dt = max(t - pt, 1e-3)
            self.raw = math.dist((x, y, z), (px, py, pz)) / dt
            self.v = hp.VEL_SMOOTH * self.raw + (1.0 - hp.VEL_SMOOTH) * self.v
        self.prev = (x, y, z, t)
        return self.v

    def stop(self):
        self.reset()


def draw_z_gauge(frame, rect, z_hand, z_robot, depth):
    """Vertical gauge right of the work rectangle: white = hand z, blue = robot z."""
    x1, y0, y1 = rect[2], rect[1], rect[3]
    gx = min(x1 + 18, frame.shape[1] - 30)
    cv2.rectangle(frame, (gx, y0), (gx + 12, y1), hp.GREY, 1)

    def zy(z):
        return int(y1 - (z - Z_MIN_MM) / (Z_MAX_MM - Z_MIN_MM) * (y1 - y0))

    f = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"z{Z_MAX_MM:.0f}", (gx - 8, y0 - 6), f, 0.4, hp.GREY, 1)
    cv2.putText(frame, f"z{Z_MIN_MM:.0f}", (gx - 8, y1 + 14), f, 0.4, hp.GREY, 1)
    if z_robot is not None:
        cv2.rectangle(frame, (gx + 1, zy(z_robot) - 2), (gx + 11, zy(z_robot) + 2), (255, 140, 0), -1)
    if z_hand is not None:
        col = hp.YELLOW if depth.locked else hp.WHITE
        cv2.line(frame, (gx - 6, zy(z_hand)), (gx + 18, zy(z_hand)), col, 2)
    if depth.size:
        cv2.putText(frame, f"length {depth.size:.0f}px  near {depth.near:.0f} far {depth.far:.0f}"
                    + (f"  upright {depth.facing:.2f}" if depth.aspect_front else "  tilt check OFF: press N / F")
                    + ("  Z LOCKED" if depth.locked else ""),
                    (rect[0], y1 + 30), f, 0.45, hp.YELLOW if depth.locked else hp.GREY, 1)
    if depth.turned:
        cv2.putText(frame, "PALM TILTED: z held, keep the fingers pointing up",
                    (rect[0], y1 + 50), f, 0.5, hp.YELLOW, 2)
