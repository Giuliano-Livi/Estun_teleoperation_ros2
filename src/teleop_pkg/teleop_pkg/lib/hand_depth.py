"""Robot z from the APPARENT SIZE of the right hand (one camera, no extra hardware).

The closer the hand is to the camera, the bigger it looks. The size used is the palm LENGTH
(wrist 0 - middle knuckle 9): turning the hand about the forearm shrinks the palm width but not
the length, and pinching or moving the fingers changes neither. Distance from the camera is
proportional to 1 / size, so z is linear in 1 / size between two calibrated sizes:

    near  palm length (px) with the hand NEAR the camera (key N)  -> z min (robot low)
    far   palm length (px) with the hand FAR from it (key F)      -> z max (robot high)

The calibration is saved in ~/.ros/estun_hand_z_calib.json and loaded at the next start.

Tilting the palm forwards / backwards also shrinks the length (it would read as "farther").
The palm shape tells it apart: aspect = width / length grows by 1 / cos(tilt) while a pure change
of distance keeps it. facing = aspect_front / aspect ~ cos(tilt); below MIN_FACING z is HELD.
aspect_front (palm facing the camera) is measured when N or F is pressed; until then the check is off.
"""
import json
import math
from pathlib import Path

from teleop_pkg.lib.filters import OneEuro
from teleop_pkg.lib.numeric import clamp
from teleop_pkg.lib.workspace import WORKSPACE_MM

# --- Settings -----------------------------------------------------------------------------------

Z_MIN_MM, Z_MAX_MM = WORKSPACE_MM['z']
NEAR_IS_LOW = True          # True = hand NEAR the camera -> robot LOW (z min), far -> high
ASPECT_FRONT = 0.95         # default palm width / length facing the camera (replaced by N / F)
SIZE_NEAR = 110.0           # default palm width near the camera, px at 640x480 (replaced by N)
SIZE_FAR = 55.0             # default palm width far from the camera, px (replaced by F)
MIN_CUTOFF_Z = 0.7          # One Euro filter of the palm length (px): size is noisier than position
BETA_Z = 0.05
Z_DEAD_MM = 3.0             # changes of z smaller than this are ignored (no robot jitter)
MIN_FACING = 0.80           # palm tilted by more than ~37 deg (cos 37 = 0.8) -> z held
ASPECT_SMOOTH = 0.3         # smoothing of the aspect saved by N / F (1 = none)
CALIB_FILE = Path.home() / ".ros" / "estun_hand_z_calib.json"   # persists in the ~/.ros volume


# --- Calibration file ---------------------------------------------------------------------------

def _read_calib() -> dict:
    try:
        values = json.loads(CALIB_FILE.read_text())
        return values if isinstance(values, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_calib(**values) -> None:
    """Update some keys of the calibration file, keep the others."""
    stored = _read_calib()
    stored.update(values)
    try:
        CALIB_FILE.write_text(json.dumps(stored))
    except OSError:
        pass


# --- Palm geometry ------------------------------------------------------------------------------

def _segment_px(landmarks, a: int, b: int, width: int, height: int) -> float:
    return math.hypot((landmarks[a].x - landmarks[b].x) * width,
                      (landmarks[a].y - landmarks[b].y) * height)


def palm_length(landmarks, width: int, height: int) -> float:
    """Palm length in pixels (wrist 0 - middle knuckle 9): unchanged by a turn about the forearm."""
    return _segment_px(landmarks, 0, 9, width, height)


def palm_aspect(landmarks, width: int, height: int) -> float:
    """Palm width (index knuckle 5 - pinky knuckle 17) / palm length: same at any distance, changed by tilt."""
    return _segment_px(landmarks, 5, 17, width, height) / max(palm_length(landmarks, width, height), 1e-6)


# --- Depth --------------------------------------------------------------------------------------

class DepthZ:
    """Right hand: palm length -> filtered size -> z in mm, with calibration and dead band."""

    def __init__(self):
        self.near, self.far = SIZE_NEAR / ASPECT_FRONT, SIZE_FAR / ASPECT_FRONT     # lengths, px
        self.aspect_front: float | None = None   # palm aspect facing the camera (None = tilt check off)
        self.load()
        self.filter = OneEuro(MIN_CUTOFF_Z, BETA_Z)
        self.size: float | None = None           # filtered palm length, px
        self.z: float | None = None              # published z, mm (with dead band)
        self.z_cont: float | None = None         # z without dead band (for the speed estimate)
        self.locked = False                      # z frozen (key Z)
        self.aspect: float | None = None         # smoothed palm aspect of the current frames
        self.facing = 1.0                        # fraction of the palm facing the camera (1 = flat to it)
        self.turned = False                      # True = palm tilted forwards / backwards, z held

    def load(self) -> None:
        """Read the saved calibration, if any."""
        stored = _read_calib()
        try:
            if stored.get("aspect_front"):
                self.aspect_front = float(stored["aspect_front"])
            if stored.get("near_len") and stored.get("far_len"):
                self.near, self.far = float(stored["near_len"]), float(stored["far_len"])
            elif stored.get("near") and stored.get("far"):      # older file: widths -> lengths
                aspect = self.aspect_front or ASPECT_FRONT
                self.near, self.far = float(stored["near"]) / aspect, float(stored["far"]) / aspect
        except (ValueError, TypeError):
            pass

    def save(self) -> None:
        _write_calib(near_len=self.near, far_len=self.far, aspect_front=self.aspect_front)

    def set_near(self) -> None:
        """N: hand at the nearest distance, palm FACING the camera (also sets aspect_front)."""
        if self.size:
            self.near = self.size
            if self.aspect:
                self.aspect_front = self.aspect
            self.save()

    def set_far(self) -> None:
        """F: hand at the farthest distance, palm FACING the camera (also sets aspect_front)."""
        if self.size:
            self.far = self.size
            if self.aspect:
                self.aspect_front = self.aspect
            self.save()

    def size_to_z(self, size: float) -> float:
        """Linear in 1 / size: near -> z min, far -> z max, clamped."""
        inv, inv_near, inv_far = 1.0 / size, 1.0 / self.near, 1.0 / self.far
        if abs(inv_far - inv_near) < 1e-9:
            return (Z_MIN_MM + Z_MAX_MM) / 2
        u = clamp((inv - inv_near) / (inv_far - inv_near), 0.0, 1.0)
        if not NEAR_IS_LOW:
            u = 1.0 - u
        return Z_MIN_MM + u * (Z_MAX_MM - Z_MIN_MM)

    def update(self, landmarks, width: int, height: int, t: float) -> float:
        """New frame with the right hand: returns the published z in mm."""
        aspect = palm_aspect(landmarks, width, height)
        self.aspect = aspect if self.aspect is None else ASPECT_SMOOTH * aspect + (1.0 - ASPECT_SMOOTH) * self.aspect
        if self.aspect_front:
            # decided on THIS frame (not the smoothed aspect), so z never jumps for a few frames
            self.facing = min(self.aspect_front / aspect, 1.0) if aspect > self.aspect_front else 1.0
        self.turned = self.facing < MIN_FACING
        if self.turned and self.z is not None:
            return self.z
        self.size = self.filter(palm_length(landmarks, width, height), t)
        z_new = self.size_to_z(self.size)
        self.z_cont = z_new
        if self.z is None:
            self.z = z_new
        elif not self.locked and abs(z_new - self.z) >= Z_DEAD_MM:
            self.z = z_new
        return self.z

    def reset_filter(self) -> None:
        """Restart the size filter and the aspect smoothing (hand was away)."""
        self.filter.reset()
        self.aspect = None
