"""Hand gestures: pinch -> gripper (right hand) or zoom toggle (left hand), left-hand J4 / J5 / J6 jogs.

Pinch: thumb tip - index tip distance / hand size, two thresholds (hysteresis) + confirm frames,
so the gripper never flickers around a single threshold. Hand lost -> the state is kept.

Jogs, left hand, middle and ring folded (for the pinky the ring may be half bent), then:
    pinky up   (index folded)        -> J4 +
    pinky down (index folded)        -> J4 -
and with the pinky folded too:
    index up                         -> J5 +
    index down                       -> J5 -
    thumb up   (fist, thumb out)     -> J6 +
    thumb down (fist, thumb out)     -> J6 -
Anything else -> no jog. To swap a direction, edit GESTURE_TO_JOG.

Only distances and angles relative to the palm size are used (works at any distance from the camera).
A jog starts after N_CONFIRM equal frames and stops after T_LOSS_S without its gesture.
Geometry and thresholds from estun_hand_teleop/gestures.py.
"""
import math

# --- Pinch --------------------------------------------------------------------------------------

PINCH_CLOSE = 0.25                # ratio below this -> close
PINCH_OPEN = 0.45                 # ratio above this -> open (gap between the two = hysteresis)
PINCH_CONFIRM = 4                 # identical frames needed to switch (~0.13 s at 30 fps)

# --- Jog gestures -------------------------------------------------------------------------------

GESTURE_TO_JOG = {                # gesture -> (joint, direction)
    "pinky_up": ("j4", +1),
    "pinky_down": ("j4", -1),
    "index_up": ("j5", +1),
    "index_down": ("j5", -1),
    "thumb_up": ("j6", +1),
    "thumb_down": ("j6", -1),
}
ANGLE_TOL_DEG = 35.0              # max deviation from vertical, more = unclear gesture
PINKY_ANGLE_TOL_DEG = 55.0        # the raised pinky leans outwards (measured ~40-65 deg from horizontal)
MIN_LENGTH = 0.45                 # pointing finger length / palm size, shorter = points at the camera
THUMB_OUT = 0.55                  # thumb tip - index knuckle distance / palm size above which it is out
N_CONFIRM = 3                     # equal frames needed to start a jog (~0.1 s at 30 fps)
T_LOSS_S = 0.15                   # s, the active jog stops after this long without its gesture

# --- MediaPipe landmarks ------------------------------------------------------------------------

WRIST = 0
THUMB = (1, 2, 3, 4)              # CMC, MCP, IP, tip
INDEX = (5, 6, 7, 8)              # MCP, PIP, DIP, tip
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
THUMB_TIP, INDEX_TIP, MIDDLE_MCP = THUMB[3], INDEX[3], MIDDLE[0]


# --- Pinch -> gripper ---------------------------------------------------------------------------

def pinch_ratio(landmarks, width: int, height: int) -> float | None:
    """Thumb-index distance / hand size, in PIXELS (normalised x and y have different scales)."""
    def px(index: int) -> tuple[float, float]:
        return landmarks[index].x * width, landmarks[index].y * height
    size = math.dist(px(WRIST), px(MIDDLE_MCP))
    if size < 1e-6:
        return None
    return math.dist(px(THUMB_TIP), px(INDEX_TIP)) / size


class Gripper:
    """Open / closed with hysteresis and confirm frames. Starts open."""

    def __init__(self):
        self.closed = False
        self._count = 0

    def update(self, ratio: float | None) -> bool:
        """Feed this frame's pinch ratio (None = no hand: keep the state); returns closed."""
        if ratio is None:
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


# --- Jog geometry -------------------------------------------------------------------------------

def _dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def extended(lm, finger) -> bool:
    """Finger (not thumb) straight: tip 15% farther from the wrist than the PIP joint."""
    return _dist(lm[WRIST], lm[finger[3]]) > _dist(lm[WRIST], lm[finger[1]]) * 1.15


def folded(lm, finger) -> bool:
    """Finger (not thumb) closed: tip not farther than 5% beyond the PIP joint."""
    return _dist(lm[WRIST], lm[finger[3]]) < _dist(lm[WRIST], lm[finger[1]]) * 1.05


def thumb_out(lm, palm: float) -> bool:
    """Thumb sticking out: tip far from the base of the index finger."""
    return _dist(lm[THUMB[3]], lm[INDEX[0]]) > THUMB_OUT * palm


def vertical(start, end, palm: float, tol_deg: float = ANGLE_TOL_DEG) -> str | None:
    """'up' / 'down' for the vector start -> end, None if short or more than tol_deg from vertical."""
    vx, vy = end.x - start.x, end.y - start.y
    if math.hypot(vx, vy) < MIN_LENGTH * palm:
        return None
    angle = math.degrees(math.atan2(-vy, vx))      # -vy: image y grows downwards
    if abs(angle - 90.0) <= tol_deg:
        return "up"
    if abs(angle + 90.0) <= tol_deg:
        return "down"
    return None


def is_jog_hand(lm) -> bool:
    """Middle finger folded = a jog gesture (fist): there the thumb touches the index, it is not a pinch."""
    return folded(lm, MIDDLE)


def classify(lm) -> str | None:
    """Gesture of one hand in one frame (a GESTURE_TO_JOG key) or None."""
    palm = _dist(lm[WRIST], lm[MIDDLE[0]])          # wrist -> middle knuckle = hand scale
    if palm < 1e-6 or not folded(lm, MIDDLE):
        return None
    # only the pinky: J4. The ring follows the pinky (shared tendon), so half bent is enough here
    if extended(lm, PINKY) and folded(lm, INDEX) and not extended(lm, RING):
        way = vertical(lm[PINKY[0]], lm[PINKY[3]], palm, PINKY_ANGLE_TOL_DEG)
        return f"pinky_{way}" if way else None       # the thumb is ignored
    if not (folded(lm, RING) and folded(lm, PINKY)):
        return None
    if extended(lm, INDEX):
        way = vertical(lm[INDEX[0]], lm[INDEX[3]], palm)
        return f"index_{way}" if way else None       # the thumb is ignored
    if folded(lm, INDEX) and thumb_out(lm, palm):
        way = vertical(lm[THUMB[1]], lm[THUMB[3]], palm)
        return f"thumb_{way}" if way else None
    return None


# --- Jog over time ------------------------------------------------------------------------------

class GestureFilter:
    """Per-frame gesture -> stable gesture: one bad frame never starts or stops a jog."""

    def __init__(self):
        self.active: str | None = None
        self.raw: str | None = None              # last per-frame gesture, for the display
        self._candidate: str | None = None
        self._count = 0
        self._last_seen = 0.0

    def update(self, gesture: str | None, now: float) -> str | None:
        """Feed this frame's gesture (None = no hand / no gesture); returns the active gesture."""
        self.raw = gesture
        if gesture is not None and gesture == self.active:
            self._last_seen = now
            self._candidate, self._count = None, 0
            return self.active
        if gesture is not None:
            self._count = self._count + 1 if gesture == self._candidate else 1
            self._candidate = gesture
            if self._count >= N_CONFIRM:
                self.active, self._last_seen = gesture, now
                self._candidate, self._count = None, 0
                return self.active
        else:
            self._candidate, self._count = None, 0
        if self.active is not None and now - self._last_seen >= T_LOSS_S:
            self.active = None
        return self.active

    def reset(self) -> None:
        """Forget the active and the candidate gesture."""
        self.__init__()


def jog_directions(gesture: str | None) -> dict[str, int]:
    """{'j4': ..., 'j5': ..., 'j6': ...} jog direction for the active gesture, each -1, 0 or +1."""
    joint, direction = GESTURE_TO_JOG.get(gesture, (None, 0))
    return {name: (direction if name == joint else 0) for name in ("j4", "j5", "j6")}
