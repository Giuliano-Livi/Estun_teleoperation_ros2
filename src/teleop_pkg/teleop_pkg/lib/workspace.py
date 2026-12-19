"""Robot workspace of the ESTUN ER4-550 and its mapping onto the camera image.

The ONLY place to change the working region: teleop_communication clamps every target to
WORKSPACE_MM, target_assembler maps the camera rectangle (x, y) and the calibrated hand depth (z)
onto it, so the rectangle edge = workspace edge.

All values in mm, robot base frame, tool pointing DOWN (orientation of pose_home).
limit_target() comes from HandJog/teleop_position/pos_server3.py, unchanged.

Mapping (mirror view, as in front of a mirror):
    hand to the LEFT of the screen -> robot +Y        hand UP on the screen -> robot +X (away)
    If a direction comes out reversed on the robot, flip FLIP_X / FLIP_Y below.
"""
import math

from teleop_pkg.lib.numeric import clamp

# --- Workspace ----------------------------------------------------------------------------------

WORKSPACE_MM = {
    'x': (200.0, 550.0),
    'y': (-180.0, 180.0),
    'z': (60.0, 300.0),
}

# In this mode the tool orientation never changes (always the one of pose_home, tool pointing
# DOWN), so the wrist centre is exactly WRIST_UP mm above the TCP and the check below is exact.
J2_Z = 350.0          # height of the shoulder axis J2 above the base, mm
WRIST_UP = 170.3      # wrist centre above the TCP = flange 80.3 + tool 90 mm
REACH_MAX_MM = 520.0  # max wrist centre - J2 distance. Arm fully stretched = ~550 mm = J3 ELBOW
#                       SINGULARITY (upper arm and forearm aligned): 30 mm of margin
REACH_MIN_MM = 180.0  # min wrist centre - J2 distance (arm folded against itself)

# --- Camera rectangle ---------------------------------------------------------------------------

RECT_CENTER = (0.50, 0.55)   # centre of the work rectangle, fraction of image width / height
RECT_HEIGHT = 0.65           # height, fraction of image height (shrunk if too wide); width follows the mm
FLIP_X = False               # True: hand up on the screen -> robot -X
FLIP_Y = False               # True: hand left on the screen -> robot -Y

Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels


def clamp_to_workspace(axis: str, value_mm: float) -> float:
    """value_mm kept inside the workspace along axis ('x', 'y' or 'z')."""
    return clamp(value_mm, *WORKSPACE_MM[axis])


def limit_target(x: float, y: float, z: float) -> tuple[float, float, float, str]:
    """Keep the arm away from the elbow singularity (stretched) and from folding.

    Wrist centre W = TCP + (0, 0, WRIST_UP). Its distance from the shoulder J2 = (0, 0, J2_Z) is
        d = sqrt(r^2 + dz^2),  r = horizontal distance from the J1 axis,  dz = W_z - J2_Z.
    d = upper arm + forearm (~550 mm) means the arm is straight: J3 is singular (a straight-line
    move there needs infinite joint speed and the controller alarms). We keep
        REACH_MIN_MM <= d <= REACH_MAX_MM.
    The HEIGHT the hand asks for is kept; only the horizontal distance r is reduced (or increased),
    along the line to the J1 axis, so the robot never goes higher or lower than the hand says.
    Returns (x, y, z, reason): reason "" = not changed, else the limit applied.
    """
    dz = z + WRIST_UP - J2_Z
    r = math.hypot(x, y)
    r_max = math.sqrt(max(REACH_MAX_MM ** 2 - dz * dz, 0.0))   # largest r allowed at this height
    r_min = math.sqrt(max(REACH_MIN_MM ** 2 - dz * dz, 0.0))   # smallest r allowed at this height
    if r > r_max:
        k = r_max / r
        return x * k, y * k, z, "ELBOW STRETCHED (J3)"
    if 1e-6 < r < r_min:
        k = r_min / r
        return x * k, y * k, z, "ARM FOLDED"
    return x, y, z, ""


def work_rect_px(width: int, height: int) -> Rect:
    """Work rectangle on the image in pixels, same proportions as the mm one.

    Image vertical = robot X, image horizontal = robot Y.
    """
    (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
    span_x, span_y = x_max - x_min, y_max - y_min
    rect_h = RECT_HEIGHT * height
    rect_w = rect_h * span_y / span_x
    if rect_w > 0.95 * width:                      # too wide for the image: shrink both
        rect_w = 0.95 * width
        rect_h = rect_w * span_x / span_y
    cx, cy = RECT_CENTER[0] * width, RECT_CENTER[1] * height
    return int(cx - rect_w / 2), int(cy - rect_h / 2), int(cx + rect_w / 2), int(cy + rect_h / 2)


def px_to_robot(px: float, py: float, rect: Rect) -> tuple[float, float, bool]:
    """Pixel -> robot (x, y) in mm, clamped to the work rectangle, plus 'inside the rectangle'."""
    (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
    x0, y0, x1, y1 = rect
    u = (px - x0) / (x1 - x0)                      # 0 left edge .. 1 right edge
    v = (py - y0) / (y1 - y0)                      # 0 top edge  .. 1 bottom edge
    is_inside = 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0
    u, v = clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0)
    if FLIP_Y:
        u = 1.0 - u
    if FLIP_X:
        v = 1.0 - v
    x = x_max - v * (x_max - x_min)                # top of the rectangle = x max
    y = y_max - u * (y_max - y_min)                # left of the rectangle = y max
    return x, y, is_inside


def robot_to_px(x: float, y: float, rect: Rect) -> tuple[int, int]:
    """Inverse of px_to_robot, used to draw robot points on the image."""
    (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
    x0, y0, x1, y1 = rect
    v = (x_max - x) / (x_max - x_min)
    u = (y_max - y) / (y_max - y_min)
    if FLIP_Y:
        u = 1.0 - u
    if FLIP_X:
        v = 1.0 - v
    return int(x0 + u * (x1 - x0)), int(y0 + v * (y1 - y0))
