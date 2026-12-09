"""
limits.py - Arm reach limits of the ESTUN ER4-550, shared by the teleop nodes.

limit_target() comes from HandJog/teleop_position/pos_server3.py, unchanged.
All values in mm, robot base frame, tool pointing DOWN (orientation of pose_home).
"""

import math

# ==== SETTINGS ===========================================================================
# Robot working region, robot base frame, mm. The ONLY place to change it:
# teleop_communication clamps every target to it, target_assembler maps the camera rectangle
# (x, y) and the calibrated hand depth (z) onto it, so the rectangle edge = workspace edge.
WORKSPACE_MM = {
    'x': (200.0, 460.0),
    'y': (-180.0, 180.0),
    'z': (100.0, 300.0),
}

# In this mode the tool orientation never changes (always the one of pose_home, tool pointing
# DOWN), so the wrist centre is exactly WRIST_UP mm above the TCP and the check below is exact.
J2_Z = 350.0         # height of the shoulder axis J2 above the base, mm
WRIST_UP = 170.3     # wrist centre above the TCP = flange 80.3 + tool 90 mm
REACH_MAX_MM = 520.0  # max wrist centre - J2 distance. Arm fully stretched = ~550 mm = J3 ELBOW
#                      SINGULARITY (upper arm and forearm aligned): 30 mm of margin
REACH_MIN_MM = 180.0  # min wrist centre - J2 distance (arm folded against itself)
# =========================================================================================


def limit_target(x, y, z):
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
