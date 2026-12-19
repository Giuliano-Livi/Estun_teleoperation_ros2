"""Pinch lock: a pinch changes the hand shape (wrist landmark and palm length move), not its position.

While the fingers move towards the other gripper state, and for PINCH_SETTLE_S after the switch,
the target xyz is HELD. Afterwards the hand continues from the held point with an offset
(new shape - old shape), so closing or opening the gripper never moves the robot.
The open hand is the reference shape: with the gripper open the offset fades back to 0,
so hand motion absorbed during the holds can never accumulate.
"""
import math

from teleop_pkg.lib.numeric import clamp
from teleop_pkg.lib.workspace import clamp_to_workspace

PINCH_HOLD_RATIO_OPEN = 0.6       # gripper open, pinch ratio below this: fingers closing -> hold xyz
#                                   (above PINCH_OPEN 0.45, so the hold starts before the shape change)
PINCH_HOLD_RATIO_CLOSED = 0.3     # gripper closed, pinch ratio above this: fingers opening -> hold xyz
#                                   (just above PINCH_CLOSE 0.25: a firm pinch while carrying keeps it free)
PINCH_SETTLE_S = 0.3              # xyz still held this long after the gripper switched: hand shape settles
PINCH_OFFSET_MAX_MM = 30.0        # per axis: a pinch moves the landmarks ~10-20 mm, more = hand moved in the hold
PINCH_OFFSET_FADE_S = 0.5         # gripper open: the offset fades to 0 with this time constant (~1.5 s to vanish)

Target = tuple[float, float, float]  # x, y, z in mm
NO_OFFSET: Target = (0.0, 0.0, 0.0)


def clamp_offset(offset_mm: tuple[float, ...]) -> Target:
    """Pinch offset limited to +-PINCH_OFFSET_MAX_MM per axis."""
    x, y, z = (clamp(value, -PINCH_OFFSET_MAX_MM, PINCH_OFFSET_MAX_MM) for value in offset_mm)
    return x, y, z


class PinchLock:
    """Holds xyz during a pinch transition, then applies the shape-change offset."""

    def __init__(self):
        self.held_mm: Target | None = None          # None = the target follows the hand
        self.offset_mm: Target = NO_OFFSET          # added to the measured xyz after each pinch
        self.last_mm: Target | None = None          # output of the previous frame
        self.t_update = -math.inf                   # time.monotonic() of the last update
        self.t_gripper_switched = -math.inf         # time.monotonic() of the last gripper change

    @property
    def is_held(self) -> bool:
        return self.held_mm is not None

    def on_gripper_switched(self, now: float) -> None:
        """Start the settle time: the hand shape is still changing."""
        self.t_gripper_switched = now

    def reset(self) -> None:
        """Key R: drop the hold and an accumulated offset."""
        self.offset_mm = NO_OFFSET
        self.held_mm = None
        self.last_mm = None

    def update(self, measured_mm: Target, pinch_ratio: float | None, is_gripper_closed: bool,
               now: float) -> Target:
        """Measured xyz -> xyz to publish: frozen during a pinch transition, else with the offset."""
        frame_dt = now - self.t_update
        self.t_update = now
        if self.is_transition(pinch_ratio, is_gripper_closed, now):
            held = self.held_mm
            if held is None:
                # previous frame's position: this frame may already contain part of the shape change
                held = self.last_mm or self.with_offset(measured_mm)
            self.held_mm = self.last_mm = held
            return held
        if self.held_mm is not None:
            # new hand shape: continue from the held point (capped: more than a shape change = hand motion)
            self.offset_mm = clamp_offset(tuple(h - m for h, m in zip(self.held_mm, measured_mm)))
            self.held_mm = None
        elif not is_gripper_closed:
            fade = math.exp(-frame_dt / PINCH_OFFSET_FADE_S)
            self.offset_mm = clamp_offset(tuple(fade * offset for offset in self.offset_mm))
        self.last_mm = self.with_offset(measured_mm)
        return self.last_mm

    def is_transition(self, pinch_ratio: float | None, is_gripper_closed: bool, now: float) -> bool:
        """True while the fingers move towards the other gripper state or just after a switch."""
        if now - self.t_gripper_switched < PINCH_SETTLE_S:
            return True
        if pinch_ratio is None:
            return False
        if is_gripper_closed:
            return pinch_ratio > PINCH_HOLD_RATIO_CLOSED
        return pinch_ratio < PINCH_HOLD_RATIO_OPEN

    def with_offset(self, measured_mm: Target) -> Target:
        """Measured position plus the pinch offset, kept inside the workspace."""
        x, y, z = (clamp_to_workspace(axis, value + offset)
                   for axis, value, offset in zip('xyz', measured_mm, self.offset_mm))
        return x, y, z

    def without_offset(self, target_mm: Target) -> Target:
        """Published target minus the offset: the hand-only part (the zoom anchors on it)."""
        x, y, z = (value - offset for value, offset in zip(target_mm, self.offset_mm))
        return x, y, z
