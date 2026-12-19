"""Wrist commands from the left-hand gestures: J4 absolute, J5 / J6 as offsets on the tool-down IK.

J1-J3 (wrist position) come from the IK and are never changed here, so the tool turns about the wrist.
Home (key T): J4 back to its startup value, J5 / J6 offsets back to 0 (tool pointing down).
"""
import math
from dataclasses import dataclass

from teleop_pkg.lib.numeric import clamp, step_towards

W_MAX = 5.0                        # rad/s, max speed of J4 while going home
J4_LIMIT = math.radians(170.0)     # |J4| limit (joint limit 190 deg)
J5_LIMIT = math.radians(115.0)     # |J5| limit (URDF 120 deg)
J6_LIMIT = math.radians(350.0)     # |J6| limit (URDF 360 deg)
JOG_SPEED = 0.4                    # rad/s, J4 / J5 / J6 speed while a gesture is held (caps 0.57 / 0.61 / 0.71)
J4_JOG_SIGN = 1.0                  # flip to -1.0 if the J4 gestures turn the wrong way
J5_JOG_SIGN = 1.0                  # flip to -1.0 if the J5 gestures turn the wrong way
J6_JOG_SIGN = 1.0                  # flip to -1.0 if the J6 gestures turn the wrong way


@dataclass(frozen=True)
class WristCommand:
    """Commanded wrist: J4 (rad, None until started) and the offsets added to the IK J5 / J6."""
    j4: float | None = None
    j5_offset: float = 0.0
    j6_offset: float = 0.0


def jogged_offset(offset: float, base_joint: float, direction: float, step: float, limit: float) -> float:
    """offset moved one step in direction, kept so that base_joint + offset stays in +-limit.

    Clamping the offset (not only the joint) avoids wind-up: reversing acts at once at a limit.
    """
    joint = clamp(base_joint + offset + direction * step, -limit, limit)
    return joint - base_joint


class WristJog:
    """J4 / J5 / J6 jogged by the gestures, rate limited, with a home command."""

    def __init__(self, rate_hz: float):
        self.jog_step = JOG_SPEED / rate_hz      # rad per cycle while jogging
        self.home_step_j4 = W_MAX / rate_hz      # rad per cycle of J4 while going home
        self.command = WristCommand()
        self.j4_home: float | None = None        # rad, startup J4 (wrist home)
        self.is_homing = False                   # True = wrist going home, hand wrist inputs ignored

    def start_at(self, j4_now: float) -> None:
        """First call only: J4 starts from the current J4, which is also the wrist home."""
        if self.command.j4 is None:
            self.command = WristCommand(j4_now, self.command.j5_offset, self.command.j6_offset)
            self.j4_home = j4_now

    def go_home(self) -> None:
        self.is_homing = True

    def update(self, base: list[float] | None, jogs: tuple[float, float, float]) -> bool:
        """One cycle: jog with (j4, j5, j6) directions -1..1, or step home; True if anything changed."""
        if self.is_homing:
            return self.step_home()
        old = self.command
        j4, j5_offset, j6_offset = old.j4, old.j5_offset, old.j6_offset
        j4_jog, j5_jog, j6_jog = jogs
        if j4 is not None:                       # absolute command, held when no gesture
            j4 = jogged_offset(j4, 0.0, J4_JOG_SIGN * j4_jog, self.jog_step, J4_LIMIT)
        if base is not None:
            j5_offset = jogged_offset(j5_offset, base[4], J5_JOG_SIGN * j5_jog, self.jog_step, J5_LIMIT)
            j6_offset = jogged_offset(j6_offset, base[5], J6_JOG_SIGN * j6_jog, self.jog_step, J6_LIMIT)
        self.command = WristCommand(j4, j5_offset, j6_offset)
        return self.command != old

    def step_home(self) -> bool:
        """One cycle of the wrist home: J4 to the startup J4, J5 / J6 offsets to 0 (IK tool down).

        J4 at W_MAX, J5 / J6 at JOG_SPEED; the joint ramp limits all of them further.
        """
        old = self.command
        j4 = old.j4
        if j4 is not None and self.j4_home is not None:
            j4 = step_towards(j4, self.j4_home, self.home_step_j4)
        self.command = WristCommand(j4, step_towards(old.j5_offset, 0.0, self.jog_step),
                                    step_towards(old.j6_offset, 0.0, self.jog_step))
        if self.command == WristCommand(self.j4_home, 0.0, 0.0):
            self.is_homing = False
        return self.command != old

    def override(self, q_base: list[float]) -> list[float]:
        """Tool-down IK solution -> joints sent: J4 = commanded J4, J5 / J6 = IK value + jog offset."""
        q = list(q_base)
        if self.command.j4 is not None:
            q[3] = self.command.j4
        q[4] = clamp(q_base[4] + self.command.j5_offset, -J5_LIMIT, J5_LIMIT)
        q[5] = clamp(q_base[5] + self.command.j6_offset, -J6_LIMIT, J6_LIMIT)
        return q
