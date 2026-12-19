"""Joint ramp: the ~30 Hz IK goals interpolated into one command per controller cycle.

Per joint: speed cap (common sync factor, so the motion stays a straight line in joint space),
acceleration limit and braking v = sqrt(2 a d) (trapezoidal velocity), exact landing on the goal.
"""
import math

from teleop_pkg.lib.numeric import clamp

SPEED_SCALE = 1.0                  # 1.0 = current lab limits (5% of datasheet); 2.0 = twice as fast
ACC_SCALE = 1.0
JOINT_V_MAX = tuple(SPEED_SCALE * v for v in (0.42, 0.35, 0.45, 0.57, 0.61, 0.71))   # rad/s
JOINT_A_MAX = tuple(ACC_SCALE * a for a in (1.18, 0.75, 1.15, 4.53, 2.09, 2.70))     # rad/s^2
GOAL_PERIOD_START = 1.0 / 30.0     # s, first guess of the interval between goals (camera rate)
PERIOD_SMOOTH = 0.2                # smoothing of the measured interval between goals (1 = none)
PERIOD_LIMITS = (0.01, 0.1)        # s, the measured interval is kept inside this range


def synced_velocities(q_from: list[float], q_to: list[float], duration_s: float) -> list[float]:
    """Velocities reaching q_to in duration_s, slowed by one common factor to respect JOINT_V_MAX.

    The common factor keeps the joints in sync, so the motion stays on a straight line in joint space.
    """
    velocities = [(to - frm) / duration_s for frm, to in zip(q_from, q_to)]
    scale = min([1.0] + [v_max / abs(v) for v, v_max in zip(velocities, JOINT_V_MAX) if abs(v) > 1e-9])
    return [scale * v for v in velocities]


def limited_joint_step(q: float, v_prev: float, q_goal: float, v_wanted: float, a_max: float,
                       dt: float) -> tuple[float, float]:
    """One cycle of one joint: braking, acceleration limit and exact landing. Returns (q, v)."""
    distance = q_goal - q
    # braking: never faster than what can still stop at the goal, v^2 = 2 a d
    v_stop = math.sqrt(2.0 * a_max * abs(distance))
    v = clamp(v_wanted, -v_stop, v_stop)
    v = v_prev + clamp(v - v_prev, -a_max * dt, a_max * dt)
    # land exactly on the goal if the acceleration limit allows it now (v_prev -> v_land) and next
    # cycle (v_land -> 0); otherwise the discrete ramp keeps oscillating around the goal
    v_land = distance / dt
    if abs(v_land) <= a_max * dt and abs(v_land - v_prev) <= a_max * dt:
        return q_goal, v_land
    return q + v * dt, v


class JointRamp:
    """Interpolates the camera-rate goals into rate_hz commands with per-joint speed and acceleration limits."""

    def __init__(self, rate_hz: float):
        self.rate_hz = rate_hz
        self.q_goal: list[float] | None = None    # where the ramp is heading
        self.q_sent: list[float] | None = None    # last command sent
        self.q_vel: list[float] | None = None     # rad/s of the last command
        self.steps_left = 0                       # cycles left to reach q_goal
        self.goal_period = GOAL_PERIOD_START      # measured interval between position goals, s
        self.last_goal_time_s: float | None = None

    @property
    def is_started(self) -> bool:
        return self.q_sent is not None

    def start_at(self, joints: list[float]) -> None:
        """Start from the measured joints, at rest."""
        self.q_sent = list(joints)
        self.q_vel = [0.0] * len(joints)

    def set_goal(self, q: list[float], is_new_position: bool, now_s: float) -> None:
        """New accepted joints: reach them over the time until the next goal is expected."""
        self.q_goal = list(q)
        if not is_new_position:
            self.steps_left = max(self.steps_left, 1)          # wrist only: keep the current ramp
            return
        if self.last_goal_time_s is not None:
            interval = clamp(now_s - self.last_goal_time_s, *PERIOD_LIMITS)
            self.goal_period = PERIOD_SMOOTH * interval + (1.0 - PERIOD_SMOOTH) * self.goal_period
        self.last_goal_time_s = now_s
        self.steps_left = max(1, round(self.goal_period * self.rate_hz))

    def step(self) -> list[float] | None:
        """Next command (rad), or None if no goal was accepted yet."""
        if self.q_goal is None or self.q_sent is None or self.q_vel is None:
            return None
        dt = 1.0 / self.rate_hz
        v_wanted = synced_velocities(self.q_sent, self.q_goal, max(self.steps_left, 1) * dt)
        steps = [limited_joint_step(q, v_prev, q_goal, v, a_max, dt)
                 for q, v_prev, q_goal, v, a_max
                 in zip(self.q_sent, self.q_vel, self.q_goal, v_wanted, JOINT_A_MAX)]
        self.q_sent = [q for q, _ in steps]
        self.q_vel = [v for _, v in steps]
        self.steps_left = max(self.steps_left - 1, 0)
        return self.q_sent
