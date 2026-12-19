"""Joint ramp and wrist jog: limits respected, goals reached, home works. No ROS needed."""
import math

from teleop_pkg.lib.joint_ramp import JOINT_A_MAX, JOINT_V_MAX, JointRamp
from teleop_pkg.lib.wrist_jog import J5_LIMIT, JOG_SPEED, WristCommand, WristJog

RATE_HZ = 250                      # same as teleop_communication
TOLERANCE = 1e-9                   # rad, floating point margin on the limit checks


def run_ramp(goal: list[float], cycles: int) -> list[list[float]]:
    ramp = JointRamp(RATE_HZ)
    ramp.start_at([0.0] * 6)
    ramp.set_goal(goal, is_new_position=True, now_s=0.0)
    return [list(ramp.step()) for _ in range(cycles)]


def test_ramp_reaches_goal_exactly():
    goal = [0.3, -0.2, 0.1, 0.5, -0.4, 0.6]
    commands = run_ramp(goal, cycles=5 * RATE_HZ)
    assert commands[-1] == goal


def test_ramp_respects_speed_and_acceleration():
    dt = 1.0 / RATE_HZ
    commands = run_ramp([1.0, -1.0, 1.0, 1.0, -1.0, 1.0], cycles=10 * RATE_HZ)
    velocities = [[(b - a) / dt for a, b in zip(q0, q1)] for q0, q1 in zip(commands, commands[1:])]
    for v in velocities:
        assert all(abs(vj) <= v_max + TOLERANCE for vj, v_max in zip(v, JOINT_V_MAX))
    for v0, v1 in zip(velocities, velocities[1:]):
        assert all(abs(b - a) / dt <= a_max * (1 + 1e-6) for a, b, a_max in zip(v0, v1, JOINT_A_MAX))


def test_ramp_without_goal_sends_nothing():
    ramp = JointRamp(RATE_HZ)
    ramp.start_at([0.0] * 6)
    assert ramp.step() is None


def test_wrist_jog_speed_and_limit():
    wrist = WristJog(RATE_HZ)
    wrist.start_at(0.0)
    base = [0.0] * 6
    for _ in range(RATE_HZ):                                   # 1 s of J5 +
        wrist.update(base, (0.0, 1.0, 0.0))
    assert math.isclose(wrist.command.j5_offset, JOG_SPEED, rel_tol=1e-9)
    for _ in range(20 * RATE_HZ):                              # long enough to hit the limit
        wrist.update(base, (0.0, 1.0, 0.0))
    assert math.isclose(wrist.override(base)[4], J5_LIMIT)


def test_wrist_home_returns_to_start():
    wrist = WristJog(RATE_HZ)
    wrist.start_at(0.2)
    base = [0.0] * 6
    for _ in range(RATE_HZ):
        wrist.update(base, (1.0, -1.0, 1.0))
    wrist.go_home()
    for _ in range(10 * RATE_HZ):                              # timeout: 10 s
        if not wrist.is_homing:
            break
        wrist.update(base, (1.0, 1.0, 1.0))                    # gestures ignored while homing
    assert not wrist.is_homing
    assert wrist.command == WristCommand(0.2, 0.0, 0.0)
