"""Move the tool of a 2-link planar arm along a straight line, with joint speed and acceleration limits.

A small, self-contained example of readable robotics code (no ROS, standard library only):

    target point (m) --> inverse kinematics --> joint goal (rad) --> limited ramp --> joint commands

Run it:
    python3 docs/clean_code_example.py
"""

import math
from dataclasses import dataclass

# --- Robot geometry and limits ------------------------------------------------------------------

LINK_1 = 0.30                     # m, shoulder -> elbow
LINK_2 = 0.25                     # m, elbow -> tool
JOINT_V_MAX = (0.8, 1.2)          # rad/s per joint
JOINT_A_MAX = (2.0, 4.0)          # rad/s^2 per joint; the elbow moves less mass, so it can accelerate more
CONTROL_RATE = 100                # Hz
REACH_MARGIN = 0.005              # m, stay this far from full stretch: there the IK has no unique solution
WAYPOINT_TIMEOUT = 5.0            # s, give up on a waypoint after this long (never loop forever on a robot)


@dataclass
class JointState:
    """Positions (rad) and velocities (rad/s) of the two joints."""
    q: list[float]
    v: list[float]


# --- Kinematics ---------------------------------------------------------------------------------

def forward_kinematics(q: list[float]) -> tuple[float, float]:
    """Tool position (x, y) in metres for joint angles q (rad)."""
    shoulder, elbow = q
    x = LINK_1 * math.cos(shoulder) + LINK_2 * math.cos(shoulder + elbow)
    y = LINK_1 * math.sin(shoulder) + LINK_2 * math.sin(shoulder + elbow)
    return x, y


def is_reachable(x: float, y: float) -> bool:
    """True if the point is inside the arm's annular workspace, with a safety margin."""
    distance = math.hypot(x, y)
    max_reach = LINK_1 + LINK_2 - REACH_MARGIN
    min_reach = abs(LINK_1 - LINK_2) + REACH_MARGIN
    return min_reach <= distance <= max_reach


def inverse_kinematics(x: float, y: float, elbow_up: bool = True) -> list[float] | None:
    """Joint angles that put the tool at (x, y), or None if the point cannot be reached."""
    if not is_reachable(x, y):
        return None

    # law of cosines: the elbow angle depends only on the distance to the target
    cos_elbow = (x * x + y * y - LINK_1**2 - LINK_2**2) / (2 * LINK_1 * LINK_2)
    elbow = math.acos(max(-1.0, min(1.0, cos_elbow)))     # clamp: rounding can give 1.0000000002
    if elbow_up:
        elbow = -elbow

    shoulder = math.atan2(y, x) - math.atan2(LINK_2 * math.sin(elbow), LINK_1 + LINK_2 * math.cos(elbow))
    return [shoulder, elbow]


# --- Joint ramp ---------------------------------------------------------------------------------

def clamp(value: float, limit: float) -> float:
    """value limited to [-limit, +limit]."""
    return max(-limit, min(limit, value))


def ramp_step(state: JointState, goal: list[float]) -> JointState:
    """One control cycle towards the goal, respecting speed and acceleration limits per joint."""
    dt = 1.0 / CONTROL_RATE
    new_q, new_v = [], []

    for q, v, q_goal, v_max, a_max in zip(state.q, state.v, goal, JOINT_V_MAX, JOINT_A_MAX):
        distance = q_goal - q

        # fastest speed that can still stop exactly at the goal: v^2 = 2 * a * d
        v_brake = math.sqrt(2.0 * a_max * abs(distance))
        v_wanted = math.copysign(min(v_max, v_brake), distance)

        v_next = v + clamp(v_wanted - v, a_max * dt)
        q_next = q + v_next * dt

        # close to the goal: land exactly on it if the acceleration limit allows it,
        # otherwise the discrete ramp keeps oscillating around the goal forever
        v_land = distance / dt
        if abs(v_land) <= a_max * dt and abs(v_land - v) <= a_max * dt:
            q_next, v_next = q_goal, v_land

        new_q.append(q_next)
        new_v.append(v_next)

    return JointState(new_q, new_v)


def is_settled(state: JointState, goal: list[float], tolerance: float = 1e-3) -> bool:
    """True when every joint is at its goal and almost still."""
    return all(abs(g - q) < tolerance and abs(v) < tolerance for q, v, g in zip(state.q, state.v, goal))


# --- Straight-line motion -----------------------------------------------------------------------

def straight_line(start: tuple[float, float], end: tuple[float, float], n_points: int) -> list[tuple[float, float]]:
    """n_points evenly spaced from start to end (both included)."""
    return [
        (start[0] + (end[0] - start[0]) * i / (n_points - 1),
         start[1] + (end[1] - start[1]) * i / (n_points - 1))
        for i in range(n_points)
    ]


def move_along_line(state: JointState, end: tuple[float, float], n_waypoints: int = 20) -> JointState:
    """Drive the tool from its current position to `end`, waypoint by waypoint.

    Waypoints keep the path straight in Cartesian space: a single joint goal would also arrive,
    but the tool would follow a curve nobody checked.
    """
    start = forward_kinematics(state.q)

    for waypoint in straight_line(start, end, n_waypoints):
        goal = inverse_kinematics(*waypoint)
        if goal is None:
            print(f"  waypoint {fmt(waypoint)} out of reach: stopping here")
            return state

        max_cycles = int(WAYPOINT_TIMEOUT * CONTROL_RATE)
        cycles = 0
        while not is_settled(state, goal):
            if cycles >= max_cycles:
                print(f"  waypoint {fmt(waypoint)} not reached in {WAYPOINT_TIMEOUT} s: stopping here")
                return state
            state = ramp_step(state, goal)
            cycles += 1
        print(f"  reached {fmt(waypoint)} in {cycles / CONTROL_RATE:.2f} s")

    return state


def fmt(point: tuple[float, float]) -> str:
    """'(x, y)' in millimetres, for log lines."""
    return f"({point[0] * 1000:.0f}, {point[1] * 1000:.0f}) mm"


# --- Demo ---------------------------------------------------------------------------------------

def main() -> None:
    state = JointState(q=inverse_kinematics(0.40, 0.10), v=[0.0, 0.0])
    print(f"start at {fmt(forward_kinematics(state.q))}")

    print("move 1: reachable line")
    state = move_along_line(state, end=(0.20, 0.30), n_waypoints=5)

    print("move 2: line that leaves the workspace")
    state = move_along_line(state, end=(0.60, 0.30), n_waypoints=5)

    print(f"final tool position {fmt(forward_kinematics(state.q))}")


if __name__ == "__main__":
    main()
