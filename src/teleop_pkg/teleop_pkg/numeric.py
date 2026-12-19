"""Small numeric helpers shared by the camera side and the command side."""


def clamp(value: float, low: float, high: float) -> float:
    """value limited to [low, high]."""
    return max(low, min(high, value))


def step_towards(current: float, target: float, max_step: float) -> float:
    """current moved towards target by at most max_step."""
    return current + clamp(target - current, -max_step, max_step)
