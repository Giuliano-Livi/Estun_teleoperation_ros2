"""Filters for the hand signals: One Euro (position, size) and the hand speed estimate."""
import math

# One Euro filter defaults (pixel units). More MIN_CUTOFF = less smoothing when still (more jitter),
# more BETA = less lag when moving fast.
MIN_CUTOFF = 1.5                # Hz
BETA = 0.02
D_CUTOFF = 1.0                  # Hz, filter of the speed estimate (leave it)

VEL_SMOOTH = 0.4                # hand speed smoothing: 1.0 = none, smaller = smoother but later


class OneEuro:
    """One Euro filter for one coordinate (Casiez et al., CHI 2012)."""

    def __init__(self, min_cutoff: float = MIN_CUTOFF, beta: float = BETA, d_cutoff: float = D_CUTOFF):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev: float | None = None
        self.dx_prev = 0.0
        self.t_prev: float | None = None

    def reset(self) -> None:
        """Forget the history: the next sample passes through unfiltered."""
        self.x_prev, self.dx_prev, self.t_prev = None, 0.0, None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def __call__(self, x: float, t: float) -> float:
        """Filtered value of sample x taken at time t (s)."""
        if self.x_prev is None or self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt                                   # speed, units/s
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev                # smoothed speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)            # fast hand -> less smoothing
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class HandSpeed:
    """Speed of the hand target in mm/s (x, y, z): distance between two frames / time, smoothed."""

    def __init__(self):
        self.prev: tuple[float, float, float, float] | None = None   # x, y, z, t
        self.raw = 0.0
        self.v = 0.0

    def reset(self) -> None:
        """No hand: speed 0, the next update restarts from the new position."""
        self.prev, self.raw, self.v = None, 0.0, 0.0

    def update(self, x: float, y: float, z: float, t: float) -> float:
        """New position (mm) at time t (s); returns the smoothed speed."""
        if self.prev is not None:
            px, py, pz, pt = self.prev
            dt = max(t - pt, 1e-3)
            self.raw = math.dist((x, y, z), (px, py, pz)) / dt
            self.v = VEL_SMOOTH * self.raw + (1.0 - VEL_SMOOTH) * self.v
        self.prev = (x, y, z, t)
        return self.v
