"""Zoom mode for fine positioning: hand motion is divided by ZOOM_SCALE around an anchor.

    target = anchor_target + (hand - anchor_hand) / ZOOM_SCALE       (xy, and z with ZOOM_SCALE_Z)

The anchor is taken on the first hand frame after entering the zoom (or after re-finding the hand),
at the current hand and target, so the robot never jumps. With the hand in the edge band of the
box the window slides that way (rate control), so the whole workspace stays reachable.
"""
from dataclasses import dataclass

from teleop_pkg.lib.workspace import WORKSPACE_MM, clamp_to_workspace

ZOOM_SCALE = 4.0                  # hand xy motion / robot xy motion in zoom: hand jitter shrinks too
ZOOM_SCALE_Z = ZOOM_SCALE         # hand z motion / robot z motion in zoom (z range in zoom = 200 mm / this)
PAN_EDGE_FRACTION = 0.10          # edge band of the box (per side): hand inside it slides the zoom window
V_PAN_MAX_MM_S = 40.0             # zoom window speed with the hand at the box edge; below V_APPROACH
PAN_MAX_DT_S = 0.1                # longer frame gaps count as this: a stalled camera never causes a jump

Target = tuple[float, float, float]  # x, y, z in mm


@dataclass
class ZoomAnchor:
    """Hand and target (mm) when the zoom was anchored; the zoomed target moves relative to them."""
    hand_xy: tuple[float, float]      # hand position in the global (unzoomed) mapping
    target_xy: tuple[float, float]    # target at that moment
    hand_z: float
    target_z: float


def edge_depth(value: float, low: float, high: float) -> float:
    """Depth of value in the edge band of [low, high]: -1..0 low edge, 0 middle, 0..1 high edge."""
    band = PAN_EDGE_FRACTION * (high - low)
    if value > high - band:
        return min((value - (high - band)) / band, 1.0)
    if value < low + band:
        return -min((low + band - value) / band, 1.0)
    return 0.0


class ZoomWindow:
    """Zoom state: on / off, anchor and edge panning."""

    def __init__(self):
        self.is_on = False
        self.anchor: ZoomAnchor | None = None    # None = anchored on the next hand frame
        self.pan_depth = (0.0, 0.0)              # x / y edge depth of the hand (-1..1), 0 = not panning

    def toggle(self) -> bool:
        """Switch the zoom on / off; returns the new state. Re-anchors, so it never jumps."""
        self.is_on = not self.is_on
        self.forget_anchor()
        return self.is_on

    def forget_anchor(self) -> None:
        """Hand lost (or zoom toggled): anchor again where the hand comes back."""
        self.anchor = None
        self.pan_depth = (0.0, 0.0)

    def apply(self, hand_mm: Target, frame_dt: float, target_mm: Target) -> Target:
        """Hand position (global mapping) -> zoomed target; target_mm = current target, used to anchor."""
        if not self.is_on:
            return hand_mm
        hand_x, hand_y, hand_z = hand_mm
        self.pan(hand_x, hand_y, frame_dt)
        if self.anchor is None:
            target_x, target_y, target_z = target_mm
            self.anchor = ZoomAnchor(hand_xy=(hand_x, hand_y), target_xy=(target_x, target_y),
                                     hand_z=hand_z, target_z=target_z)
        x, y = self.map_xy(hand_x, hand_y)
        return x, y, self.map_z(hand_z)

    def pan(self, hand_x: float, hand_y: float, frame_dt: float) -> None:
        """Hand in the edge band of the box: slide the zoom window that way (deeper = faster)."""
        (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
        self.pan_depth = (edge_depth(hand_x, x_min, x_max), edge_depth(hand_y, y_min, y_max))
        if self.anchor is None:
            return                                   # anchored this frame: nothing to slide yet
        step_mm = V_PAN_MAX_MM_S * min(frame_dt, PAN_MAX_DT_S)
        target_x0, target_y0 = self.anchor.target_xy
        self.anchor.target_xy = (clamp_to_workspace('x', target_x0 + self.pan_depth[0] * step_mm),
                                 clamp_to_workspace('y', target_y0 + self.pan_depth[1] * step_mm))

    def map_xy(self, x: float, y: float) -> tuple[float, float]:
        """Global hand xy -> zoomed target xy: hand motion since the anchor divided by ZOOM_SCALE."""
        if self.anchor is None:
            return x, y
        hand_x0, hand_y0 = self.anchor.hand_xy
        target_x0, target_y0 = self.anchor.target_xy
        return (clamp_to_workspace('x', target_x0 + (x - hand_x0) / ZOOM_SCALE),
                clamp_to_workspace('y', target_y0 + (y - hand_y0) / ZOOM_SCALE))

    def map_z(self, z: float) -> float:
        """Global hand z -> zoomed target z: hand motion since the anchor divided by ZOOM_SCALE_Z."""
        if self.anchor is None:
            return z
        return clamp_to_workspace('z', self.anchor.target_z + (z - self.anchor.hand_z) / ZOOM_SCALE_Z)


def pan_band_mm() -> tuple[float, float]:
    """Width of the edge band in x and y (mm), for drawing."""
    (x_min, x_max), (y_min, y_max) = WORKSPACE_MM['x'], WORKSPACE_MM['y']
    return PAN_EDGE_FRACTION * (x_max - x_min), PAN_EDGE_FRACTION * (y_max - y_min)
