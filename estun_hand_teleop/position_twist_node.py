"""Right hand -> tool TIP position, left hand -> tool pitch. TwistStamped for MoveIt Servo.

Two independent proportional loops, sent together in the same twist:
    POSITION  (right hand: /hand/target_mm, /hand/tracking)
              v = feedforward * v_hand + gain_per_s * (target - follow point), limited to
              max_speed_mps, Estun frame, mm. v_hand = speed of the target (low-pass, ff_tau_s):
              the robot moves with the hand at once, the gain only removes what is left. Without
              it the robot trails the hand by v / gain (0.1 m/s / 3 = 33 mm).
              The follow point (servo_bridge, /hand/follow_mm) is the wrist (J5 axis) + the
              wrist-TCP distance straight down: the TCP while the tool points down. So the right
              hand moves the wrist (J1-J3), and the point does not move while the tool turns.
    J4        (right hand turned about the forearm: /hand/j4_deg)
              dJ4/dt = j4_gain_per_s * (wanted J4 - J4), limited to max_wrist_speed_rps; sent as a
              rotation about the forearm (J4) axis through the wrist, so ONLY J4 moves (the wrist
              stays, J5 and J6 do not change). Runs while the right hand is tracked.
    PITCH     (left hand: /hand/tool_pitch_deg, /hand/orient_tracking)
              w = wrist_gain_per_s * (wanted pitch - current pitch) about the J5 axis, limited to
              max_wrist_speed_rps. Pitch: 0 = tool pointing down, 90 = horizontal, pointing away
              from the base. The current pitch comes from TF, measured in the plane J5 turns in.
The tool turns about the WRIST (servo_bridge): the left hand moves only J5, the tip swings with
the tool. The two hands do not fight each other, and the arm is not dragged into a singularity.
Each loop runs only while its own hand is tracked and its inputs are fresh:
    right hand lost -> the wrist stays where it is    left hand lost -> the orientation is held
WRIST SINGULARITY GUARD. J5 = 0 puts the link after J5 in line with the forearm (J3 - J5 link).
|J5| = angle between the forearm (J4) axis and the tool (J6) axis, kept above j5_min_deg.
J5 changes for two reasons, both are handled:
    left hand   rotation about the J5 axis: its rate IS dJ5/dt
    right hand  moving the wrist with the tool orientation fixed tilts the forearm, so J5 changes
                too. Predicted from the arm geometry (TF: shoulder, elbow, forearm axis) and the
                linear velocity about to be sent (j5_arm_rate).
With d = |J5| - j5_min, the total J5 speed towards 0 is limited to min(gain * d, sqrt(2 a d))
(a = 0.8 * max_ang_accel_rps2: the wrist can always brake in time). If the right hand would go
faster, the wrist turns outwards to compensate (the tip swings a little); if even
max_wrist_speed_rps is not enough, the arm is slowed down. Below the margin J5 is pushed back out,
even without the left hand. A pitch beyond the margin is simply not reached. Every other safety layer (stale, TF, Servo halt, Estun region,
acceleration limits) is in servo_bridge.ServoBridge.

Parameters (besides the ServoBridge ones). All of these, and max_accel_mps2 / max_ang_accel_rps2,
can be changed while running:  ros2 param set /position_twist gain_per_s 5.0
    gain_per_s           6.0     velocity per metre of error (1/s)
    feedforward          1.0     share of the hand speed sent directly (0 = pure P loop)
    ff_tau_s             0.10    low-pass of the hand speed (more = smoother, later)
    max_speed_mps        0.03    speed limit while following (max 0.1)
    deadband_mm          2.0     errors below this are ignored (no chatter around the target)
    wrist_gain_per_s     3.0     angular velocity per radian of pitch error (1/s)
    max_wrist_speed_rps  0.5     angular speed limit (max 1.0)
    wrist_deadband_deg   1.0     pitch errors below this are ignored
    j5_min_deg           20.0    |J5| is kept above this (wrist singularity at 0), 0 = guard off
    j4_gain_per_s        3.0     J4 rate per radian of J4 error (1/s)
    j4_limit_deg         170.0   wanted J4 clamped to +-this (joint limit 190)
    j4_deadband_deg      1.0     J4 errors below this are ignored
Publishes /hand/follow_error_mm (Point): target - follow point, for tuning (rqt_plot, PlotJuggler).
"""

import math

import rclpy
from geometry_msgs.msg import Point
from rcl_interfaces.msg import SetParametersResult
from std_msgs.msg import Bool, Float64

from estun_hand_teleop.servo_bridge import ServoBridge, cross, dot


class PositionTwist(ServoBridge):
    def __init__(self):
        super().__init__("position_twist")
        self.gain = self.declare_parameter("gain_per_s", 6.0).value
        self.ff_gain = self.declare_parameter("feedforward", 1.0).value
        self.ff_tau = self.declare_parameter("ff_tau_s", 0.10).value
        self.max_speed = self.declare_parameter("max_speed_mps", 0.03).value
        self.deadband_mm = self.declare_parameter("deadband_mm", 2.0).value
        self.wrist_gain = self.declare_parameter("wrist_gain_per_s", 3.0).value
        self.max_wrist_speed = self.declare_parameter("max_wrist_speed_rps", 0.5).value
        self.wrist_deadband = math.radians(self.declare_parameter("wrist_deadband_deg", 1.0).value)
        self.j5_min = math.radians(self.declare_parameter("j5_min_deg", 20.0).value)
        if not 0.0 <= self.j5_min < math.radians(90.0):
            raise ValueError("j5_min_deg must be in [0, 90)")
        self.j5_side = 1.0               # side of the singularity J5 is on (kept when J5 is ~0)
        self.j4_gain = self.declare_parameter("j4_gain_per_s", 3.0).value
        self.j4_limit = math.radians(self.declare_parameter("j4_limit_deg", 170.0).value)
        self.j4_deadband = math.radians(self.declare_parameter("j4_deadband_deg", 1.0).value)
        if self.j4_gain <= 0.0 or not 0.0 < self.j4_limit <= math.radians(185.0) or self.j4_deadband < 0.0:
            raise ValueError("j4_gain_per_s > 0, j4_limit_deg in (0, 185], j4_deadband_deg >= 0")
        self.j4_target, self.j4_time = None, self.clock.now()
        self.j5_limited = False
        if self.gain <= 0.0 or self.deadband_mm < 0.0 or self.wrist_gain <= 0.0 or self.wrist_deadband < 0.0:
            raise ValueError("gain_per_s and wrist_gain_per_s must be positive, deadbands >= 0")
        if not 0.0 < self.max_speed <= self.speed_cap:
            raise ValueError(f"max_speed_mps must be in (0, speed_cap_mps = {self.speed_cap}] m/s")
        if not 0.0 < self.max_wrist_speed <= self.angular_cap:
            raise ValueError(f"max_wrist_speed_rps must be in (0, angular_cap_rps = {self.angular_cap}] rad/s")
        if not 0.0 <= self.ff_gain <= 1.5 or not 0.0 <= self.ff_tau <= 1.0:
            raise ValueError("feedforward must be in [0, 1.5], ff_tau_s in [0, 1]")
        self.target, self.target_time = None, self.clock.now()
        self.hand_v = [0.0, 0.0, 0.0]    # target speed, m/s, low-pass filtered (feedforward)
        self.error_pub = self.create_publisher(Point, "/hand/follow_error_mm", 10)
        self.add_on_set_parameters_callback(self.on_parameters)
        self.tracking, self.tracking_time = False, self.clock.now()
        self.pitch, self.pitch_time = None, self.clock.now()
        self.orient, self.orient_time = False, self.clock.now()
        self.create_subscription(Point, "/hand/target_mm", self.on_target, 10)
        self.create_subscription(Bool, "/hand/tracking", self.on_tracking, 10)
        self.create_subscription(Float64, "/hand/tool_pitch_deg", self.on_pitch, 10)
        self.create_subscription(Bool, "/hand/orient_tracking", self.on_orient, 10)
        self.create_subscription(Float64, "/hand/j4_deg", self.on_j4, 10)
        self.get_logger().info(f"Waiting for /hand/target_mm; max speed {self.max_speed} m/s")

    # name -> (attribute, conversion, check(node, converted value)). The caps are not tunable live.
    TUNABLE = {
        "gain_per_s": ("gain", float, lambda n, v: v > 0.0),
        "feedforward": ("ff_gain", float, lambda n, v: 0.0 <= v <= 1.5),
        "ff_tau_s": ("ff_tau", float, lambda n, v: 0.0 <= v <= 1.0),
        "max_speed_mps": ("max_speed", float, lambda n, v: 0.0 < v <= n.speed_cap),
        "deadband_mm": ("deadband_mm", float, lambda n, v: v >= 0.0),
        "wrist_gain_per_s": ("wrist_gain", float, lambda n, v: v > 0.0),
        "max_wrist_speed_rps": ("max_wrist_speed", float, lambda n, v: 0.0 < v <= n.angular_cap),
        "wrist_deadband_deg": ("wrist_deadband", lambda v: math.radians(float(v)), lambda n, v: v >= 0.0),
        "j5_min_deg": ("j5_min", lambda v: math.radians(float(v)), lambda n, v: 0.0 <= v < math.pi / 2),
        "max_accel_mps2": ("max_accel", float, lambda n, v: v > 0.0),
        "max_ang_accel_rps2": ("max_ang_accel", float, lambda n, v: v > 0.0),
        "j4_gain_per_s": ("j4_gain", float, lambda n, v: v > 0.0),
        "j4_limit_deg": ("j4_limit", lambda v: math.radians(float(v)), lambda n, v: 0.0 < v <= math.radians(185.0)),
        "j4_deadband_deg": ("j4_deadband", lambda v: math.radians(float(v)), lambda n, v: v >= 0.0),
    }

    def on_parameters(self, parameters):
        """Live tuning: check every value first, then apply them all (or none)."""
        new = {}
        for p in parameters:
            if p.name not in self.TUNABLE:
                continue
            attr, convert, ok = self.TUNABLE[p.name]
            try:
                value = convert(p.value)
            except (TypeError, ValueError):
                return SetParametersResult(successful=False, reason=f"{p.name}: not a number")
            if not ok(self, value):
                return SetParametersResult(successful=False, reason=f"{p.name}: {p.value} out of range")
            new[attr] = value
        for attr, value in new.items():
            setattr(self, attr, value)
        for p in parameters:
            if p.name in self.TUNABLE:
                self.get_logger().info(f"{p.name} = {p.value}")
        return SetParametersResult(successful=True)

    def on_target(self, message):
        now = self.clock.now()
        new = (message.x, message.y, message.z)
        if not all(map(math.isfinite, new)):
            return
        dt = self.age_s(self.target_time)
        if self.target is not None and self.tracking and 0.005 < dt < 0.2:
            raw = [(n - o) / 1000.0 / dt for n, o in zip(new, self.target)]       # m/s
            if math.hypot(*raw) > 1.5:            # a jump (hand found again), not a motion
                self.hand_v = [0.0, 0.0, 0.0]
            else:
                a = dt / (self.ff_tau + dt)
                self.hand_v = [a * r + (1.0 - a) * v for r, v in zip(raw, self.hand_v)]
        else:
            self.hand_v = [0.0, 0.0, 0.0]
        self.target, self.target_time = new, now

    def on_tracking(self, message):
        self.tracking, self.tracking_time = message.data, self.clock.now()

    def on_pitch(self, message):
        if math.isfinite(message.data):
            self.pitch, self.pitch_time = math.radians(message.data), self.clock.now()

    def on_j4(self, message):
        if math.isfinite(message.data):
            self.j4_target, self.j4_time = math.radians(message.data), self.clock.now()

    def on_orient(self, message):
        self.orient, self.orient_time = message.data, self.clock.now()

    def left_hand_ok(self):
        """The left hand drives the orientation: tracked, and both its inputs are fresh."""
        return (self.orient and self.pitch is not None
                and self.age_s(self.orient_time) <= self.stale_s
                and self.age_s(self.pitch_time) <= self.stale_s)

    def hand_ok(self):
        return (self.target is not None and self.tracking and self.follow_mm is not None
                and self.age_s(self.target_time) <= self.stale_s
                and self.age_s(self.tracking_time) <= self.stale_s)

    def desired_velocity(self, position):
        stop = [0.0, 0.0, 0.0]
        if not self.hand_ok():
            return stop
        error = [(t - p) / 1000.0 for t, p in zip(self.target, self.follow_mm)]   # m
        self.error_pub.publish(Point(x=error[0] * 1000.0, y=error[1] * 1000.0, z=error[2] * 1000.0))
        distance = math.hypot(*error)
        v = [self.ff_gain * h for h in self.hand_v]                            # move with the hand
        if distance * 1000.0 >= self.deadband_mm:
            v = [vi + self.gain * e for vi, e in zip(v, error)]                # remove the error
        speed = math.hypot(*v)
        if speed > self.max_speed:
            v = [vi * self.max_speed / speed for vi in v]
        return v

    def pitch_error(self):
        """Signed angle (rad) about the J5 axis from the current to the wanted tool direction."""
        wx, wy = self.wrist_m[0], self.wrist_m[1]
        r = math.hypot(wx, wy)
        out = (wx / r, wy / r) if r > 1e-3 else (1.0, 0.0)          # away from the base
        s, c = math.sin(self.pitch), math.cos(self.pitch)
        want = (s * out[0], s * out[1], -c)
        a = self.wrist_axis
        # project both directions on the plane J5 turns in, then the angle between them about a
        now = [z - dot(self.tool_z, a) * ai for z, ai in zip(self.tool_z, a)]
        goal = [w - dot(want, a) * ai for w, ai in zip(want, a)]
        return math.atan2(dot(a, cross(now, goal)), dot(now, goal))

    def desired_angular(self, position):
        """Rotation about the J5 axis only, so rate = dJ5/dt."""
        if position is None or self.wrist_m is None:
            return [0.0, 0.0, 0.0]
        rate = 0.0                                    # no left hand: hold the orientation
        if self.left_hand_ok():
            error = self.pitch_error()
            if abs(error) >= self.wrist_deadband:
                rate = max(-self.max_wrist_speed, min(self.max_wrist_speed, self.wrist_gain * error))
        rate = self.guard_j5(rate)
        w = [rate * a for a in self.wrist_axis]
        # J4: rotation about the J4 axis (= -forearm x) through the wrist: only J4 changes
        rate4 = self.j4_rate()
        if rate4 and self.forearm_x is not None:
            w = [wi - rate4 * f for wi, f in zip(w, self.forearm_x)]
        return w

    def j4_rate(self):
        """dJ4/dt wanted (rad/s): 0 without a fresh J4 target from the right hand."""
        if (self.j4 is None or self.j4_target is None or not self.hand_ok()
                or self.age_s(self.j4_time) > self.stale_s):
            return 0.0
        target = max(-self.j4_limit, min(self.j4_limit, self.j4_target))
        error = target - self.j4
        if abs(error) < self.j4_deadband:
            return 0.0
        return max(-self.max_wrist_speed, min(self.max_wrist_speed, self.j4_gain * error))

    def j5_arm_rate(self, v):
        """dJ5/dt (rad/s) caused by moving the wrist at v (m/s, base_link) with the tool orientation fixed.

        The arm (J1..J3) is planar: the forearm turns in the vertical plane through the J1 axis at
        theta_dot (from the 2-link geometry shoulder - elbow - wrist) and about the vertical at
        phi_dot. |J5| = acos(forearm . tool), so d|J5|/dt = -(d forearm/dt . tool) / sin|J5|.
        None if the geometry is unknown or degenerate (arm stretched, wrist on the J1 axis).
        """
        if None in (self.shoulder_m, self.elbow_m, self.forearm_x, self.wrist_m, self.tool_z, self.j5):
            return None
        p, f, t = self.wrist_m, self.forearm_x, self.tool_z
        r2 = p[0] * p[0] + p[1] * p[1]
        s5 = math.sin(abs(self.j5))
        if r2 < 1e-6 or s5 < 1e-3:
            return None
        r = math.sqrt(r2)
        er = (p[0] / r, p[1] / r)

        def plane(a):                                 # (radial, vertical) components
            return a[0] * er[0] + a[1] * er[1], a[2]

        upper = plane([e - s for e, s in zip(self.elbow_m, self.shoulder_m)])
        fore = plane([w - e for w, e in zip(p, self.elbow_m)])
        vr, vz = plane(v)
        # wrist velocity in the plane = alpha_dot * perp(upper) + theta_dot * perp(fore),
        # perp(a) = (-a_z, a_r): solve for theta_dot (absolute forearm rate)
        up, fp = (-upper[1], upper[0]), (-fore[1], fore[0])
        det = up[0] * fp[1] - up[1] * fp[0]
        if abs(det) < 1e-6:
            return None
        theta_dot = (up[0] * vz - up[1] * vr) / det
        phi_dot = (p[0] * v[1] - p[1] * v[0]) / r2
        fr, fz = plane(f)
        fdot = [theta_dot * -fz * er[0] - phi_dot * f[1],
                theta_dot * -fz * er[1] + phi_dot * f[0],
                theta_dot * fr]
        return self.j5_side * -dot(fdot, t) / s5

    def guard_j5(self, rate):
        """Keep |J5| >= j5_min, whatever moves it (left-hand rotation or right-hand motion)."""
        if self.j5_min <= 0.0 or self.j5 is None:
            return rate
        if abs(self.j5) > 1e-3:
            self.j5_side = 1.0 if self.j5 > 0.0 else -1.0
        side = self.j5_side
        margin = abs(self.j5) - self.j5_min           # < 0: inside the margin
        if margin <= 0.0:
            allowed = self.wrist_gain * margin        # negative: J5 must go out
        else:
            allowed = min(self.wrist_gain * margin, math.sqrt(2.0 * 0.8 * self.max_ang_accel * margin))
        floor = -allowed                              # slowest allowed total outward J5 speed
        arm = self.j5_arm_rate(self.linear_target) or 0.0
        out_arm = side * arm                          # > 0: the right hand moves J5 away from 0
        out_rot = side * rate                         # > 0: the rotation moves J5 away from 0
        limited = out_rot + out_arm < floor
        if limited:
            out_rot = floor - out_arm                 # turn the wrist just enough
            if out_rot > self.max_wrist_speed:        # not enough: slow the arm down as well
                if out_arm < 0.0:
                    self.linear_scale = min(max((self.max_wrist_speed - floor) / -out_arm, 0.0), 1.0)
                out_rot = self.max_wrist_speed
        if limited != self.j5_limited:
            self.j5_limited = limited
            if limited:
                self.get_logger().warn(
                    f"J5 at {math.degrees(self.j5):.0f} deg: wrist held {math.degrees(self.j5_min):.0f} deg "
                    "away from the singularity (tool in line with the forearm)")
        return side * out_rot


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PositionTwist()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except ValueError as error:
        rclpy.logging.get_logger("position_twist").error(str(error))
        return 1
    finally:
        if node is not None:
            if rclpy.ok():
                node.stop()
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
