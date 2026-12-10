"""Live plot of the joint speeds, for debugging speed spikes on the real robot.

Not part of the teleoperation: it only listens, publishes nothing.
    measured   (blue)    d(position)/dt of /joint_states (250 Hz, message time stamps), taken over
                         at least DIFF_WINDOW_S: the commands change every 10 ms, so differentiating
                         consecutive 4 ms samples would show fake spikes (a 10 ms step seen in 4 ms)
    commanded  (orange)  d(command)/dt of /forward_position_controller/commands (100 Hz, arrival time)
    red dots             measured samples above the joint speed limit (joint_limits.yaml)
One subplot per joint, last WINDOW_S seconds. SPACE = freeze / resume the plot to look at a spike.

    source /ws/_out/install/setup.bash
    python3 /ws/src/teleop_pkg/tools/joint_speed_plot.py
"""
import math
import threading
from collections import deque

import matplotlib.pyplot as plt
import rclpy
from matplotlib.animation import FuncAnimation
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

WINDOW_S = 5.0                                         # seconds shown
JOINT_NAMES = [f"joint_{i}" for i in range(1, 7)]
V_LIMIT = (0.43, 0.36, 0.45, 0.57, 0.61, 0.72)         # rad/s, joint_limits.yaml (estun_mini)
KEEP = 4000                                            # samples kept per series (> WINDOW_S * 250 Hz)
DIFF_WINDOW_S = 0.04                                   # measured speed over >= 4 command periods (10 ms):
#                                                        shorter windows alias the 100 Hz command steps
#                                                        against the 250 Hz samples (fake spikes)


class SpeedListener(Node):
    def __init__(self):
        super().__init__("joint_speed_plot")
        self.meas = deque(maxlen=KEEP)     # (t, [v1..v6]) rad/s
        self.cmd = deque(maxlen=KEEP)
        self.recent = deque(maxlen=50)     # recent (t, [q1..q6]) for the windowed derivative
        self.prev_cmd = None
        qos = QoSProfile(depth=100)        # do not drop /joint_states samples
        self.create_subscription(JointState, "/joint_states", self.on_joints, qos)
        self.create_subscription(Float64MultiArray, "/forward_position_controller/commands",
                                 self.on_command, qos)

    def on_joints(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if not all(n in pos for n in JOINT_NAMES):
            return
        q = [pos[n] for n in JOINT_NAMES]
        t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self.recent and t <= self.recent[-1][0]:
            return                                         # repeated / old stamp
        self.recent.append((t, q))
        # newest sample at least DIFF_WINDOW_S older than this one
        old = next((s for s in reversed(self.recent) if t - s[0] >= DIFF_WINDOW_S), None)
        if old is not None:
            dt = t - old[0]
            self.meas.append((t, [(a - b) / dt for a, b in zip(q, old[1])]))

    def on_command(self, msg):
        if len(msg.data) != 6:
            return
        q = list(msg.data)
        t = self.get_clock().now().nanoseconds * 1e-9      # no stamp in this message: arrival time
        if self.prev_cmd is not None:
            dt = t - self.prev_cmd[0]
            if dt > 1e-4:
                self.cmd.append((t, [(a - b) / dt for a, b in zip(q, self.prev_cmd[1])]))
        self.prev_cmd = (t, q)


def main():
    rclpy.init()
    node = SpeedListener()

    def spin():
        try:
            rclpy.spin(node)
        except Exception:                                  # shutdown while spinning: just stop
            pass

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    fig.canvas.manager.set_window_title("Joint speeds (SPACE = freeze)")
    axes = axes.ravel()
    lines = []
    for i, ax in enumerate(axes):
        lm, = ax.plot([], [], color="#1f77b4", lw=1.0, label="measured")
        lc, = ax.plot([], [], color="#ff7f0e", lw=1.0, ls="--", label="commanded")
        sp, = ax.plot([], [], "o", color="red", ms=4, label="above limit")
        for s in (1, -1):
            ax.axhline(s * V_LIMIT[i], color="grey", lw=0.8, ls=":")
        title = ax.set_title(f"J{i + 1}", fontsize=10)
        ax.set_ylabel("rad/s")
        ax.grid(alpha=0.3)
        lines.append((lm, lc, sp, title))
    axes[0].legend(loc="upper left", fontsize=7)
    for ax in axes[3:]:
        ax.set_xlabel("time [s]")
    state = {"frozen": False}

    def on_key(event):
        if event.key == " ":
            state["frozen"] = not state["frozen"]
            fig.canvas.manager.set_window_title(
                "Joint speeds  FROZEN (SPACE = resume)" if state["frozen"] else "Joint speeds (SPACE = freeze)")

    fig.canvas.mpl_connect("key_press_event", on_key)

    def refresh(_):
        if state["frozen"]:
            return []
        meas, cmd = list(node.meas), list(node.cmd)
        if not meas and not cmd:
            return []
        t_end = max(s[-1][0] for s in (meas, cmd) if s)
        meas = [m for m in meas if m[0] >= t_end - WINDOW_S]
        cmd = [c for c in cmd if c[0] >= t_end - WINDOW_S]
        for i, (lm, lc, sp, title) in enumerate(lines):
            tm = [m[0] - t_end for m in meas]
            vm = [m[1][i] for m in meas]
            tc = [c[0] - t_end for c in cmd]
            vc = [c[1][i] for c in cmd]
            lm.set_data(tm, vm)
            lc.set_data(tc, vc)
            over = [(t, v) for t, v in zip(tm, vm) if abs(v) > V_LIMIT[i]]
            sp.set_data([o[0] for o in over], [o[1] for o in over])
            peak = max([abs(v) for v in vm] + [0.0])
            title.set_text(f"J{i + 1}   peak {peak:.2f} rad/s ({math.degrees(peak):.0f} deg/s)"
                           + (f"   {len(over)} over limit" if over else ""))
            ax = axes[i]
            ax.set_xlim(-WINDOW_S, 0.0)
            top = max([abs(v) for v in vm + vc] + [V_LIMIT[i] * 1.2])
            ax.set_ylim(-1.1 * top, 1.1 * top)
        return []

    anim = FuncAnimation(fig, refresh, interval=100, cache_frame_data=False)  # noqa: F841 (keep a reference)
    plt.tight_layout()
    try:
        plt.show()                                         # until the window is closed (or Ctrl+C)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()                               # stops the spin thread first
        spinner.join(timeout=1.0)
        node.destroy_node()


if __name__ == "__main__":
    main()
