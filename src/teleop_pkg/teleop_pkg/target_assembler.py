import rclpy
import time
import cv2
import math
# ros2 message imports
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Bool, Float64
# ros imports
from rclpy.node import Node
# HandJog imports
from teleop_pkg import hand_depth as hd
from teleop_pkg import hand_position as hp
from teleop_pkg.hand_tracker import HandTracker, draw_hands
from teleop_pkg.limits import WORKSPACE_MM, limit_target


BLUE = (255, 140, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# wrist gestures (from estun_hand_teleop/position_vision_node.py)
J4_MAX_DEG = 90.0        # J4 reached with the hand fully turned
ROLL_DEAD_DEG = 25.0     # hand roll inside +-this -> J4 = 0 (hand edge-on)
ROLL_FULL_DEG = 70.0     # hand roll at which J4 = +-J4_MAX_DEG
J4_SIGN = 1.0            # -1.0 to invert the J4 direction
J4_DEAD_DEG = 2.0        # published J4 changes only by at least this
PITCH_FACING_DEG = 90.0  # left palm facing the camera -> tool horizontal
PITCH_DOWN_DEG = 0.0     # left palm facing the floor  -> tool pointing down
PITCH_DEAD_DEG = 3.0     # published pitch changes only by at least this


def roll_to_j4(roll, dead, full, j4_max):
    """Hand roll (deg) -> J4 (deg): 0 inside +-dead, linear to +-j4_max at +-full."""
    if abs(roll) <= dead:
        return 0.0
    u = min((abs(roll) - dead) / max(full - dead, 1e-6), 1.0)
    return math.copysign(u * j4_max, roll)


def split_hands(hands):
    """(right, left) Hand or None. If MediaPipe labels both hands the same, the one on the
    left of the mirror image is the left hand."""
    if len(hands) >= 2 and hands[0].side == hands[1].side:
        a, b = sorted(hands[:2], key=lambda hand: hand.landmarks[hp.WRIST].x)
        return b._replace(side="Right"), a._replace(side="Left")
    right = next((hand for hand in hands if hand.side == "Right"), None)
    left = next((hand for hand in hands if hand.side == "Left"), None)
    return right, left


class TargetAssembler(Node):

    def __init__(self):
        super().__init__('target_assembler')
        
        self.rate = 30 # Hz

        # map the camera rectangle (x, y) and the hand depth (z) onto the robot workspace;
        # hand_position / hand_depth read these module values at every call
        hp.WORK_X_MM = WORKSPACE_MM['x']
        hp.WORK_Y_MM = WORKSPACE_MM['y']
        hd.Z_MIN_MM, hd.Z_MAX_MM = WORKSPACE_MM['z']

        # initialization
        self.show_skeleton = hp.SHOW_SKELETON
        self.tracker       = HandTracker(hp.CAMERA_INDEX, max_hands=2)
        self.fx, self.fy   = hp.OneEuro(), hp.OneEuro()
        self.depth         = hd.DepthZ()
        self.roll          = hd.HandRoll(self.depth)    # right hand: J4
        self.tilt          = hd.PalmTilt()              # left hand: tool pitch
        self.t_seen_left   = 0.0
        self.gripper       = hp.Gripper()
        self.speed         = hd.HandSpeed3()
        self.pub_closed    = False
        self.t_seen        = 0.0                    # 0 -> filters are reset on the first hand frame, that's intended
        self.t_prev        = time.monotonic()
        self.z_started     = False
        self.robot_tcp     = None            # (x, y, z) mm
        self.robot_tcp_t   = 0.0           # time.monotonic() when it arrived
        self.done          = False
        self.pub_j4, self.j4_started, self.j4_locked          = 0.0, False, True
        self.pub_pitch, self.pitch_started, self.wrist_locked = PITCH_DOWN_DEG, False, True
        self.pub_x, self.pub_y, self.pub_z                    = None, None, None

        # Subscriber
        self.create_subscription(PointStamped, '/hand/tcp_mm', self.get_tcp_pos, 1)

        # Publishers
        self.xyz_pub             = self.create_publisher(PointStamped, '/hand/target_mm', 1)
        self.grip_state_pub      = self.create_publisher(Bool, '/hand/gripper', 1)
        self.tracking_pub        = self.create_publisher(Bool, '/hand/tracking', 1) 
        self.j4_pub              = self.create_publisher(Float64, '/hand/j4_deg', 1)
        self.pitch_pub           = self.create_publisher(Float64, '/hand/tool_pitch_deg', 1)
        self.orient_tracking_pub = self.create_publisher(Bool, '/hand/orient_tracking', 1)


        # main loop
        self.timer = self.create_timer(1.0/self.rate, self.update)

    def get_tcp_pos(self, msg):
        '''read the real tcp position'''
        self.robot_tcp   = (msg.point.x, msg.point.y, msg.point.z)
        self.robot_tcp_t = time.monotonic()
    
    def update(self):
        '''main loop'''
        frame, hands = self.tracker.read()
        if frame is None:
            self.get_logger().warn("Webcam: no frame", throttle_duration_sec=1.0)
            return
        now = time.monotonic()
        h, w = frame.shape[:2]
        rect = hp.work_rect_px(w, h)
        hp.draw_work_rect(frame, rect)
        tracking, inside, ratio = False, True, None

        right, left = split_hands(hands)
        if right is not None:                       # RIGHT hand: position, z, pinch, J4
            lm = right.landmarks
            if now - self.t_seen > hp.LOST_RESET_S:
                self.roll.reset_filter()
                self.j4_started = False
                self.fx.reset()
                self.fy.reset()
                self.depth.reset_filter()
                self.speed.reset()
            self.t_seen, tracking = now, True
            raw_px, raw_py = lm[hp.WRIST].x * w, lm[hp.WRIST].y * h  # pixel wrist coordinates
            px, py = self.fx(raw_px, now), self.fy(raw_py, now)
            x, y, inside = hp.px_to_robot(px, py, rect)
            z = self.depth.update(lm, w, h, now)
            self.speed.update(x, y, self.depth.z_cont, now)
            if self.pub_x is None or math.hypot(x - self.pub_x, y - self.pub_y) >= hp.MIN_CHANGE_MM:
                self.pub_x, self.pub_y = x, y
            if not self.depth.locked and (not self.z_started or z != self.pub_z):
                self.pub_z, self.z_started = z, True       # dead band already in DepthZ
            
            roll = self.roll.update(lm, w, h, now)
            if not self.j4_locked and roll is not None:
                j4 = J4_SIGN * roll_to_j4(roll, ROLL_DEAD_DEG, ROLL_FULL_DEG, J4_MAX_DEG)
                if (not self.j4_started or abs(j4 - self.pub_j4) >= J4_DEAD_DEG
                        or (j4 == 0.0) != (self.pub_j4 == 0.0)):
                    self.pub_j4, self.j4_started = j4, True
            ratio = hp.pinch_ratio(lm, w, h)
            cv2.circle(frame, (int(raw_px), int(raw_py)), 4, hp.GREY, -1)
            cv2.circle(frame, (int(px), int(py)), 7, hp.WHITE, 2)
            tip_t = (int(lm[hp.THUMB_TIP].x * w), int(lm[hp.THUMB_TIP].y * h))
            tip_i = (int(lm[hp.INDEX_TIP].x * w), int(lm[hp.INDEX_TIP].y * h))
            cv2.line(frame, tip_t, tip_i, hp.RED if self.gripper.closed else hp.YELLOW, 2)

        if not tracking:
            self.speed.stop()

        left_seen, orient_tracking = False, False
        if left is not None:                        # LEFT hand: tool pitch
            if now - self.t_seen_left > hp.LOST_RESET_S:
                self.tilt.reset_filter()
                self.pitch_started = False
            self.t_seen_left, left_seen = now, True
            tilt = self.tilt.update(left.landmarks, w, h, now)
            if not self.wrist_locked and not self.tilt.turned and tilt is not None:
                orient_tracking = True
                pitch = PITCH_FACING_DEG + tilt * (PITCH_DOWN_DEG - PITCH_FACING_DEG)
                if not self.pitch_started or abs(pitch - self.pub_pitch) >= PITCH_DEAD_DEG:
                    self.pub_pitch, self.pitch_started = pitch, True

        if self.show_skeleton:
            draw_hands(frame, [hd_ for hd_ in (right, left) if hd_ is not None],
                       {"Right": "POSITION", "Left": "WRIST"})

        closed = self.gripper.update(ratio) # choose if the grip is open or closed
        
        if closed != self.pub_closed:
            self.get_logger().info(f"Gripper: {'CLOSE' if closed else 'OPEN'}")
            self.pub_closed = closed

        # no target until the first hand frame
        sx = sy = sz = None
        limit = ""
        if self.pub_z is not None:
            sx, sy, sz, limit = limit_target(self.pub_x, self.pub_y, self.pub_z)  # arm limits

        # publishing section
        self.tracking_pub.publish(Bool(data=tracking))
        self.grip_state_pub.publish(Bool(data=self.pub_closed))
        if tracking and sz is not None:
            msg = PointStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'estun_world'
            msg.point.x, msg.point.y, msg.point.z = sx, sy, sz
            self.xyz_pub.publish(msg)
        # wrist: J4 only while the right hand drives it, pitch only while the left hand drives it
        if tracking and self.j4_started and not self.j4_locked:
            self.j4_pub.publish(Float64(data=float(self.pub_j4)))
        if orient_tracking:
            self.pitch_pub.publish(Float64(data=float(self.pub_pitch)))
        self.orient_tracking_pub.publish(Bool(data=orient_tracking))

        # target point drawn
        if sz is not None:
            tx, ty = hp.robot_to_px(sx, sy, rect)
            u = (sz - hd.Z_MIN_MM) / max(hd.Z_MAX_MM - hd.Z_MIN_MM, 1e-6)
            cv2.circle(frame, (tx, ty), int(13 - 7 * u), hp.RED if self.pub_closed else hp.GREEN, -1)

        # robot feedback
        robot_z = None
        if self.robot_tcp is not None and now - self.robot_tcp_t < 1.0:
            tcp = self.robot_tcp
            rx, ry = hp.robot_to_px(tcp[0], tcp[1], rect)
            cv2.circle(frame, (rx, ry), 7, BLUE, -1)
            if sz is not None:
                cv2.line(frame, (rx, ry), (tx, ty), BLUE, 1)
                err = math.dist((sx, sy, sz), tcp)
                cv2.putText(frame, f"robot x{tcp[0]:.0f} y{tcp[1]:.0f} z{tcp[2]:.0f}  error {err:.0f} mm",
                            (rect[0] + 6, rect[1] + 20), FONT, 0.45, BLUE, 1)
            robot_z = tcp[2]

        # graphical interface
        hd.draw_z_gauge(frame, rect, self.pub_z, robot_z, self.depth)
        if self.pub_z is not None:
            hp.draw_status(frame, self.pub_x, self.pub_y, self.speed.v, 0.0, self.pub_closed, ratio,
                           tracking, inside, 1.0 / max(now - self.t_prev, 1e-6))
            cv2.putText(frame, f"z {self.pub_z:6.1f} mm", (200, 48), FONT, 0.6,
                        hp.YELLOW if self.depth.locked else hp.WHITE, 2)
        else:
            cv2.putText(frame, "waiting for a hand...", (10, 24), FONT, 0.6, hp.YELLOW, 2)
        if limit:
            cv2.putText(frame, f"LIMIT: {limit}", (200, 72), FONT, 0.6, (0, 165, 255), 2)

        # wrist status: J4 (right hand) and pitch (left hand)
        r = self.roll.roll
        text = f"RIGHT: J4 {self.pub_j4:5.0f} deg" + (f"  (hand roll {r:4.0f} deg)" if r is not None else "")
        col = hp.WHITE
        if self.j4_locked:
            text, col = text + "  LOCKED (J)", hp.YELLOW
        elif r is not None and abs(r) <= ROLL_DEAD_DEG:
            text += "  neutral"
        cv2.putText(frame, text, (10, 140), FONT, 0.55, col, 2)

        tilt = self.tilt.tilt
        text = f"LEFT: pitch {self.pub_pitch:4.0f} deg" + (f"  (palm tilt {tilt * 100:3.0f}%)" if tilt is not None else "")
        col = hp.WHITE
        if self.wrist_locked:
            text, col = text + "  LOCKED (W)", hp.YELLOW
        elif not left_seen:
            text, col = text + "  no left hand: held", hp.YELLOW
        elif self.tilt.turned:
            text, col = text + "  palm turned: held", hp.YELLOW
        if self.tilt.down is None:
            text += "  (calibrate: L facing, D down)"
        cv2.putText(frame, text, (10, 116), FONT, 0.55, col, 2)

        self.t_prev = now
        if self.robot_tcp is not None and now - self.robot_tcp_t < 1.0:
            txt, col = "robot feedback OK", hp.GREEN
        else:
            txt, col = "no robot feedback", hp.RED
        cv2.putText(frame, txt, (w - 300, h - 15), FONT, 0.5, col, 2)
        cv2.imshow("Target assembler (Q = quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):                      # Q or Esc
            self.get_logger().info("Quit requested")
            self.done = True
        elif key == ord("r"):
            self.fx.reset()
            self.fy.reset()
            self.tilt.reset_filter()
            self.roll.reset_filter()
            self.depth.reset_filter()
        elif key == ord("s"):
            self.show_skeleton = not self.show_skeleton
        elif key == ord("n"):
            self.depth.set_near()
            self.get_logger().info(f"Z calibration: NEAR = {self.depth.near:.0f} px (saved)")
        elif key == ord("f"):
            self.depth.set_far()
            self.get_logger().info(f"Z calibration: FAR = {self.depth.far:.0f} px (saved)")
        elif key == ord("z") and self.pub_z is not None:
            self.depth.locked = not self.depth.locked
            self.get_logger().info(f"Z {'LOCKED at %.1f' % self.pub_z if self.depth.locked else 'free'}")
        elif key == ord("l"):
            self.tilt.set_front()
            if self.tilt.front:
                self.get_logger().info(f"Left tilt calibration: PALM FACING aspect = {self.tilt.front:.2f} (saved)")
        elif key == ord("d"):
            self.tilt.set_down()
            if self.tilt.down:
                self.get_logger().info(f"Left tilt calibration: PALM DOWN aspect = {self.tilt.down:.2f} (saved)")
        elif key == ord("j"):
            self.j4_locked = not self.j4_locked
            self.get_logger().info(f"J4 {'LOCKED at %.0f deg' % self.pub_j4 if self.j4_locked else 'free'}")
        elif key == ord("w"):
            self.wrist_locked = not self.wrist_locked
            self.get_logger().info(f"Wrist {'LOCKED at %.0f deg' % self.pub_pitch if self.wrist_locked else 'free'}")



def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TargetAssembler()
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.tracker.close()       # releases the webcam and closes the OpenCV window
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
