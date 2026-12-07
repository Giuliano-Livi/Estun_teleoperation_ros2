import rclpy
import time
import cv2
import math
# ros2 message imports
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Bool
# ros imports
from rclpy.node import Node
# HandJog imports
from teleop_pkg import hand_depth as hd
from teleop_pkg import hand_position as hp
from teleop_pkg.hand_tracker import HandTracker, draw_hands
from teleop_pkg.limits import WORKSPACE_MM, limit_target


BLUE = (255, 140, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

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
        self.tracker = HandTracker(hp.CAMERA_INDEX, max_hands=1)
        self.fx, self.fy = hp.OneEuro(), hp.OneEuro()
        self.depth = hd.DepthZ()
        self.gripper = hp.Gripper()
        self.speed = hd.HandSpeed3()
        self.pub_x, self.pub_y, self.pub_z = None, None, None
        self.pub_closed = False
        self.t_seen = 0.0                    # 0 -> filters are reset on the first hand frame, that's intended
        self.t_prev = time.monotonic()
        self.z_started = False
        self.robot_tcp = None            # (x, y, z) mm
        self.robot_tcp_t = 0.0           # time.monotonic() when it arrived
        self.done = False

        # Subscriber
        self.create_subscription(PointStamped, '/hand/tcp_mm', self.get_tcp_pos, 1)

        # Publishers
        self.xyz_pub        = self.create_publisher(PointStamped, '/hand/target_mm', 1)
        self.grip_state_pub = self.create_publisher(Bool, '/hand/gripper', 1)
        self.tracking_pub   = self.create_publisher(Bool, '/hand/tracking', 1) 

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

        if hands:
            lm = hands[0].landmarks
            if now - self.t_seen > hp.LOST_RESET_S:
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
            ratio = hp.pinch_ratio(lm, w, h)
            if self.show_skeleton:
                draw_hands(frame, hands)
            cv2.circle(frame, (int(raw_px), int(raw_py)), 4, hp.GREY, -1)
            cv2.circle(frame, (int(px), int(py)), 7, hp.WHITE, 2)
            tip_t = (int(lm[hp.THUMB_TIP].x * w), int(lm[hp.THUMB_TIP].y * h))
            tip_i = (int(lm[hp.INDEX_TIP].x * w), int(lm[hp.INDEX_TIP].y * h))
            cv2.line(frame, tip_t, tip_i, hp.RED if self.gripper.closed else hp.YELLOW, 2)
        
        if not tracking:
            self.speed.stop()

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
