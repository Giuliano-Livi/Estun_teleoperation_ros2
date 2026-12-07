import math
import rclpy
# message types
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Bool
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
from moveit_msgs.srv import GetPositionIK
from geometry_msgs.msg import PoseStamped
from estun_msgs.srv import SetDo
# other ros related
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.node import Node
# workspace shared with target_assembler
from teleop_pkg.limits import WORKSPACE_MM

class TeleopCommunication(Node):
    BASE_FRAME     = 'base_link'
    TOOL_FRAME     = "tool0"
    BOX            = tuple((lo / 1000.0, hi / 1000.0)                    # m, x / y / z limits
                           for lo, hi in (WORKSPACE_MM[a] for a in 'xyz'))
    DEAD_BAND      = 0.002            # m
    TARGET_TIMEOUT = 0.5         # s
    MAX_JOINT_STEP = 1.5         # rad, larger = IK flip (a real flip is close to pi)
    V_MAX          = 5        # m/s, max Cartesian speed of the setpoint
    J5_MIN         = math.radians(5.0)  # wrist singularity margin
    GRIPPER_PORT   = 29


    def __init__(self):
        super().__init__('teleop_communication')
        self.rate         = 100 # rate of main loop
        self.xyz_target   = None
        self.grip_state   = False
        self.tracking     = False
        self.tcp_pos      = None
        self.tcp_rot      = None
        self.joint_names  = [f'joint_{i}' for i in range(1,7)]
        self.joints       = None
        self.joint_stamp  = None
        self.target_stamp = None
        self.tcp_stamp    = None
        self.ik_pending   = False
        self.ik_result    = None
        self.hold_rot     = None
        self.command      = None

        # Subscriber
        self.tf_buffer   = Buffer()                                     # accumulates the tf published
        self.tf_listener = TransformListener(self.tf_buffer, self)    # listen all the tfs published
        self.create_subscription(PointStamped, '/hand/target_mm', self.xyz_hand_update, 1)
        self.create_subscription(Bool, '/hand/gripper', self.grip_state_update, 1)
        self.create_subscription(Bool, '/hand/tracking', self.tracking_update, 1)
        self.create_subscription(JointState, '/joint_states', self.joint_state_update, 1)

        # Publisher
        self.pub_setpoint = self.create_publisher(Float64MultiArray, '/forward_position_controller/commands', 1)
        self.pub_tcp      = self.create_publisher(PointStamped, '/hand/tcp_mm', 1)

        # service
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        self.do_client = self.create_client(SetDo, '/estun/set_do')

        # main loop
        self.timer = self.create_timer(1.0 / self.rate, self.update)



    def update(self):
        if not self.get_tool_pos():
            self.get_logger().warn("Waiting for tool0 TF", throttle_duration_sec=1.0)
            return
        
        self.publish_tcp()   # robot dot in the target_assembler window
        if self.hold_rot is None:
            self.hold_rot = self.tcp_rot                 # freeze the startup orientation
            self.command = self.tcp_pos                  # start the setpoint where the robot is
            self.get_logger().info(f"Holding orientation from startup, start at {self.tcp_pos}")
        
        if self.joints is None or self.pub_setpoint.get_subscription_count() == 0:
            self.get_logger().warn("Waiting for joint states or forward_position_controller",
                                   throttle_duration_sec=1.0)
            return

        if self.ik_result is not None:
            q_new, setpoint = self.ik_result
            self.ik_result = None
            if self.solution_ok(q_new):
                self.publish_joint_command(q_new)
                self.command = setpoint                    # accept the Cartesian step
            else:
                self.get_logger().warn("Near a singularity or no IK solution: holding position",
                                    throttle_duration_sec=1.0)

        # hold if there is no usable hand target
        if (self.xyz_target is None or not self.tracking
                or self.get_clock().now() - self.target_stamp > Duration(seconds=self.TARGET_TIMEOUT)):
            return

        # goal = hand target in metres, kept inside the safety box
        goal = tuple(min(max(v / 1000.0, lo), hi) for v, (lo, hi) in zip(self.xyz_target, self.BOX))

        # skip tiny changes so the IK is not called for hand jitter
        dist = math.dist(goal, self.command)
        if dist < self.DEAD_BAND:
            return

        # step from the last accepted setpoint towards the goal, at most V_MAX / rate per cycle
        max_step = self.V_MAX / self.rate                  # 0.25 m/s / 100 Hz = 2.5 mm
        k = min(1.0, max_step / dist)                      # 1.0 = goal is close enough to reach now
        setpoint = tuple(c + k * (g - c) for c, g in zip(self.command, goal))

        self.request_ik(setpoint)



    def solution_ok(self, q_new):
        '''True if q_new is safe to send; never raises'''
        if q_new is None:                                        # IK failed
            return False
        if max(abs(a - b) for a, b in zip(q_new, self.joints)) > self.MAX_JOINT_STEP:
            return False                                         # flip / jump
        j5_now, j5_new = abs(self.joints[4]), abs(q_new[4])
        if j5_new < self.J5_MIN and j5_new <= j5_now:            # near wrist singularity, not moving away
            return False
        return True




    # reading the subscriptions messages
    def xyz_hand_update(self, msg):
        self.xyz_target = (msg.point.x, msg.point.y, msg.point.z)
        self.target_stamp = Time.from_msg(msg.header.stamp)

    def grip_state_update(self, msg):
        if msg.data == self.grip_state:
            return
        self.grip_state = msg.data
        if not self.do_client.service_is_ready():
            self.get_logger().info(f"Gripper {'CLOSE' if msg.data else 'OPEN'}") 
            return
        req = SetDo.Request()
        req.port = self.GRIPPER_PORT
        req.value = not msg.data
        self.do_client.call_async(req).add_done_callback(self.gripper_done)

    def tracking_update(self, msg):
        self.tracking = msg.data

    def get_tool_pos(self):
        '''update self.tcp_pos with the current tool0 position in base_link (m); return True if valid and fresh'''
        self.tcp_pos = None
        try:
            transform = self.tf_buffer.lookup_transform(self.BASE_FRAME, self.TOOL_FRAME, Time())
        except TransformException:
            return False
        stamp = Time.from_msg(transform.header.stamp)
        age = self.get_clock().now() - stamp
        if stamp.nanoseconds == 0 or age > Duration(seconds=0.25):
            return False
        t = transform.transform.translation
        pos = (t.x, t.y, t.z)
        if not all(map(math.isfinite, pos)):
            return False
        self.tcp_pos = pos
        self.tcp_rot = transform.transform.rotation      # quaternion, needed for the orientation to hold
        self.tcp_stamp = stamp
        return True

    def joint_state_update(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in self.joint_names):
            self.joints = [pos[n] for n in self.joint_names]
            self.joint_stamp = Time.from_msg(msg.header.stamp)



    # publishing messages 
    def publish_joint_command(self, q):
        '''send 6 joint positions (rad, joint_1..joint_6) to forward_position_controller'''
        msg = Float64MultiArray()
        msg.data = [float(v) for v in q]
        self.pub_setpoint.publish(msg)

    def publish_tcp(self):
        '''robot tool position for the target_assembler window, in mm'''
        msg = PointStamped()
        msg.header.stamp = self.tcp_stamp.to_msg()
        msg.header.frame_id = 'estun_world'
        msg.point.x, msg.point.y, msg.point.z = (v*1000.0 for v in self.tcp_pos)
        self.pub_tcp.publish(msg)



    # service handling
    def request_ik(self, setpoint):
        if self.ik_pending or not self.ik_client.service_is_ready():
            return
        req = GetPositionIK.Request()
        req.ik_request.group_name = 'estun_mini_manipulator'
        req.ik_request.ik_link_name = 'tool0'
        # initial guess
        req.ik_request.robot_state.joint_state.name = self.joint_names
        req.ik_request.robot_state.joint_state.position = list(self.joints)   # seed = current joints
        # target pose composition
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = setpoint
        pose.pose.orientation = self.hold_rot          # quaternion saved at startup
        req.ik_request.pose_stamped = pose
        # solver options
        req.ik_request.timeout = Duration(seconds=0.005).to_msg()
        req.ik_request.avoid_collisions = False
        # async call to the solution of the IK
        self.ik_pending = True
        self.ik_client.call_async(req).add_done_callback(
            lambda future: self.ik_done(future, setpoint))

    def ik_done(self, future, setpoint):
        self.ik_pending = False
        # try to get the result
        try:
            res = future.result()
        except Exception as e:
            self.get_logger().warn(f"IK call failed: {e}", throttle_duration_sec=1.0)
            return
        # checks if the result is valid
        if res.error_code.val != res.error_code.SUCCESS:   # SUCCESS = 1
            self.ik_result = (None, setpoint)              # "no solution" -> solution_ok() holds
            return
        # create a lookup table to write the angles in the right order
        sol = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        # checks if all the angles are present and stores the result
        if not all(n in sol for n in self.joint_names):
            self.ik_result = (None, setpoint)
            return
        self.ik_result = ([sol[n] for n in self.joint_names], setpoint)

    def gripper_done(self, future):
        try:
            res = future.result()
        except Exception as e:
            self.get_logger().warn(f"Gripper call failed: {e}")
            return
        if not res.success:
            self.get_logger().warn(f"Gripper command refused: {res.message}")





def main(args=None):
    rclpy.init(args=args)
    node = TeleopCommunication()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()