import math
import rclpy
# message types
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Bool, Float64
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
    W_MAX          = 5                      # rad/s, max speed of J4 and of the pitch
    J4_LIMIT       = math.radians(170.0)      # |J4| limit (joint limit 190 deg)
    J5_LIMIT       = math.radians(115.0)      # |J5| limit (URDF 120 deg)
    PITCH_SIGN     = 1.0                      # flip to -1.0 if the tool tilts the wrong way in RViz
    # command interpolation: each new goal is reached in small steps over the time until the next one
    JOINT_V_MAX    = (0.42, 0.35, 0.45, 0.57, 0.61, 0.71)   # rad/s per joint (driver limits, joint_limits.yaml)
    PERIOD_SMOOTH  = 0.2                      # smoothing of the measured interval between goals (1 = none)
    PERIOD_LIMITS  = (0.01, 0.1)              # s, the measured interval is kept inside this range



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
        self.j4_target    = None
        self.j4_time      = None
        self.pitch_target = None
        self.pitch_time   = None
        self.orient_trac  = False
        self.j4_cmd       = None          # J4 actually commanded (rate limited), rad
        self.pitch_cmd    = 0.0           # pitch actually commanded (rate limited), rad
        self.q_base       = None          # last accepted IK solution with the tool pointing down
        self.q_goal       = None          # last accepted joints (IK + wrist), where the ramp is heading
        self.q_sent       = None          # joints sent last cycle (the ramp)
        self.steps_left   = 0             # cycles left to reach q_goal
        self.goal_period  = 1.0 / 30.0    # measured interval between position goals, s
        self.last_goal_t  = None          # time of the last accepted position goal


        # Subscriber
        self.tf_buffer   = Buffer()                                     # accumulates the tf published
        self.tf_listener = TransformListener(self.tf_buffer, self)    # listen all the tfs published
        self.create_subscription(PointStamped, '/hand/target_mm',       self.xyz_hand_update,        1)
        self.create_subscription(Bool,         '/hand/gripper',         self.grip_state_update,      1)
        self.create_subscription(Bool,         '/hand/tracking',        self.tracking_update,        1)
        self.create_subscription(JointState,   '/joint_states',         self.joint_state_update,     1)
        self.create_subscription(Float64,      '/hand/j4_deg',          self.j4_update,              1)
        self.create_subscription(Float64,      '/hand/tool_pitch_deg',  self.j5_update,              1)
        self.create_subscription(Bool,         '/hand/orient_tracking', self.orient_tracking_update, 1)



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

        # first cycle with joints: the startup joints (tool pointing down) are the first base solution
        if self.q_base is None:
            self.q_base = list(self.joints)

        # 1. new IK answer = candidate tool-down solution for the next position set point
        base, command, new_base = self.q_base, self.command, False
        if self.ik_result is not None:
            q_ik, setpoint = self.ik_result
            self.ik_result = None
            if q_ik is not None:
                base, command, new_base = q_ik, setpoint, True
            else:
                self.get_logger().warn("No IK solution: holding position", throttle_duration_sec=1.0)

        # 2. wrist: move J4 / pitch towards the hand targets (remember the old values to undo)
        old_wrist = (self.j4_cmd, self.pitch_cmd)
        wrist_changed = self.update_wrist()

        # 3. final joints = base solution with the wrist override; send only if safe
        if new_base or wrist_changed:
            q = self.wrist_override(base)
            if self.solution_ok(q):
                self.set_goal(q, new_base)                       # the ramp heads to it (no jump)
                self.q_base, self.command = base, command        # accept the step
            else:
                self.j4_cmd, self.pitch_cmd = old_wrist          # undo the wrist step too
                self.get_logger().warn("Near a singularity or joint jump: holding position",
                                       throttle_duration_sec=1.0)

        # 4. every cycle: one small step of the ramp towards q_goal, published to the controller
        self.stream_command()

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

    # wrist (J4 from the right hand, tool pitch from the left hand)
    def step_towards(self, current, target, max_step):
        '''current moved towards target by at most max_step'''
        return current + max(-max_step, min(max_step, target - current))

    def update_wrist(self):
        '''move j4_cmd / pitch_cmd towards the hand targets (rate limited); True if anything changed'''
        now, step, changed = self.get_clock().now(), self.W_MAX / self.rate, False

        def fresh(t):
            return t is not None and now - t <= Duration(seconds=self.TARGET_TIMEOUT)

        if self.j4_cmd is None:
            self.j4_cmd = self.q_base[3]                         # start from the current J4
        # J4: only while the right hand is tracked and its J4 is fresh, else hold
        if self.tracking and self.j4_target is not None and fresh(self.j4_time):
            target = max(-self.J4_LIMIT, min(self.J4_LIMIT, self.j4_target))
            new = self.step_towards(self.j4_cmd, target, step)
            changed |= new != self.j4_cmd
            self.j4_cmd = new
        # pitch: only while the left hand drives the wrist and its pitch is fresh, else hold
        if self.orient_trac and self.pitch_target is not None and fresh(self.pitch_time):
            new = self.step_towards(self.pitch_cmd, self.pitch_target, step)
            changed |= new != self.pitch_cmd
            self.pitch_cmd = new
        return changed

    def wrist_override(self, q_base):
        '''tool-down IK solution -> joints sent: J4 = commanded J4, J5 = IK J5 + pitch.
        J1-J3 (wrist position) and J6 are kept, so the tool turns about the wrist.'''
        q = list(q_base)
        q[3] = self.j4_cmd
        q[4] = max(-self.J5_LIMIT, min(self.J5_LIMIT, q_base[4] + self.PITCH_SIGN * self.pitch_cmd))
        return q

    # command interpolation (30 Hz hand -> 100 Hz commands -> 250 Hz controller)
    def set_goal(self, q, new_position):
        '''new accepted joints: the ramp heads there, spread over the time until the next goal'''
        self.q_goal = list(q)
        if new_position:
            now = self.get_clock().now()
            if self.last_goal_t is not None:
                dt = (now - self.last_goal_t).nanoseconds * 1e-9
                dt = min(max(dt, self.PERIOD_LIMITS[0]), self.PERIOD_LIMITS[1])
                self.goal_period = self.PERIOD_SMOOTH * dt + (1.0 - self.PERIOD_SMOOTH) * self.goal_period
            self.last_goal_t = now
            self.steps_left = max(1, round(self.goal_period * self.rate))
        else:
            self.steps_left = max(self.steps_left, 1)            # wrist only: keep the current ramp

    def stream_command(self):
        '''one ramp step towards q_goal (same fraction for all joints, capped by JOINT_V_MAX); publish'''
        if self.q_sent is None:
            self.q_sent = list(self.joints)                      # start where the robot is
        if self.q_goal is None:
            return                                               # nothing accepted yet: send nothing
        if self.steps_left > 0:
            step = [(g - s) / self.steps_left for g, s in zip(self.q_goal, self.q_sent)]
            # one common factor keeps the joints in sync; < 1 if a joint would exceed its speed
            k = min([1.0] + [vmax / self.rate / abs(d)
                             for d, vmax in zip(step, self.JOINT_V_MAX) if abs(d) > 1e-12])
            self.q_sent = [s + k * d for s, d in zip(self.q_sent, step)]
            self.steps_left -= 1
            if self.steps_left == 0 and k < 1.0:
                self.steps_left = 1                              # capped: keep going next cycle
        self.publish_joint_command(self.q_sent)                  # every cycle, also when holding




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

    def j4_update(self, msg):
        self.j4_target = math.radians(msg.data)          # wanted J4, rad
        self.j4_time = self.get_clock().now()

    def j5_update(self, msg):
        self.pitch_target = math.radians(msg.data)       # wanted tool pitch, rad (0 = down)
        self.pitch_time = self.get_clock().now()

    def orient_tracking_update(self, msg):
        self.orient_trac = msg.data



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
        # seed = last tool-down solution: the measured J4 / J5 include the wrist override
        seed = self.q_base if self.q_base is not None else self.joints
        req.ik_request.robot_state.joint_state.position = list(seed)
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