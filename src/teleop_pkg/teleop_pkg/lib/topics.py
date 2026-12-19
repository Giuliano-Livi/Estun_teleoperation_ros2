"""Topic, service and frame names shared by target_assembler and teleop_communication.

One place for every name: a typo in only one node would silently break the link between them.
"""

# --- target_assembler -> teleop_communication ---------------------------------------------------

HAND_TARGET = '/hand/target_mm'          # PointStamped, mm, robot base frame
HAND_TRACKING = '/hand/tracking'         # Bool, right hand seen
HAND_GRIPPER = '/hand/gripper'           # Bool, True = closed
J4_JOG = '/hand/j4_jog'                  # Float64, -1 / 0 / +1, every frame
J5_JOG = '/hand/j5_jog'
J6_JOG = '/hand/j6_jog'
WRIST_HOME = '/hand/wrist_home'          # Empty, key T

# --- teleop_communication -> target_assembler ---------------------------------------------------

ROBOT_TCP = '/hand/tcp_mm'               # PointStamped, mm, robot tool position (blue dot)

# --- Robot ----------------------------------------------------------------------------------------

JOINT_STATES = '/joint_states'
JOINT_COMMANDS = '/forward_position_controller/commands'
COMPUTE_IK = '/compute_ik'               # MoveIt
SET_DO = '/estun/set_do'                 # ESTUN digital output (gripper), real robot only

MAP_FRAME_ID = 'estun_world'             # frame_id of the mm points exchanged by the two nodes
