from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def sim_or_real(sim_value, real_value):
    """sim_value if sim:=true, else real_value (hard caps: not overridable from the command line)."""
    return PythonExpression([
        "'", LaunchConfiguration("sim"), "'.lower() == 'true' and ", f"'{sim_value}'", " or ", f"'{real_value}'"])


def pick(name, sim_value, real_value):
    """Value of launch argument `name`; 'auto' -> the sim / real default."""
    return PythonExpression([
        "'", LaunchConfiguration(name), "' if '", LaunchConfiguration(name), "' != 'auto' else (",
        "'", LaunchConfiguration("sim"), "'.lower() == 'true' and ", f"'{sim_value}'",
        " or ", f"'{real_value}')"])


def generate_launch_description():
    args = [
        DeclareLaunchArgument("sim", default_value="false",
                              description="true = SIMULATION speed limits (1.0 m/s, 3 rad/s). "
                                          "Never on the real robot"),
        DeclareLaunchArgument("camera_index", default_value="0"),
        DeclareLaunchArgument("video_file", default_value="none",
                              description="video file instead of the webcam, 'none' = webcam"),
        DeclareLaunchArgument("show_window", default_value="true"),
        DeclareLaunchArgument("fullscreen", default_value="true",
                              description="video window full screen (key M toggles)"),
        DeclareLaunchArgument("max_speed_mps", default_value="auto",
                              description="follow speed limit; auto = 0.1 (real) / 0.8 (sim)"),
        DeclareLaunchArgument("use_region", default_value="true",
                              description="enforce the Estun safety region (false for simulation)"),
        DeclareLaunchArgument("wrist_control", default_value="true",
                              description="palm tilt sets the tool pitch (false = orientation held)"),
        DeclareLaunchArgument("pitch_facing_deg", default_value="90.0",
                              description="tool pitch with the palm facing the camera (0 = down, 90 = horizontal)"),
        DeclareLaunchArgument("max_wrist_speed_rps", default_value="auto",
                              description="wrist speed limit; auto = 0.5 (real) / 2.5 (sim)"),
        DeclareLaunchArgument("gain_per_s", default_value="6.0", description="position loop gain (1/s)"),
        DeclareLaunchArgument("feedforward", default_value="1.0",
                              description="share of the hand speed sent directly (0 = pure P loop)"),
        DeclareLaunchArgument("wrist_gain_per_s", default_value="3.0", description="pitch loop gain (1/s)"),
        DeclareLaunchArgument("max_accel_mps2", default_value="auto",
                              description="auto = 1.0 (real) / 5.0 (sim)"),
        DeclareLaunchArgument("max_ang_accel_rps2", default_value="auto",
                              description="wrist angular acceleration; auto = 2.0 (real) / 8.0 (sim)"),
        DeclareLaunchArgument("j4_control", default_value="true",
                              description="right hand turned about the forearm sets J4 (false = J4 not driven)"),
        DeclareLaunchArgument("j4_max_deg", default_value="90.0",
                              description="J4 with the palm (+) or the back of the hand (-) facing the camera"),
        DeclareLaunchArgument("j4_invert", default_value="false", description="flip the J4 direction"),
        DeclareLaunchArgument("roll_dead_deg", default_value="25.0",
                              description="hand roll around edge-on that still gives J4 = 0"),
        DeclareLaunchArgument("j5_min_deg", default_value="20.0",
                              description="|J5| kept above this: wrist singularity (tool in line with the forearm)"),
    ]
    # MediaPipe needs numpy 2, so the vision node runs in its own virtualenv (/opt/handvenv).
    vision = ExecuteProcess(
        cmd=[
            "/opt/handvenv/bin/python", "-m", "estun_hand_teleop.position_vision_node",
            "--ros-args",
            "-p", ["camera_index:=", LaunchConfiguration("camera_index")],
            "-p", ["video_file:=", LaunchConfiguration("video_file")],
            "-p", ["show_window:=", LaunchConfiguration("show_window")],
            "-p", ["fullscreen:=", LaunchConfiguration("fullscreen")],
            "-p", ["wrist_control:=", LaunchConfiguration("wrist_control")],
            "-p", ["pitch_facing_deg:=", LaunchConfiguration("pitch_facing_deg")],
            "-p", ["j4_control:=", LaunchConfiguration("j4_control")],
            "-p", ["j4_max_deg:=", LaunchConfiguration("j4_max_deg")],
            "-p", ["j4_invert:=", LaunchConfiguration("j4_invert")],
            "-p", ["roll_dead_deg:=", LaunchConfiguration("roll_dead_deg")],
        ],
        output="screen",
    )
    twist = Node(
        package="estun_hand_teleop",
        executable="position_twist_node",
        parameters=[{
            "max_speed_mps": ParameterValue(pick("max_speed_mps", 0.8, 0.1), value_type=float),
            "speed_cap_mps": ParameterValue(sim_or_real(1.0, 0.1), value_type=float),
            "angular_cap_rps": ParameterValue(sim_or_real(3.0, 1.0), value_type=float),
            "use_region": ParameterValue(LaunchConfiguration("use_region"), value_type=bool),
            "max_wrist_speed_rps": ParameterValue(pick("max_wrist_speed_rps", 2.5, 0.5), value_type=float),
            "j5_min_deg": ParameterValue(LaunchConfiguration("j5_min_deg"), value_type=float),
            "gain_per_s": ParameterValue(LaunchConfiguration("gain_per_s"), value_type=float),
            "feedforward": ParameterValue(LaunchConfiguration("feedforward"), value_type=float),
            "wrist_gain_per_s": ParameterValue(LaunchConfiguration("wrist_gain_per_s"), value_type=float),
            "max_accel_mps2": ParameterValue(pick("max_accel_mps2", 5.0, 1.0), value_type=float),
            "max_ang_accel_rps2": ParameterValue(pick("max_ang_accel_rps2", 8.0, 2.0), value_type=float),
        }],
        output="screen",
    )
    return LaunchDescription(args + [twist, vision])
