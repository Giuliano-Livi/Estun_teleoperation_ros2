from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument("camera_index", default_value="0"),
        DeclareLaunchArgument("video_file", default_value="none", description="video file instead of the webcam, 'none' = webcam"),
        DeclareLaunchArgument("show_window", default_value="true"),
        DeclareLaunchArgument("speed_mps", default_value="0.03"),
        DeclareLaunchArgument("use_region", default_value="true",
                              description="enforce the Estun safety region (false for simulation)"),
    ]
    # MediaPipe needs numpy 2, so the vision node runs in its own virtualenv (/opt/handvenv).
    # It still finds rclpy and the package through PYTHONPATH (set by sourcing the workspace).
    vision = ExecuteProcess(
        cmd=[
            "/opt/handvenv/bin/python", "-m", "estun_hand_teleop.gesture_vision_node",
            "--ros-args",
            "-p", ["camera_index:=", LaunchConfiguration("camera_index")],
            "-p", ["video_file:=", LaunchConfiguration("video_file")],
            "-p", ["show_window:=", LaunchConfiguration("show_window")],
        ],
        output="screen",
    )
    twist = Node(
        package="estun_hand_teleop",
        executable="gesture_twist_node",
        parameters=[{
            "speed_mps": ParameterValue(LaunchConfiguration("speed_mps"), value_type=float),
            "use_region": ParameterValue(LaunchConfiguration("use_region"), value_type=bool),
        }],
        output="screen",
    )
    return LaunchDescription(args + [twist, vision])
