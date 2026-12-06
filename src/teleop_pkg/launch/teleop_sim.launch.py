"""Hand teleoperation of the ER4-550-MI in simulation.

Starts the estun_mini bringup with fake hardware and forward_position_controller active,
then the two teleop nodes:
    target_assembler      camera + MediaPipe -> /hand/target_mm, /hand/gripper, /hand/tracking
    teleop_communication  hand target -> box clamp, step limit, IK -> /forward_position_controller/commands

    ros2 launch teleop_pkg teleop_sim.launch.py
    ros2 launch teleop_pkg teleop_sim.launch.py use_camera:=false   # no camera, publish targets by hand
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_camera = LaunchConfiguration("use_camera")

    # Fake hardware; enable_servo:=true activates forward_position_controller
    # (servo_node is started too but stays idle until start_servo is called).
    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("estun_mini_bringup"), "launch", "bringup.launch.py"]
            )
        ),
        launch_arguments={
            "use_fake_hardware": "true",
            "enable_servo": "true",
        }.items(),
    )

    # Waits by itself for TF, joint states, the controller and /compute_ik before moving.
    teleop_communication = Node(
        package="teleop_pkg",
        executable="teleop_communication",
        output="screen",
        emulate_tty=True,
    )

    target_assembler = Node(
        package="teleop_pkg",
        executable="target_assembler",
        output="screen",
        emulate_tty=True,
        condition=IfCondition(use_camera),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_camera",
                default_value="true",
                description="Start target_assembler (webcam hand tracking).",
            ),
            bringup,
            teleop_communication,
            target_assembler,
        ]
    )
