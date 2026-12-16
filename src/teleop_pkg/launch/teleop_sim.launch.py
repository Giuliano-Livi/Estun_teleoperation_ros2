"""Hand teleoperation of the ER4-550-MI, in simulation or on the real robot.

Starts the estun_mini bringup with forward_position_controller active, then the two teleop nodes:
    target_assembler      camera + MediaPipe -> /hand/target_mm, /hand/gripper, /hand/tracking
    teleop_communication  hand target -> box clamp, step limit, IK -> /forward_position_controller/commands

    ros2 launch teleop_pkg teleop_sim.launch.py                       # simulation (fake hardware)
    ros2 launch teleop_pkg teleop_sim.launch.py use_camera:=false     # no camera, publish targets by hand
    ros2 launch teleop_pkg teleop_sim.launch.py use_fake_hardware:=false robot_ip:=192.168.6.63   # real robot
    ros2 launch teleop_pkg teleop_sim.launch.py speed_plot:=true      # + live joint speed plot (debug)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_camera = LaunchConfiguration("use_camera")

    # enable_servo:=true activates forward_position_controller
    # (servo_node is started too but stays idle until start_servo is called).
    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("estun_mini_bringup"), "launch", "bringup.launch.py"]
            )
        ),
        launch_arguments={
            "use_fake_hardware": LaunchConfiguration("use_fake_hardware"),
            "robot_ip": LaunchConfiguration("robot_ip"),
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

    # MediaPipe needs numpy 2, so the camera node runs in its own virtualenv (/opt/handvenv).
    # It still finds rclpy and teleop_pkg through PYTHONPATH (set by sourcing the workspace).
    target_assembler = ExecuteProcess(
        cmd=["/opt/handvenv/bin/python", "-m", "teleop_pkg.target_assembler"],
        output="screen",
        emulate_tty=True,
        condition=IfCondition(use_camera),
    )

    # debug only: live plot of measured / commanded joint speeds (listens, publishes nothing)
    speed_plot = ExecuteProcess(
        cmd=["python3", PathJoinSubstitution(
            [FindPackageShare("teleop_pkg"), "tools", "joint_speed_plot.py"])],
        output="screen",
        condition=IfCondition(LaunchConfiguration("speed_plot")),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "use_camera",
                default_value="true",
                description="Start target_assembler (webcam hand tracking).",
            ),
            DeclareLaunchArgument(
                "use_fake_hardware",
                default_value="true",
                description="true = simulation (mock hardware), false = real ER4 over ERI.",
            ),
            DeclareLaunchArgument(
                "robot_ip",
                default_value="192.168.6.63",
                description="IP of the ESTUN controller (real robot only).",
            ),
            DeclareLaunchArgument(
                "speed_plot",
                default_value="false",
                description="Open the live joint speed plot (tools/joint_speed_plot.py), for debugging.",
            ),
            bringup,
            teleop_communication,
            target_assembler,
            speed_plot,
        ]
    )
