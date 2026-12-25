"""ROS 2 launch file starting the complete NavLab closed-loop simulation stack."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    dt_arg = DeclareLaunchArgument("dt", default_value="0.05")
    drift_scale_arg = DeclareLaunchArgument("linear_drift_scale", default_value="1.05")
    drift_bias_arg = DeclareLaunchArgument("angular_drift_bias", default_value="0.022")
    report_path_arg = DeclareLaunchArgument("report_path", default_value="/tmp/navlab_ros2_report.json")

    sim_node = Node(
        package="navlab_cpp",
        executable="sim_node",
        name="navlab_sim_node",
        output="screen",
        parameters=[
            {
                "dt": LaunchConfiguration("dt"),
                "linear_drift_scale": LaunchConfiguration("linear_drift_scale"),
                "angular_drift_bias": LaunchConfiguration("angular_drift_bias"),
                "pose_fix_period_steps": 10,
            }
        ],
    )

    ekf_node = Node(
        package="navlab_py",
        executable="ekf_node",
        name="navlab_ekf_node",
        output="screen",
        parameters=[
            {
                "initial_x": 1.0,
                "initial_y": 1.0,
                "initial_theta": 0.0,
                "mahalanobis_gate_sq": 16.27,
            }
        ],
    )

    controller_node = Node(
        package="navlab_cpp",
        executable="controller_node",
        name="navlab_controller_node",
        output="screen",
    )

    evaluator_node = Node(
        package="navlab_py",
        executable="evaluator_node",
        name="navlab_evaluator_node",
        output="screen",
        parameters=[{"report_path": LaunchConfiguration("report_path")}],
    )

    return LaunchDescription(
        [
            dt_arg,
            drift_scale_arg,
            drift_bias_arg,
            report_path_arg,
            sim_node,
            ekf_node,
            controller_node,
            evaluator_node,
        ]
    )
