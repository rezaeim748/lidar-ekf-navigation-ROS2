"""ROS 2 rclpy node wrapping PoseEKF2D for real-time 2D localization."""

from __future__ import annotations

import math

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node

from navlab_py.ekf import EKFConfig, PoseEKF2D


def _quat_to_yaw(z: float, w: float) -> float:
    return 2.0 * math.atan2(z, w)


class NavLabEKFNode(Node):
    def __init__(self) -> None:
        super().__init__("navlab_ekf_node")
        self.declare_parameter("initial_x", 1.0)
        self.declare_parameter("initial_y", 1.0)
        self.declare_parameter("initial_theta", 0.0)
        self.declare_parameter("mahalanobis_gate_sq", 16.27)

        init_pose = (
            float(self.get_parameter("initial_x").value),
            float(self.get_parameter("initial_y").value),
            float(self.get_parameter("initial_theta").value),
        )
        cfg = EKFConfig(
            mahalanobis_gate_sq=float(self.get_parameter("mahalanobis_gate_sq").value),
        )
        self.ekf = PoseEKF2D(initial_pose=init_pose, config=cfg)
        self._last_odom_time_ns: int | None = None

        self.odom_sub = self.create_subscription(Odometry, "/odom_noisy", self._on_odom, 10)
        self.fix_sub = self.create_subscription(PoseStamped, "/pose_fix", self._on_pose_fix, 10)
        self.pose_pub = self.create_publisher(PoseStamped, "/ekf/pose", 10)
        self.get_logger().info("NavLabEKFNode started (fusing /odom_noisy + /pose_fix -> /ekf/pose)")

    def _publish_state(self, stamp) -> None:
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.pose.position.x = float(self.ekf.state[0])
        msg.pose.position.y = float(self.ekf.state[1])
        theta = float(self.ekf.state[2])
        msg.pose.orientation.z = math.sin(0.5 * theta)
        msg.pose.orientation.w = math.cos(0.5 * theta)
        self.pose_pub.publish(msg)

    def _on_odom(self, msg: Odometry) -> None:
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if self._last_odom_time_ns is None:
            self._last_odom_time_ns = stamp_ns
            self._publish_state(msg.header.stamp)
            return

        dt = max(0.0, min((stamp_ns - self._last_odom_time_ns) * 1e-9, 0.5))
        self._last_odom_time_ns = stamp_ns
        v = float(msg.twist.twist.linear.x)
        omega = float(msg.twist.twist.angular.z)
        self.ekf.predict(v=v, omega=omega, dt=dt)
        self._publish_state(msg.header.stamp)

    def _on_pose_fix(self, msg: PoseStamped) -> None:
        yaw = _quat_to_yaw(msg.pose.orientation.z, msg.pose.orientation.w)
        accepted = self.ekf.update_pose_fix(msg.pose.position.x, msg.pose.position.y, yaw)
        if not accepted:
            self.get_logger().warn(
                f"Rejected outlier pose fix (total rejected={self.ekf.rejected_outliers})"
            )
        self._publish_state(msg.header.stamp)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NavLabEKFNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
