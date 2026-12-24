"""ROS 2 rclpy node computing live ATE/RPE trajectory metrics and writing JSON reports."""

from __future__ import annotations

import json
import math
from pathlib import Path

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node

from navlab_py.metrics import compute_ate, compute_rpe, compute_yaw_rmse_deg


def _yaw(z: float, w: float) -> float:
    return 2.0 * math.atan2(z, w)


class NavLabEvaluatorNode(Node):
    def __init__(self) -> None:
        super().__init__("navlab_evaluator_node")
        self.declare_parameter("report_path", "/tmp/navlab_ros2_report.json")
        self.report_path = Path(str(self.get_parameter("report_path").value))

        self.latest_gt: tuple[float, float, float] | None = None
        self.latest_odom: tuple[float, float, float] | None = None
        self.latest_ekf: tuple[float, float, float] | None = None

        self.gt_hist: list[tuple[float, float, float]] = []
        self.odom_hist: list[tuple[float, float, float]] = []
        self.ekf_hist: list[tuple[float, float, float]] = []

        self.create_subscription(PoseStamped, "/ground_truth/pose", self._on_gt, 10)
        self.create_subscription(Odometry, "/odom_noisy", self._on_odom, 10)
        self.create_subscription(PoseStamped, "/ekf/pose", self._on_ekf, 10)
        self.create_timer(1.0, self._on_report_timer)
        self.get_logger().info(f"NavLabEvaluatorNode started (report -> {self.report_path})")

    def _on_gt(self, msg: PoseStamped) -> None:
        self.latest_gt = (
            msg.pose.position.x,
            msg.pose.position.y,
            _yaw(msg.pose.orientation.z, msg.pose.orientation.w),
        )
        if self.latest_odom is not None and self.latest_ekf is not None:
            self.gt_hist.append(self.latest_gt)
            self.odom_hist.append(self.latest_odom)
            self.ekf_hist.append(self.latest_ekf)

    def _on_odom(self, msg: Odometry) -> None:
        self.latest_odom = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            _yaw(msg.pose.pose.orientation.z, msg.pose.pose.orientation.w),
        )

    def _on_ekf(self, msg: PoseStamped) -> None:
        self.latest_ekf = (
            msg.pose.position.x,
            msg.pose.position.y,
            _yaw(msg.pose.orientation.z, msg.pose.orientation.w),
        )

    def _on_report_timer(self) -> None:
        if len(self.gt_hist) < 5:
            return
        odom_ate = compute_ate(self.gt_hist, self.odom_hist)
        ekf_ate = compute_ate(self.gt_hist, self.ekf_hist)
        odom_rpe = compute_rpe(self.gt_hist, self.odom_hist)
        ekf_rpe = compute_rpe(self.gt_hist, self.ekf_hist)
        reduction = (
            round((1.0 - ekf_ate["ate_rmse_m"] / odom_ate["ate_rmse_m"]) * 100.0, 2)
            if odom_ate["ate_rmse_m"] > 1e-6
            else 0.0
        )
        report = {
            "samples": len(self.gt_hist),
            "odom_ate_rmse_m": odom_ate["ate_rmse_m"],
            "ekf_ate_rmse_m": ekf_ate["ate_rmse_m"],
            "ate_reduction_pct": reduction,
            "odom_rpe_rmse_m": odom_rpe["rpe_trans_rmse_m"],
            "ekf_rpe_rmse_m": ekf_rpe["rpe_trans_rmse_m"],
            "odom_yaw_rmse_deg": compute_yaw_rmse_deg(self.gt_hist, self.odom_hist),
            "ekf_yaw_rmse_deg": compute_yaw_rmse_deg(self.gt_hist, self.ekf_hist),
        }
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        self.get_logger().info(
            f"n={report['samples']} | Odom ATE={report['odom_ate_rmse_m']:.3f}m -> "
            f"EKF ATE={report['ekf_ate_rmse_m']:.3f}m ({report['ate_reduction_pct']:.1f}% reduction)"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NavLabEvaluatorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
