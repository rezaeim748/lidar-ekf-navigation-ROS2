"""2D Extended Kalman Filter (EKF) for mobile robot localization.

State vector: x = [px, py, theta]^T
- Predict step: differential-drive motion model driven by noisy wheel odometry twist (v, omega)
- Update step:  intermittent global / visual-SLAM pose fixes [px, py, theta]^T
                with chi-square Mahalanobis distance gating to reject outlier fixes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class EKFConfig:
    process_noise_pos: float = 0.03
    process_noise_yaw: float = 0.04
    meas_noise_pos: float = 0.06
    meas_noise_yaw: float = 0.03
    # Chi-square 3-DOF gate (~99.9% = 16.27): rejects gross visual-SLAM relocalization spikes
    mahalanobis_gate_sq: float = 16.27


class PoseEKF2D:
    """2D SE(2) Extended Kalman Filter with Mahalanobis outlier gating."""

    def __init__(
        self,
        initial_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        config: EKFConfig | None = None,
    ) -> None:
        self.cfg = config or EKFConfig()
        self.state = np.array(
            [float(initial_pose[0]), float(initial_pose[1]), normalize_angle(float(initial_pose[2]))],
            dtype=np.float64,
        )
        self.cov = np.diag([0.05, 0.05, 0.02]).astype(np.float64)
        self.accepted_updates = 0
        self.rejected_outliers = 0

    def predict(self, v: float, omega: float, dt: float) -> np.ndarray:
        if dt <= 0.0:
            return self.state.copy()

        theta = float(self.state[2])
        mid_theta = theta + 0.5 * omega * dt
        cos_m = math.cos(mid_theta)
        sin_m = math.sin(mid_theta)

        # Nonlinear state propagation
        self.state[0] += v * cos_m * dt
        self.state[1] += v * sin_m * dt
        self.state[2] = normalize_angle(theta + omega * dt)

        # Motion Jacobian F = d(f)/d(x)
        F = np.array(
            [
                [1.0, 0.0, -v * sin_m * dt],
                [0.0, 1.0, v * cos_m * dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Motion-scaled process noise covariance Q
        motion_scale = max(0.2, abs(v) * dt + 0.3 * abs(omega) * dt)
        q_pos = (self.cfg.process_noise_pos * motion_scale) ** 2 + 1e-5
        q_yaw = (self.cfg.process_noise_yaw * motion_scale) ** 2 + 1e-5
        Q = np.diag([q_pos, q_pos, q_yaw])

        self.cov = F @ self.cov @ F.T + Q
        return self.state.copy()

    def update_pose_fix(self, meas_x: float, meas_y: float, meas_theta: float) -> bool:
        """Fuse a 2D pose fix; returns True if accepted, False if rejected as an outlier."""
        z = np.array([float(meas_x), float(meas_y), normalize_angle(float(meas_theta))], dtype=np.float64)
        innovation = z - self.state
        innovation[2] = normalize_angle(float(innovation[2]))

        R = np.diag(
            [
                self.cfg.meas_noise_pos ** 2,
                self.cfg.meas_noise_pos ** 2,
                self.cfg.meas_noise_yaw ** 2,
            ]
        )
        # H = I_3 for direct pose observation
        S = self.cov + R
        S_inv = np.linalg.inv(S)

        # Mahalanobis squared distance d^2 = y^T S^-1 y
        d_sq = float(innovation.T @ S_inv @ innovation)
        if d_sq > self.cfg.mahalanobis_gate_sq:
            self.rejected_outliers += 1
            return False

        K = self.cov @ S_inv
        self.state = self.state + K @ innovation
        self.state[2] = normalize_angle(float(self.state[2]))

        # Joseph-form covariance update for numerical symmetry & stability
        I_K = np.eye(3) - K
        self.cov = I_K @ self.cov @ I_K.T + K @ R @ K.T
        self.accepted_updates += 1
        return True
