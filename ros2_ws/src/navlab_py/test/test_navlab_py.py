"""Automated unit and closed-loop regression tests for NavLab-ROS2 Python stack."""

from __future__ import annotations

import math

import pytest

from navlab_py.ekf import EKFConfig, PoseEKF2D
from navlab_py.metrics import compute_ate, compute_rpe
from navlab_py.scenario_runner import SCENARIOS, run_scenario


def test_ekf_predict_and_update_reduces_error() -> None:
    ekf = PoseEKF2D(initial_pose=(0.0, 0.0, 0.0), config=EKFConfig())
    # Drive forward with slightly biased odometry (v=1.1 instead of 1.0)
    for _ in range(20):
        ekf.predict(v=1.1, omega=0.0, dt=0.05)

    err_before = abs(float(ekf.state[0]) - 1.0)
    assert err_before > 0.08

    accepted = ekf.update_pose_fix(1.0, 0.0, 0.0)
    assert accepted is True
    err_after = abs(float(ekf.state[0]) - 1.0)
    assert err_after < err_before


def test_ekf_mahalanobis_gate_rejects_gross_outlier() -> None:
    ekf = PoseEKF2D(initial_pose=(2.0, 2.0, 0.0), config=EKFConfig(mahalanobis_gate_sq=16.27))
    ekf.predict(v=0.5, omega=0.0, dt=0.05)

    # Inject a corrupted visual-SLAM relocalization spike 3 meters away
    accepted = ekf.update_pose_fix(5.2, 4.9, 1.5)
    assert accepted is False
    assert ekf.rejected_outliers == 1
    assert math.hypot(float(ekf.state[0]) - 2.025, float(ekf.state[1]) - 2.0) < 0.1


def test_ate_and_rpe_metrics() -> None:
    gt = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    est = [(0.0, 0.1, 0.0), (1.0, 0.1, 0.0), (2.0, 0.1, 0.0)]
    ate = compute_ate(gt, est)
    assert abs(ate["ate_rmse_m"] - 0.1) < 1e-6
    rpe = compute_rpe(gt, est, delta=1)
    assert abs(rpe["rpe_trans_rmse_m"] - 0.0) < 1e-6


@pytest.mark.parametrize("spec", SCENARIOS, ids=[s.name for s in SCENARIOS])
def test_closed_loop_navigation_regression(spec) -> None:
    res = run_scenario(spec)
    m = res["metrics"]
    assert m["mission_completed"] is True, f"Failed to reach all waypoints in {spec.name}"
    assert m["collision_free"] is True, f"Collision detected in {spec.name}: {m['min_obstacle_clearance_m']}m"
    assert m["ekf_ate_rmse_m"] < m["odom_ate_rmse_m"], "EKF did not reduce ATE drift"
    assert m["ate_reduction_pct"] >= 65.0, f"Expected >=65% ATE reduction, got {m['ate_reduction_pct']}%"
    if spec.outlier_rate > 0.0:
        assert m["rejected_outliers"] >= 1, "Mahalanobis gate should reject injected pose spikes"
