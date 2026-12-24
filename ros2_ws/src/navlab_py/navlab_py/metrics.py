"""Standard robotics trajectory evaluation metrics (ATE, RPE, drift reduction)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _to_xy(poses: Sequence[tuple[float, float, float]]) -> np.ndarray:
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("poses must be a sequence of (x, y, theta) tuples")
    return arr[:, :2]


def compute_ate(
    gt_poses: Sequence[tuple[float, float, float]],
    est_poses: Sequence[tuple[float, float, float]],
) -> dict[str, float]:
    """Compute Absolute Trajectory Error (ATE) RMSE, mean, and max in meters."""
    gt_xy = _to_xy(gt_poses)
    est_xy = _to_xy(est_poses)
    n = min(len(gt_xy), len(est_xy))
    if n == 0:
        return {"ate_rmse_m": 0.0, "ate_mean_m": 0.0, "ate_max_m": 0.0}

    errs = np.linalg.norm(est_xy[:n] - gt_xy[:n], axis=1)
    return {
        "ate_rmse_m": round(float(np.sqrt(np.mean(errs ** 2))), 4),
        "ate_mean_m": round(float(np.mean(errs)), 4),
        "ate_max_m": round(float(np.max(errs)), 4),
    }


def compute_rpe(
    gt_poses: Sequence[tuple[float, float, float]],
    est_poses: Sequence[tuple[float, float, float]],
    delta: int = 10,
) -> dict[str, float]:
    """Compute Relative Pose Error (RPE) translational RMSE over step window `delta`."""
    gt_xy = _to_xy(gt_poses)
    est_xy = _to_xy(est_poses)
    n = min(len(gt_xy), len(est_xy))
    if n <= delta:
        return {"rpe_trans_rmse_m": 0.0}

    gt_disp = gt_xy[delta:n] - gt_xy[: n - delta]
    est_disp = est_xy[delta:n] - est_xy[: n - delta]
    rel_err = np.linalg.norm(est_disp - gt_disp, axis=1)
    return {
        "rpe_trans_rmse_m": round(float(np.sqrt(np.mean(rel_err ** 2))), 4),
    }


def compute_yaw_rmse_deg(
    gt_poses: Sequence[tuple[float, float, float]],
    est_poses: Sequence[tuple[float, float, float]],
) -> float:
    n = min(len(gt_poses), len(est_poses))
    if n == 0:
        return 0.0
    diffs = []
    for i in range(n):
        d = (est_poses[i][2] - gt_poses[i][2] + math.pi) % (2.0 * math.pi) - math.pi
        diffs.append(math.degrees(d))
    arr = np.asarray(diffs, dtype=np.float64)
    return round(float(np.sqrt(np.mean(arr ** 2))), 3)


def evaluate_run(
    gt_poses: Sequence[tuple[float, float, float]],
    odom_poses: Sequence[tuple[float, float, float]],
    ekf_poses: Sequence[tuple[float, float, float]],
    *,
    min_clearance_m: float,
    waypoints_reached: int,
    total_waypoints: int,
    accepted_fixes: int,
    rejected_outliers: int,
) -> dict[str, float | int | bool]:
    odom_ate = compute_ate(gt_poses, odom_poses)
    ekf_ate = compute_ate(gt_poses, ekf_poses)
    odom_rpe = compute_rpe(gt_poses, odom_poses, delta=10)
    ekf_rpe = compute_rpe(gt_poses, ekf_poses, delta=10)

    drift_reduction_pct = (
        round((1.0 - ekf_ate["ate_rmse_m"] / odom_ate["ate_rmse_m"]) * 100.0, 2)
        if odom_ate["ate_rmse_m"] > 1e-6
        else 0.0
    )

    return {
        "samples": min(len(gt_poses), len(ekf_poses)),
        "odom_ate_rmse_m": odom_ate["ate_rmse_m"],
        "odom_ate_max_m": odom_ate["ate_max_m"],
        "ekf_ate_rmse_m": ekf_ate["ate_rmse_m"],
        "ekf_ate_max_m": ekf_ate["ate_max_m"],
        "ate_reduction_pct": drift_reduction_pct,
        "odom_rpe_rmse_m": odom_rpe["rpe_trans_rmse_m"],
        "ekf_rpe_rmse_m": ekf_rpe["rpe_trans_rmse_m"],
        "odom_yaw_rmse_deg": compute_yaw_rmse_deg(gt_poses, odom_poses),
        "ekf_yaw_rmse_deg": compute_yaw_rmse_deg(gt_poses, ekf_poses),
        "min_obstacle_clearance_m": round(float(min_clearance_m), 4),
        "collision_free": bool(min_clearance_m > 0.0),
        "waypoints_reached": int(waypoints_reached),
        "total_waypoints": int(total_waypoints),
        "mission_completed": bool(waypoints_reached >= total_waypoints),
        "accepted_pose_fixes": int(accepted_fixes),
        "rejected_outliers": int(rejected_outliers),
    }
