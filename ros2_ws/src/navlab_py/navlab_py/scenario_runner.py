"""Deterministic closed-loop benchmark runner & SVG trajectory plotter.

Mirrors the exact kinematics, 2D LiDAR raycasting, reactive Pure-Pursuit obstacle avoidance,
and 2D EKF localization (with Mahalanobis outlier gating) used in the ROS 2 nodes so
reproducible multi-scenario benchmarks and visual plots can be generated offline or in CI.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from navlab_py.ekf import EKFConfig, PoseEKF2D, normalize_angle
from navlab_py.metrics import evaluate_run


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    width: float
    height: float
    start: tuple[float, float, float]
    obstacles: tuple[tuple[float, float, float], ...]
    waypoints: tuple[tuple[float, float], ...]
    linear_drift_scale: float = 1.05
    angular_drift_bias: float = 0.022
    pose_fix_period_steps: int = 10
    outlier_rate: float = 0.0
    max_steps: int = 900
    seed: int = 42


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        name="warehouse_corridor",
        description="Indoor corridor navigation with 4 static pillars and moderate wheel-odometry drift",
        width=10.0,
        height=10.0,
        start=(1.0, 1.0, 0.0),
        obstacles=((3.2, 3.0, 0.55), (5.5, 5.2, 0.65), (7.2, 3.3, 0.50), (4.0, 7.2, 0.55)),
        waypoints=((4.5, 2.0), (8.2, 4.8), (6.5, 8.2), (2.0, 8.0)),
        linear_drift_scale=1.05,
        angular_drift_bias=0.022,
        pose_fix_period_steps=10,
        outlier_rate=0.0,
        seed=42,
    ),
    ScenarioSpec(
        name="high_drift_loop_with_outliers",
        description="Closed inspection loop with severe wheel slip (9% scale + 0.045 rad/s bias) and 8% corrupted SLAM pose spikes",
        width=10.0,
        height=10.0,
        start=(1.5, 1.5, 0.0),
        obstacles=((5.0, 5.0, 0.85), (3.0, 6.8, 0.45), (7.3, 3.2, 0.45)),
        waypoints=((8.2, 1.8), (8.2, 8.2), (1.8, 8.2), (1.8, 2.2)),
        linear_drift_scale=1.09,
        angular_drift_bias=0.045,
        pose_fix_period_steps=8,
        outlier_rate=0.08,
        max_steps=1100,
        seed=101,
    ),
    ScenarioSpec(
        name="dense_obstacles",
        description="Cluttered indoor lab with 6 obstacles requiring reactive LiDAR avoidance",
        width=10.0,
        height=10.0,
        start=(1.0, 1.2, 0.2),
        obstacles=(
            (2.8, 2.5, 0.48),
            (4.6, 3.8, 0.52),
            (6.4, 2.6, 0.45),
            (6.6, 5.8, 0.55),
            (3.6, 6.4, 0.50),
            (5.2, 7.8, 0.45),
        ),
        waypoints=((5.0, 1.6), (8.4, 4.2), (7.6, 8.4), (2.0, 8.4)),
        linear_drift_scale=1.06,
        angular_drift_bias=0.028,
        pose_fix_period_steps=10,
        outlier_rate=0.04,
        max_steps=1000,
        seed=202,
    ),
)


def _cast_ray(
    ox: float,
    oy: float,
    phi: float,
    width: float,
    height: float,
    obstacles: tuple[tuple[float, float, float], ...],
    range_max: float = 8.0,
) -> float:
    dx = math.cos(phi)
    dy = math.sin(phi)
    best = range_max
    if abs(dx) > 1e-9:
        for wx in (0.0, width):
            t = (wx - ox) / dx
            if 0.0 < t < best:
                best = t
    if abs(dy) > 1e-9:
        for wy in (0.0, height):
            t = (wy - oy) / dy
            if 0.0 < t < best:
                best = t
    for cx, cy, r in obstacles:
        fx = ox - cx
        fy = oy - cy
        b = 2.0 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - r * r
        disc = b * b - 4.0 * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            t1 = 0.5 * (-b - sq)
            t2 = 0.5 * (-b + sq)
            if 0.0 < t1 < best:
                best = t1
            elif 0.0 < t2 < best:
                best = t2
    return best


def _min_clearance(
    x: float,
    y: float,
    width: float,
    height: float,
    obstacles: tuple[tuple[float, float, float], ...],
    robot_radius: float = 0.22,
) -> float:
    best = min(x, width - x, y, height - y) - robot_radius
    for cx, cy, r in obstacles:
        d = math.hypot(x - cx, y - cy) - r - robot_radius
        if d < best:
            best = d
    return best


def _compute_control(
    est_pose: tuple[float, float, float],
    target: tuple[float, float],
    ranges: np.ndarray,
    angles: np.ndarray,
) -> tuple[float, float]:
    ex, ey, eth = est_pose
    dx = target[0] - ex
    dy = target[1] - ey
    dist = math.hypot(dx, dy)
    heading_err = normalize_angle(math.atan2(dy, dx) - eth)

    safety_dist = 0.85
    emergency_dist = 0.36
    rep_x = 0.0
    rep_y = 0.0
    min_front = 8.0

    for rel_a, r in zip(angles, ranges):
        if abs(rel_a) < 1.1 and r < min_front:
            min_front = float(r)
        if r < safety_dist and abs(rel_a) < 1.75:
            w = (safety_dist - float(r)) / max(float(r) ** 2, 0.04)
            rep_x -= w * math.cos(float(rel_a))
            rep_y -= w * math.sin(float(rel_a))

    comb_x = math.cos(heading_err) + 1.35 * rep_x
    comb_y = math.sin(heading_err) + 1.35 * rep_y
    steer_err = math.atan2(comb_y, comb_x)
    omega = max(-1.4, min(1.4, 1.8 * steer_err))

    v = 0.65 * max(0.18, math.cos(min(abs(steer_err), 1.45)))
    if min_front < safety_dist:
        v *= max(0.0, min(1.0, (min_front - emergency_dist) / (safety_dist - emergency_dist)))
    if dist < 0.7:
        v = min(v, max(0.18, dist * 0.8))
    if min_front <= emergency_dist:
        v = 0.0
        omega = 1.4 if rep_y >= 0.0 else -1.4
    return v, omega


def run_scenario(spec: ScenarioSpec) -> dict[str, Any]:
    rng = np.random.default_rng(spec.seed)
    dt = 0.05
    num_beams = 72
    angles = np.linspace(-math.pi, math.pi, num_beams, endpoint=False)

    gx, gy, gth = spec.start
    ox, oy, oth = spec.start
    ekf = PoseEKF2D(initial_pose=spec.start, config=EKFConfig())

    gt_hist: list[tuple[float, float, float]] = [(gx, gy, gth)]
    odom_hist: list[tuple[float, float, float]] = [(ox, oy, oth)]
    ekf_hist: list[tuple[float, float, float]] = [(float(ekf.state[0]), float(ekf.state[1]), float(ekf.state[2]))]
    scan_hist: list[list[float]] = []
    fix_events: list[dict[str, Any]] = []
    wp_hist: list[int] = [0]

    wp_idx = 0
    min_clr = 1e9

    for step in range(1, spec.max_steps + 1):
        # Advance waypoint index using EKF estimate
        while wp_idx < len(spec.waypoints):
            wx, wy = spec.waypoints[wp_idx]
            if math.hypot(wx - float(ekf.state[0]), wy - float(ekf.state[1])) <= 0.28:
                wp_idx += 1
            else:
                break
        if wp_idx >= len(spec.waypoints):
            break

        # 2D LiDAR scan from ground truth
        ranges = np.empty(num_beams, dtype=np.float64)
        for i, rel_a in enumerate(angles):
            r_true = _cast_ray(gx, gy, gth + float(rel_a), spec.width, spec.height, spec.obstacles)
            ranges[i] = max(0.12, min(8.0, r_true + float(rng.normal(0.0, 0.015))))

        # Store downsampled 36-beam scan for crisp lightweight visual replay
        scan_hist.append([round(float(r), 2) for r in ranges[::2]])

        est_pose = (float(ekf.state[0]), float(ekf.state[1]), float(ekf.state[2]))
        v_cmd, w_cmd = _compute_control(est_pose, spec.waypoints[wp_idx], ranges, angles)

        # Ground-truth midpoint integration
        mid_th = gth + 0.5 * w_cmd * dt
        gx = max(0.05, min(spec.width - 0.05, gx + v_cmd * math.cos(mid_th) * dt))
        gy = max(0.05, min(spec.height - 0.05, gy + v_cmd * math.sin(mid_th) * dt))
        gth = normalize_angle(gth + w_cmd * dt)

        clr = _min_clearance(gx, gy, spec.width, spec.height, spec.obstacles)
        if clr < min_clr:
            min_clr = clr

        # Corrupted dead-reckoning odometry
        v_noisy = v_cmd * spec.linear_drift_scale + float(rng.normal(0.0, 0.015))
        w_noisy = w_cmd + spec.angular_drift_bias + float(rng.normal(0.0, 0.025))
        omid = oth + 0.5 * w_noisy * dt
        ox += v_noisy * math.cos(omid) * dt
        oy += v_noisy * math.sin(omid) * dt
        oth = normalize_angle(oth + w_noisy * dt)

        # EKF prediction
        ekf.predict(v_noisy, w_noisy, dt)

        # Intermittent visual-SLAM / landmark pose fix (with optional gross outliers)
        if step % spec.pose_fix_period_steps == 0:
            if spec.outlier_rate > 0.0 and float(rng.random()) < spec.outlier_rate:
                # Gross relocalization jump (> 1.8m error) to test Mahalanobis gating
                fx = gx + float(rng.choice([-2.2, 2.2]))
                fy = gy + float(rng.choice([-1.9, 1.9]))
                fth = normalize_angle(gth + 1.2)
            else:
                fx = gx + float(rng.normal(0.0, 0.06))
                fy = gy + float(rng.normal(0.0, 0.06))
                fth = normalize_angle(gth + float(rng.normal(0.0, 0.03)))
            accepted = ekf.update_pose_fix(fx, fy, fth)
            fix_events.append(
                {
                    "step": len(gt_hist),
                    "x": round(fx, 3),
                    "y": round(fy, 3),
                    "accepted": bool(accepted),
                }
            )

        gt_hist.append((gx, gy, gth))
        odom_hist.append((ox, oy, oth))
        ekf_hist.append((float(ekf.state[0]), float(ekf.state[1]), float(ekf.state[2])))
        wp_hist.append(wp_idx)

    metrics = evaluate_run(
        gt_hist,
        odom_hist,
        ekf_hist,
        min_clearance_m=min_clr,
        waypoints_reached=wp_idx,
        total_waypoints=len(spec.waypoints),
        accepted_fixes=ekf.accepted_updates,
        rejected_outliers=ekf.rejected_outliers,
    )
    return {
        "scenario": spec.name,
        "description": spec.description,
        "metrics": metrics,
        "trajectories": {
            "gt": gt_hist,
            "odom": odom_hist,
            "ekf": ekf_hist,
        },
        "scans": scan_hist,
        "fix_events": fix_events,
        "wp_hist": wp_hist,
        "spec": spec,
    }


def render_svg_report(results: list[dict[str, Any]], out_path: Path) -> None:
    """Render a crisp 3-panel SVG comparing Ground Truth, Drifting Odometry, and EKF Estimate."""
    panel_w = 340
    panel_h = 370
    pad = 24
    total_w = len(results) * panel_w + (len(results) + 1) * pad
    total_h = panel_h + 90

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" viewBox="0 0 {total_w} {total_h}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="24" y="32" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">NavLab-ROS2 — Closed-Loop Navigation &amp; 2D EKF Drift Evaluation</text>',
        '<g font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#334155">',
        '<line x1="24" y1="54" x2="48" y2="54" stroke="#0f172a" stroke-width="2.5"/><text x="54" y="58">Ground Truth</text>',
        '<line x1="150" y1="54" x2="174" y2="54" stroke="#ef4444" stroke-width="2" stroke-dasharray="5,4"/><text x="180" y="58">Noisy Wheel Odometry</text>',
        '<line x1="330" y1="54" x2="354" y2="54" stroke="#2563eb" stroke-width="2.5"/><text x="360" y="58">EKF Estimate (Mahalanobis-Gated)</text>',
        '<circle cx="575" cy="54" r="6" fill="#94a3b8" stroke="#475569"/><text x="587" y="58">Obstacle</text>',
        '</g>',
    ]

    for idx, res in enumerate(results):
        spec: ScenarioSpec = res["spec"]
        m = res["metrics"]
        ox0 = pad + idx * (panel_w + pad)
        oy0 = 76
        plot_size = 290
        px0 = ox0 + 25
        py0 = oy0 + 30

        def tx(x: float) -> float:
            return px0 + (x / spec.width) * plot_size

        def ty(y: float) -> float:
            return py0 + plot_size - (y / spec.height) * plot_size

        parts.append(
            f'<rect x="{ox0}" y="{oy0}" width="{panel_w}" height="{panel_h}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>'
        )
        parts.append(
            f'<text x="{ox0 + 14}" y="{oy0 + 20}" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700" fill="#0f172a">{spec.name}</text>'
        )
        parts.append(
            f'<rect x="{px0}" y="{py0}" width="{plot_size}" height="{plot_size}" fill="#f8fafc" stroke="#cbd5e1"/>'
        )

        # Obstacles
        for cx, cy, r in spec.obstacles:
            pr = (r / spec.width) * plot_size
            parts.append(
                f'<circle cx="{tx(cx):.1f}" cy="{ty(cy):.1f}" r="{pr:.1f}" fill="#cbd5e1" stroke="#64748b" stroke-width="1.2"/>'
            )

        # Waypoints
        for wi, (wx, wy) in enumerate(spec.waypoints, start=1):
            parts.append(
                f'<circle cx="{tx(wx):.1f}" cy="{ty(wy):.1f}" r="4.5" fill="#16a34a" stroke="#ffffff" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{tx(wx) + 6:.1f}" y="{ty(wy) - 4:.1f}" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#15803d">W{wi}</text>'
            )

        # Polylines (subsample every 3rd point for compact SVG)
        def poly(pts: list[tuple[float, float, float]]) -> str:
            sub = pts[::3] + [pts[-1]]
            return " ".join(f"{tx(p[0]):.1f},{ty(p[1]):.1f}" for p in sub)

        parts.append(
            f'<polyline fill="none" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="5,4" points="{poly(res["trajectories"]["odom"])}"/>'
        )
        parts.append(
            f'<polyline fill="none" stroke="#0f172a" stroke-width="2.2" points="{poly(res["trajectories"]["gt"])}"/>'
        )
        parts.append(
            f'<polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{poly(res["trajectories"]["ekf"])}"/>'
        )

        # Footer metrics
        parts.append(
            f'<text x="{ox0 + 14}" y="{oy0 + panel_h - 26}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#334155">'
            f'Odom ATE: {m["odom_ate_rmse_m"]:.3f}m → EKF ATE: {m["ekf_ate_rmse_m"]:.3f}m (-{m["ate_reduction_pct"]:.1f}%)</text>'
        )
        parts.append(
            f'<text x="{ox0 + 14}" y="{oy0 + panel_h - 10}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#475569">'
            f'Clearance: {m["min_obstacle_clearance_m"]:.2f}m | Waypoints: {m["waypoints_reached"]}/{m["total_waypoints"]} | Outliers rej: {m["rejected_outliers"]}</text>'
        )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def export_replay_js(results: list[dict[str, Any]], out_path: Path) -> None:
    """Export compact replay data for docs/viewer.html (works over file:// or http://)."""
    payload = []
    for r in results:
        spec: ScenarioSpec = r["spec"]
        stride = 2  # ~10 Hz visual replay (compact & smooth)
        gt = [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in r["trajectories"]["gt"][::stride]]
        odom = [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in r["trajectories"]["odom"][::stride]]
        ekf = [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in r["trajectories"]["ekf"][::stride]]
        scans = r["scans"][::stride]
        wps = r["wp_hist"][::stride]
        events = [
            {
                "frame": ev["step"] // stride,
                "x": ev["x"],
                "y": ev["y"],
                "accepted": ev["accepted"],
            }
            for ev in r["fix_events"]
        ]
        payload.append(
            {
                "scenario": spec.name,
                "description": spec.description,
                "width": spec.width,
                "height": spec.height,
                "obstacles": [list(o) for o in spec.obstacles],
                "waypoints": [list(w) for w in spec.waypoints],
                "metrics": r["metrics"],
                "gt": gt,
                "odom": odom,
                "ekf": ekf,
                "scans": scans,
                "wp_idx": wps,
                "fix_events": events,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "window.NAVLAB_REPLAY = " + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )


def run_all_benchmarks(docs_dir: Path | None = None) -> list[dict[str, Any]]:
    results = [run_scenario(s) for s in SCENARIOS]
    if docs_dir is not None:
        docs_dir.mkdir(parents=True, exist_ok=True)
        summary = [
            {
                "scenario": r["scenario"],
                "description": r["description"],
                "metrics": r["metrics"],
            }
            for r in results
        ]
        (docs_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        render_svg_report(results, docs_dir / "trajectories.svg")
        export_replay_js(results, docs_dir / "replay_data.js")
    return results


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[4]
    out = run_all_benchmarks(repo_root / "docs")
    for r in out:
        m = r["metrics"]
        print(
            f"{r['scenario']:30s} | Odom ATE={m['odom_ate_rmse_m']:.3f}m -> "
            f"EKF ATE={m['ekf_ate_rmse_m']:.3f}m (-{m['ate_reduction_pct']:5.1f}%) | "
            f"Clearance={m['min_obstacle_clearance_m']:.2f}m | "
            f"WP={m['waypoints_reached']}/{m['total_waypoints']} | OutliersRej={m['rejected_outliers']}"
        )
