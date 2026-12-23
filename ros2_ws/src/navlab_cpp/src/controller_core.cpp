#include "navlab_cpp/controller_core.hpp"

#include <algorithm>
#include <cmath>

namespace navlab {

WaypointObstacleController::WaypointObstacleController(
    std::vector<Waypoint> waypoints,
    ControllerConfig cfg)
    : waypoints_(std::move(waypoints)), cfg_(cfg) {}

Twist2D WaypointObstacleController::compute_command(
    const Pose2D& est_pose,
    const std::vector<double>& lidar_ranges,
    const LidarConfig& lidar_cfg) {
  while (current_idx_ < waypoints_.size()) {
    const auto& wp = waypoints_[current_idx_];
    const double dist = std::hypot(wp.x - est_pose.x, wp.y - est_pose.y);
    if (dist <= cfg_.goal_tolerance) {
      ++current_idx_;
    } else {
      break;
    }
  }

  if (is_finished()) {
    return Twist2D{0.0, 0.0};
  }

  const auto& target = waypoints_[current_idx_];
  const double dx = target.x - est_pose.x;
  const double dy = target.y - est_pose.y;
  const double dist_to_goal = std::hypot(dx, dy);
  const double desired_heading = std::atan2(dy, dx);
  const double heading_error = normalize_angle(desired_heading - est_pose.theta);

  // Compute reactive repulsive vector in robot body frame from forward LiDAR beams
  double rep_x = 0.0;
  double rep_y = 0.0;
  double min_front_range = lidar_cfg.range_max;

  if (!lidar_ranges.empty()) {
    const double angle_step =
        (lidar_cfg.angle_max - lidar_cfg.angle_min) / static_cast<double>(lidar_ranges.size());
    for (std::size_t i = 0; i < lidar_ranges.size(); ++i) {
      const double rel_angle = lidar_cfg.angle_min + static_cast<double>(i) * angle_step;
      const double r = lidar_ranges[i];
      if (std::abs(rel_angle) < 1.1 && r < min_front_range) {
        min_front_range = r;
      }
      if (r < cfg_.safety_distance && std::abs(rel_angle) < 1.75) {
        const double weight = (cfg_.safety_distance - r) / std::max(r * r, 0.04);
        rep_x -= weight * std::cos(rel_angle);
        rep_y -= weight * std::sin(rel_angle);
      }
    }
  }

  // Blend attractive goal direction (in body frame) with repulsive obstacle vector
  const double att_x = std::cos(heading_error);
  const double att_y = std::sin(heading_error);
  const double comb_x = att_x + cfg_.repulsive_gain * rep_x;
  const double comb_y = att_y + cfg_.repulsive_gain * rep_y;
  const double steer_error = std::atan2(comb_y, comb_x);

  double omega = std::clamp(cfg_.heading_gain * steer_error, -cfg_.max_angular_vel, cfg_.max_angular_vel);

  // Slow down smoothly for sharp turns, close obstacles, or final goal approach
  double v = cfg_.max_linear_vel;
  v *= std::max(0.18, std::cos(std::min(std::abs(steer_error), 1.45)));
  if (min_front_range < cfg_.safety_distance) {
    const double scale =
        std::clamp((min_front_range - cfg_.emergency_distance) /
                       std::max(cfg_.safety_distance - cfg_.emergency_distance, 0.05),
                   0.0,
                   1.0);
    v *= scale;
  }
  if (dist_to_goal < 0.7) {
    v = std::min(v, std::max(0.18, dist_to_goal * 0.8));
  }

  // Emergency turn-in-place if obstacle is dangerously close straight ahead
  if (min_front_range <= cfg_.emergency_distance) {
    v = 0.0;
    omega = (rep_y >= 0.0) ? cfg_.max_angular_vel : -cfg_.max_angular_vel;
  }

  return Twist2D{v, omega};
}

}  // namespace navlab
