#pragma once

#include <cstddef>
#include <vector>

#include "navlab_cpp/sim_core.hpp"

namespace navlab {

struct Waypoint {
  double x{0.0};
  double y{0.0};
};

struct ControllerConfig {
  double max_linear_vel{0.65};
  double max_angular_vel{1.4};
  double goal_tolerance{0.25};
  double safety_distance{0.85};
  double emergency_distance{0.36};
  double heading_gain{1.8};
  double repulsive_gain{1.35};
};

class WaypointObstacleController {
public:
  explicit WaypointObstacleController(
      std::vector<Waypoint> waypoints,
      ControllerConfig cfg = {});

  // Compute collision-avoiding velocity command given estimated pose and LiDAR scan.
  Twist2D compute_command(
      const Pose2D& est_pose,
      const std::vector<double>& lidar_ranges,
      const LidarConfig& lidar_cfg);

  bool is_finished() const { return current_idx_ >= waypoints_.size(); }
  std::size_t current_waypoint_index() const { return current_idx_; }
  std::size_t total_waypoints() const { return waypoints_.size(); }

private:
  std::vector<Waypoint> waypoints_;
  ControllerConfig cfg_;
  std::size_t current_idx_{0};
};

}  // namespace navlab
