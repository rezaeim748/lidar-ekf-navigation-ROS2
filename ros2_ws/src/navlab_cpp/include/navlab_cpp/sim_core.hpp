#pragma once

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace navlab {

struct Pose2D {
  double x{0.0};
  double y{0.0};
  double theta{0.0};
};

struct Twist2D {
  double v{0.0};      // linear velocity [m/s]
  double omega{0.0};  // angular velocity [rad/s]
};

struct CircleObstacle {
  double x{0.0};
  double y{0.0};
  double radius{0.3};
};

struct LidarConfig {
  int num_beams{72};
  double angle_min{-3.14159265358979323846};
  double angle_max{3.14159265358979323846};
  double range_min{0.12};
  double range_max{8.0};
  double range_noise_std{0.015};
};

struct OdometryNoiseConfig {
  double linear_drift_scale{1.04};     // systematic wheel radius bias (4%)
  double angular_drift_bias{0.018};    // systematic gyro/wheel slip bias [rad/s]
  double linear_noise_std{0.015};      // per-step velocity noise [m/s]
  double angular_noise_std{0.025};     // per-step yaw-rate noise [rad/s]
};

double normalize_angle(double angle);

class World2D {
public:
  World2D(double width, double height, std::vector<CircleObstacle> obstacles);

  double width() const { return width_; }
  double height() const { return height_; }
  const std::vector<CircleObstacle>& obstacles() const { return obstacles_; }

  // Minimum signed distance from (x, y) to nearest obstacle or arena wall.
  double min_clearance(double x, double y, double robot_radius = 0.22) const;

  // Cast a single ray from (ox, oy) along world angle phi up to range_max.
  double cast_ray(double ox, double oy, double phi, double range_max) const;

private:
  double width_;
  double height_;
  std::vector<CircleObstacle> obstacles_;
};

class RobotSimulator {
public:
  RobotSimulator(
      World2D world,
      Pose2D initial_pose,
      OdometryNoiseConfig odom_noise = {},
      LidarConfig lidar_cfg = {},
      unsigned int seed = 42);

  // Advance ground-truth and noisy dead-reckoning odometry by dt seconds.
  void step(const Twist2D& cmd, double dt);

  // Simulate a 2D LiDAR scan from the current ground-truth pose.
  std::vector<double> simulate_lidar();

  // Simulate an intermittent noisy global/visual-SLAM pose fix (with optional outlier).
  Pose2D simulate_pose_fix(double pos_noise_std, double yaw_noise_std);

  const Pose2D& ground_truth() const { return gt_pose_; }
  const Pose2D& noisy_odom() const { return odom_pose_; }
  const Twist2D& last_noisy_twist() const { return last_noisy_twist_; }
  const World2D& world() const { return world_; }
  const LidarConfig& lidar_config() const { return lidar_cfg_; }

private:
  World2D world_;
  Pose2D gt_pose_;
  Pose2D odom_pose_;
  Twist2D last_noisy_twist_;
  OdometryNoiseConfig odom_noise_;
  LidarConfig lidar_cfg_;
  std::mt19937 rng_;
};

}  // namespace navlab
