#include "navlab_cpp/sim_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace navlab {

namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

double normalize_angle(double angle) {
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}

World2D::World2D(double width, double height, std::vector<CircleObstacle> obstacles)
    : width_(width), height_(height), obstacles_(std::move(obstacles)) {}

double World2D::min_clearance(double x, double y, double robot_radius) const {
  double d_wall = std::min({x, width_ - x, y, height_ - y}) - robot_radius;
  double best = d_wall;
  for (const auto& obs : obstacles_) {
    const double dx = x - obs.x;
    const double dy = y - obs.y;
    const double d = std::hypot(dx, dy) - obs.radius - robot_radius;
    if (d < best) {
      best = d;
    }
  }
  return best;
}

double World2D::cast_ray(double ox, double oy, double phi, double range_max) const {
  const double dx = std::cos(phi);
  const double dy = std::sin(phi);
  double best = range_max;

  // Arena walls: x = 0, x = width_, y = 0, y = height_
  if (std::abs(dx) > 1e-9) {
    const double t_left = (0.0 - ox) / dx;
    const double t_right = (width_ - ox) / dx;
    if (t_left > 0.0 && t_left < best) best = t_left;
    if (t_right > 0.0 && t_right < best) best = t_right;
  }
  if (std::abs(dy) > 1e-9) {
    const double t_bottom = (0.0 - oy) / dy;
    const double t_top = (height_ - oy) / dy;
    if (t_bottom > 0.0 && t_bottom < best) best = t_bottom;
    if (t_top > 0.0 && t_top < best) best = t_top;
  }

  // Exact ray-circle intersections: ||(o + t d) - c||^2 = r^2
  for (const auto& obs : obstacles_) {
    const double fx = ox - obs.x;
    const double fy = oy - obs.y;
    const double b = 2.0 * (fx * dx + fy * dy);
    const double c = fx * fx + fy * fy - obs.radius * obs.radius;
    const double disc = b * b - 4.0 * c;
    if (disc >= 0.0) {
      const double sqrt_disc = std::sqrt(disc);
      const double t1 = 0.5 * (-b - sqrt_disc);
      const double t2 = 0.5 * (-b + sqrt_disc);
      if (t1 > 0.0 && t1 < best) {
        best = t1;
      } else if (t2 > 0.0 && t2 < best) {
        best = t2;
      }
    }
  }

  return best;
}

RobotSimulator::RobotSimulator(
    World2D world,
    Pose2D initial_pose,
    OdometryNoiseConfig odom_noise,
    LidarConfig lidar_cfg,
    unsigned int seed)
    : world_(std::move(world)),
      gt_pose_(initial_pose),
      odom_pose_(initial_pose),
      odom_noise_(odom_noise),
      lidar_cfg_(lidar_cfg),
      rng_(seed) {}

void RobotSimulator::step(const Twist2D& cmd, double dt) {
  if (dt <= 0.0) {
    return;
  }

  const double v = std::clamp(cmd.v, -1.0, 1.0);
  const double omega = std::clamp(cmd.omega, -2.5, 2.5);

  // Midpoint integration for ground-truth differential-drive kinematics
  const double mid_theta = gt_pose_.theta + 0.5 * omega * dt;
  const double next_x = std::clamp(gt_pose_.x + v * std::cos(mid_theta) * dt, 0.05, world_.width() - 0.05);
  const double next_y = std::clamp(gt_pose_.y + v * std::sin(mid_theta) * dt, 0.05, world_.height() - 0.05);
  gt_pose_.x = next_x;
  gt_pose_.y = next_y;
  gt_pose_.theta = normalize_angle(gt_pose_.theta + omega * dt);

  // Corrupted dead-reckoning odometry (scale bias + angular drift + Gaussian noise)
  std::normal_distribution<double> lin_dist(0.0, odom_noise_.linear_noise_std);
  std::normal_distribution<double> ang_dist(0.0, odom_noise_.angular_noise_std);
  const double v_noisy = v * odom_noise_.linear_drift_scale + lin_dist(rng_);
  const double omega_noisy = omega + odom_noise_.angular_drift_bias + ang_dist(rng_);
  last_noisy_twist_ = Twist2D{v_noisy, omega_noisy};

  const double odom_mid_theta = odom_pose_.theta + 0.5 * omega_noisy * dt;
  odom_pose_.x += v_noisy * std::cos(odom_mid_theta) * dt;
  odom_pose_.y += v_noisy * std::sin(odom_mid_theta) * dt;
  odom_pose_.theta = normalize_angle(odom_pose_.theta + omega_noisy * dt);
}

std::vector<double> RobotSimulator::simulate_lidar() {
  std::vector<double> ranges(static_cast<std::size_t>(lidar_cfg_.num_beams), lidar_cfg_.range_max);
  std::normal_distribution<double> range_noise(0.0, lidar_cfg_.range_noise_std);

  const double angle_step =
      (lidar_cfg_.angle_max - lidar_cfg_.angle_min) / static_cast<double>(lidar_cfg_.num_beams);
  for (int i = 0; i < lidar_cfg_.num_beams; ++i) {
    const double rel_angle = lidar_cfg_.angle_min + i * angle_step;
    const double world_angle = gt_pose_.theta + rel_angle;
    const double true_r = world_.cast_ray(gt_pose_.x, gt_pose_.y, world_angle, lidar_cfg_.range_max);
    const double noisy_r = std::clamp(true_r + range_noise(rng_), lidar_cfg_.range_min, lidar_cfg_.range_max);
    ranges[static_cast<std::size_t>(i)] = noisy_r;
  }
  return ranges;
}

Pose2D RobotSimulator::simulate_pose_fix(double pos_noise_std, double yaw_noise_std) {
  std::normal_distribution<double> pos_dist(0.0, pos_noise_std);
  std::normal_distribution<double> yaw_dist(0.0, yaw_noise_std);
  return Pose2D{
      gt_pose_.x + pos_dist(rng_),
      gt_pose_.y + pos_dist(rng_),
      normalize_angle(gt_pose_.theta + yaw_dist(rng_)),
  };
}

}  // namespace navlab
