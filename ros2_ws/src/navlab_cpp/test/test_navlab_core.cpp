#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "navlab_cpp/controller_core.hpp"
#include "navlab_cpp/sim_core.hpp"

namespace {

void test_raycaster_hits_circle_and_walls() {
  navlab::World2D world(10.0, 10.0, {{5.0, 2.0, 0.5}});
  // Ray along +x from (2.0, 2.0) should hit circle at x = 4.5 -> distance 2.5
  const double d_obs = world.cast_ray(2.0, 2.0, 0.0, 8.0);
  assert(std::abs(d_obs - 2.5) < 1e-6);

  // Ray along +y from (2.0, 2.0) should hit top wall at y = 10.0 -> clamped to range_max 8.0
  const double d_wall = world.cast_ray(2.0, 2.0, 1.57079632679, 8.0);
  assert(std::abs(d_wall - 8.0) < 1e-4);
  std::cout << "[PASS] test_raycaster_hits_circle_and_walls\n";
}

void test_odometry_drift_diverges_from_ground_truth() {
  navlab::World2D world(10.0, 10.0, {});
  navlab::OdometryNoiseConfig noise;
  noise.linear_drift_scale = 1.08;
  noise.angular_drift_bias = 0.05;
  navlab::RobotSimulator sim(world, {1.0, 5.0, 0.0}, noise, {}, 123);

  for (int i = 0; i < 120; ++i) {
    sim.step({0.5, 0.0}, 0.05);
  }
  const double err = std::hypot(
      sim.ground_truth().x - sim.noisy_odom().x,
      sim.ground_truth().y - sim.noisy_odom().y);
  assert(err > 0.35);
  std::cout << "[PASS] test_odometry_drift_diverges_from_ground_truth (drift=" << err << " m)\n";
}

void test_closed_loop_waypoint_navigation_avoids_obstacles() {
  navlab::World2D world(10.0, 10.0, {{4.0, 4.0, 0.6}, {6.5, 5.5, 0.55}});
  navlab::RobotSimulator sim(world, {1.5, 1.5, 0.0}, {}, {}, 42);
  navlab::WaypointObstacleController ctrl({{5.0, 5.0}, {8.5, 8.0}});

  double min_clearance = 1e9;
  for (int step = 0; step < 600 && !ctrl.is_finished(); ++step) {
    const auto scan = sim.simulate_lidar();
    const auto cmd = ctrl.compute_command(sim.ground_truth(), scan, sim.lidar_config());
    sim.step(cmd, 0.05);
    const double clr = world.min_clearance(sim.ground_truth().x, sim.ground_truth().y);
    if (clr < min_clearance) {
      min_clearance = clr;
    }
  }

  assert(ctrl.is_finished());
  assert(min_clearance > 0.0);
  std::cout << "[PASS] test_closed_loop_waypoint_navigation_avoids_obstacles (min_clearance="
            << min_clearance << " m)\n";
}

}  // namespace

int main() {
  test_raycaster_hits_circle_and_walls();
  test_odometry_drift_diverges_from_ground_truth();
  test_closed_loop_waypoint_navigation_avoids_obstacles();
  std::cout << "All C++17 navlab_core tests passed!\n";
  return 0;
}
