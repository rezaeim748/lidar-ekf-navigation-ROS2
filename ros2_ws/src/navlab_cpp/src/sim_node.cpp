#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

#include "navlab_cpp/sim_core.hpp"

namespace {

geometry_msgs::msg::PoseStamped to_pose_stamped(
    const navlab::Pose2D& p,
    const rclcpp::Time& stamp,
    const std::string& frame_id) {
  geometry_msgs::msg::PoseStamped msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = frame_id;
  msg.pose.position.x = p.x;
  msg.pose.position.y = p.y;
  msg.pose.position.z = 0.0;
  msg.pose.orientation.z = std::sin(0.5 * p.theta);
  msg.pose.orientation.w = std::cos(0.5 * p.theta);
  return msg;
}

}  // namespace

class NavLabSimNode : public rclcpp::Node {
public:
  NavLabSimNode() : Node("navlab_sim_node") {
    this->declare_parameter<double>("dt", 0.05);
    this->declare_parameter<double>("linear_drift_scale", 1.05);
    this->declare_parameter<double>("angular_drift_bias", 0.02);
    this->declare_parameter<int>("pose_fix_period_steps", 10);

    dt_ = this->get_parameter("dt").as_double();
    pose_fix_period_ = this->get_parameter("pose_fix_period_steps").as_int();

    navlab::World2D world(
        10.0,
        10.0,
        {
            {3.2, 3.0, 0.55},
            {5.5, 5.2, 0.65},
            {7.2, 3.3, 0.50},
            {4.0, 7.2, 0.55},
        });

    navlab::OdometryNoiseConfig noise;
    noise.linear_drift_scale = this->get_parameter("linear_drift_scale").as_double();
    noise.angular_drift_bias = this->get_parameter("angular_drift_bias").as_double();

    sim_ = std::make_unique<navlab::RobotSimulator>(world, navlab::Pose2D{1.0, 1.0, 0.0}, noise);

    cmd_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
        "/cmd_vel", 10, [this](const geometry_msgs::msg::Twist::SharedPtr msg) {
          latest_cmd_.v = msg->linear.x;
          latest_cmd_.omega = msg->angular.z;
        });

    gt_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/ground_truth/pose", 10);
    odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/odom_noisy", 10);
    fix_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/pose_fix", 10);
    scan_pub_ = this->create_publisher<sensor_msgs::msg::LaserScan>("/scan", 10);

    auto period = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(dt_));
    timer_ = this->create_wall_timer(period, std::bind(&NavLabSimNode::on_timer, this));
    RCLCPP_INFO(this->get_logger(), "NavLabSimNode started (dt=%.3fs)", dt_);
  }

private:
  void on_timer() {
    sim_->step(latest_cmd_, dt_);
    const auto now = this->get_clock()->now();
    ++step_count_;

    // 1. Ground truth pose
    gt_pub_->publish(to_pose_stamped(sim_->ground_truth(), now, "map"));

    // 2. Noisy wheel odometry
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = now;
    odom.header.frame_id = "odom";
    odom.child_frame_id = "base_link";
    const auto& op = sim_->noisy_odom();
    odom.pose.pose.position.x = op.x;
    odom.pose.pose.position.y = op.y;
    odom.pose.pose.orientation.z = std::sin(0.5 * op.theta);
    odom.pose.pose.orientation.w = std::cos(0.5 * op.theta);
    odom.twist.twist.linear.x = sim_->last_noisy_twist().v;
    odom.twist.twist.angular.z = sim_->last_noisy_twist().omega;
    odom_pub_->publish(odom);

    // 3. 2D LiDAR scan
    const auto ranges = sim_->simulate_lidar();
    const auto& lcfg = sim_->lidar_config();
    sensor_msgs::msg::LaserScan scan;
    scan.header.stamp = now;
    scan.header.frame_id = "base_link";
    scan.angle_min = static_cast<float>(lcfg.angle_min);
    scan.angle_max = static_cast<float>(lcfg.angle_max);
    scan.angle_increment = static_cast<float>((lcfg.angle_max - lcfg.angle_min) / lcfg.num_beams);
    scan.range_min = static_cast<float>(lcfg.range_min);
    scan.range_max = static_cast<float>(lcfg.range_max);
    scan.ranges.assign(ranges.begin(), ranges.end());
    scan_pub_->publish(scan);

    // 4. Intermittent noisy visual-SLAM / landmark pose fix
    if (pose_fix_period_ > 0 && (step_count_ % pose_fix_period_ == 0)) {
      const auto fix = sim_->simulate_pose_fix(0.06, 0.03);
      fix_pub_->publish(to_pose_stamped(fix, now, "map"));
    }
  }

  double dt_{0.05};
  int pose_fix_period_{10};
  int step_count_{0};
  navlab::Twist2D latest_cmd_{};
  std::unique_ptr<navlab::RobotSimulator> sim_;

  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr gt_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr fix_pub_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<NavLabSimNode>());
  rclcpp::shutdown();
  return 0;
}
