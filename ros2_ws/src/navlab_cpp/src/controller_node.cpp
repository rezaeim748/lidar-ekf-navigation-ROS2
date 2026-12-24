#include <chrono>
#include <cmath>
#include <memory>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

#include "navlab_cpp/controller_core.hpp"

class NavLabControllerNode : public rclcpp::Node {
public:
  NavLabControllerNode() : Node("navlab_controller_node") {
    std::vector<navlab::Waypoint> waypoints{
        {4.5, 2.0},
        {8.2, 4.8},
        {6.5, 8.2},
        {2.0, 8.0},
    };
    controller_ = std::make_unique<navlab::WaypointObstacleController>(waypoints);

    pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/ekf/pose", 10, [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
          latest_pose_.x = msg->pose.position.x;
          latest_pose_.y = msg->pose.position.y;
          latest_pose_.theta = 2.0 * std::atan2(msg->pose.orientation.z, msg->pose.orientation.w);
          has_pose_ = true;
        });

    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
        "/scan", 10, [this](const sensor_msgs::msg::LaserScan::SharedPtr msg) {
          latest_ranges_.assign(msg->ranges.begin(), msg->ranges.end());
          lidar_cfg_.num_beams = static_cast<int>(msg->ranges.size());
          lidar_cfg_.angle_min = msg->angle_min;
          lidar_cfg_.angle_max = msg->angle_max;
          lidar_cfg_.range_min = msg->range_min;
          lidar_cfg_.range_max = msg->range_max;
        });

    cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    timer_ = this->create_wall_timer(
        std::chrono::milliseconds(50),
        std::bind(&NavLabControllerNode::on_timer, this));
    RCLCPP_INFO(this->get_logger(), "NavLabControllerNode started (%zu waypoints)",
                controller_->total_waypoints());
  }

private:
  void on_timer() {
    if (!has_pose_) {
      return;
    }
    const auto cmd = controller_->compute_command(latest_pose_, latest_ranges_, lidar_cfg_);
    geometry_msgs::msg::Twist msg;
    msg.linear.x = cmd.v;
    msg.angular.z = cmd.omega;
    cmd_pub_->publish(msg);
  }

  bool has_pose_{false};
  navlab::Pose2D latest_pose_{};
  std::vector<double> latest_ranges_;
  navlab::LidarConfig lidar_cfg_{};
  std::unique_ptr<navlab::WaypointObstacleController> controller_;

  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<NavLabControllerNode>());
  rclcpp::shutdown();
  return 0;
}
