#pragma once

// Optional ROS 2 integration skeleton wrapping the standalone C++17 fs_slam::EkfSlam core.
// Requires ROS 2 (Humble / Jazzy) with rclcpp, nav_msgs, sensor_msgs, geometry_msgs, and tf2_ros.
// Built separately inside a colcon workspace; not compiled by the standalone CMake benchmark target.

#ifdef FS_SLAM_BUILD_ROS2

#include "fs_slam/ekf_slam.hpp"

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <memory>

namespace fs_slam_ros2 {

class EkfSlamNode : public rclcpp::Node {
public:
    explicit EkfSlamNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    void on_wheel_odom(const nav_msgs::msg::Odometry::SharedPtr msg);
    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
    void on_timer_publish();

    fs_slam::EkfSlam slam_;
    double latest_speed_ = 0.0;
    double latest_yaw_rate_ = 0.0;
    rclcpp::Time last_predict_time_;
    bool initialized_ = false;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr map_pub_;
    rclcpp::TimerBase::SharedPtr publish_timer_;
};

}  // namespace fs_slam_ros2

#endif  // FS_SLAM_BUILD_ROS2
