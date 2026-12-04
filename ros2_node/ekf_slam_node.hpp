#pragma once

// Optional ROS 2 integration skeleton wrapping the standalone C++17 fs_slam::EkfSlam (4 + 2N)
// and Hybrid JCBB data association core.
// Requires ROS 2 (Humble / Jazzy) with rclcpp, nav_msgs, sensor_msgs, geometry_msgs, visualization_msgs.
// Built separately inside a colcon workspace; not compiled by the standalone CMake benchmark target.

#ifdef FS_SLAM_BUILD_ROS2

#include "fs_slam/ekf_slam.hpp"

#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <vector>

namespace fs_slam_ros2 {

class EkfSlamNode : public rclcpp::Node {
public:
    explicit EkfSlamNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

    // Invoke from perception cone callback with camera-frame polar detections (r_c, b_c, color).
    void on_cone_observations(const std::vector<fs_slam::ConeObservation>& observations);

private:
    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg);
    void on_gps(const sensor_msgs::msg::NavSatFix::SharedPtr msg);
    void publish_odometry();
    void publish_cone_markers();

    fs_slam::EkfSlam slam_;
    rclcpp::Time last_imu_time_;
    bool imu_initialized_ = false;

    std::size_t required_gps_samples_ = 10;
    bool gps_origin_ready_ = false;
    std::vector<double> gps_lat_buf_;
    std::vector<double> gps_lon_buf_;

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gps_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr map_pub_;
};

}  // namespace fs_slam_ros2

#endif  // FS_SLAM_BUILD_ROS2
