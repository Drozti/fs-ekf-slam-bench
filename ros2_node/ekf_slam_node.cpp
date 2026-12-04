#include "ekf_slam_node.hpp"

#ifdef FS_SLAM_BUILD_ROS2

#include <cmath>

namespace fs_slam_ros2 {

EkfSlamNode::EkfSlamNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("fs_ekf_slam_node", options) {
    fs_slam::EkfConfig cfg;
    cfg.sigma_v = declare_parameter<double>("sigma_v", 0.22);
    cfg.sigma_omega = declare_parameter<double>("sigma_omega", 0.045);
    cfg.sigma_range = declare_parameter<double>("sigma_range", 0.14);
    cfg.sigma_bearing = declare_parameter<double>("sigma_bearing", 0.030);
    cfg.gate_match_chi2 = declare_parameter<double>("gate_match_chi2", 5.991);
    slam_ = fs_slam::EkfSlam(cfg);

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/odometry/wheel", rclcpp::SensorDataQoS(),
        std::bind(&EkfSlamNode::on_wheel_odom, this, std::placeholders::_1));

    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        "/imu/data", rclcpp::SensorDataQoS(),
        std::bind(&EkfSlamNode::on_imu, this, std::placeholders::_1));

    pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>("/slam/pose", 10);
    map_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/slam/cone_map", 10);

    publish_timer_ = create_wall_timer(
        std::chrono::milliseconds(50),
        std::bind(&EkfSlamNode::on_timer_publish, this));
}

void EkfSlamNode::on_wheel_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
    latest_speed_ = msg->twist.twist.linear.x;
}

void EkfSlamNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    latest_yaw_rate_ = msg->angular_velocity.z;
    const rclcpp::Time stamp = msg->header.stamp;
    if (!initialized_) {
        last_predict_time_ = stamp;
        initialized_ = true;
        return;
    }
    const double dt = (stamp - last_predict_time_).seconds();
    if (dt > 1e-4 && dt < 0.5) {
        slam_.predict(fs_slam::ControlInput{latest_speed_, latest_yaw_rate_, dt});
        last_predict_time_ = stamp;
    }
}

void EkfSlamNode::on_timer_publish() {
    const auto p = slam_.pose();
    const auto P = slam_.pose_covariance();

    geometry_msgs::msg::PoseWithCovarianceStamped pose_msg;
    pose_msg.header.stamp = now();
    pose_msg.header.frame_id = "map";
    pose_msg.pose.pose.position.x = p.x;
    pose_msg.pose.pose.position.y = p.y;
    pose_msg.pose.pose.orientation.z = std::sin(0.5 * p.theta);
    pose_msg.pose.pose.orientation.w = std::cos(0.5 * p.theta);
    pose_msg.pose.covariance[0] = P(0, 0);
    pose_msg.pose.covariance[1] = P(0, 1);
    pose_msg.pose.covariance[6] = P(1, 0);
    pose_msg.pose.covariance[7] = P(1, 1);
    pose_msg.pose.covariance[35] = P(2, 2);
    pose_pub_->publish(pose_msg);
}

}  // namespace fs_slam_ros2

#endif  // FS_SLAM_BUILD_ROS2
