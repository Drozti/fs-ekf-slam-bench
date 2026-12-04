#include "ekf_slam_node.hpp"

#ifdef FS_SLAM_BUILD_ROS2

#include <cmath>
#include <numeric>

namespace fs_slam_ros2 {

EkfSlamNode::EkfSlamNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("fs_ekf_slam_node", options) {
    fs_slam::EkfConfig cfg;
    cfg.lr = declare_parameter<double>("lr", 0.79);
    cfg.d_cam = declare_parameter<double>("d_cam", 0.71);
    cfg.assoc.d_cam = cfg.d_cam;
    cfg.assoc.chi_sq_threshold = declare_parameter<double>("chi_sq_threshold", 9.21);
    cfg.assoc.max_jcbb_depth = declare_parameter<int>("max_jcbb_depth", 8);
    cfg.min_cone_separation_any = declare_parameter<double>("min_cone_separation_any", 0.8);
    cfg.min_cone_separation_same_color = declare_parameter<double>("min_cone_separation_same_color", 1.3);
    required_gps_samples_ = static_cast<std::size_t>(declare_parameter<int>("required_gps_samples", 10));

    slam_ = fs_slam::EkfSlam(cfg);

    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        "/imu/data", rclcpp::SensorDataQoS(),
        std::bind(&EkfSlamNode::on_imu, this, std::placeholders::_1));

    gps_sub_ = create_subscription<sensor_msgs::msg::NavSatFix>(
        "/gps", rclcpp::SensorDataQoS(),
        std::bind(&EkfSlamNode::on_gps, this, std::placeholders::_1));

    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/slam", 10);
    map_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/slam/cone_markers", 10);
}

void EkfSlamNode::on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    const rclcpp::Time stamp = msg->header.stamp;
    double dt = 0.001;
    if (imu_initialized_) {
        const double raw_dt = (stamp - last_imu_time_).seconds();
        if (raw_dt > 0.0) {
            dt = raw_dt;
        }
    } else {
        imu_initialized_ = true;
    }
    last_imu_time_ = stamp;

    const fs_slam::Quaternion q{
        msg->orientation.x,
        msg->orientation.y,
        msg->orientation.z,
        msg->orientation.w
    };
    const double imu_yaw = fs_slam::quaternion_to_yaw(q);
    const double grav_x = fs_slam::gravity_x_from_quaternion(q, slam_.config().gravity);

    fs_slam::ImuMeasurement imu;
    imu.accel_x = msg->linear_acceleration.x;
    imu.yaw_rate = msg->angular_velocity.z;
    imu.yaw = imu_yaw;
    imu.grav_x = grav_x;
    imu.dt = dt;

    slam_.predict(imu);
    slam_.update_yaw_only(imu_yaw);
    publish_odometry();
}

void EkfSlamNode::on_gps(const sensor_msgs::msg::NavSatFix::SharedPtr msg) {
    if (!gps_origin_ready_) {
        gps_lat_buf_.push_back(msg->latitude);
        gps_lon_buf_.push_back(msg->longitude);
        if (gps_lat_buf_.size() < required_gps_samples_) {
            return;
        }
        const double lat0 = std::accumulate(gps_lat_buf_.begin(), gps_lat_buf_.end(), 0.0) /
                            static_cast<double>(gps_lat_buf_.size());
        const double lon0 = std::accumulate(gps_lon_buf_.begin(), gps_lon_buf_.end(), 0.0) /
                            static_cast<double>(gps_lon_buf_.size());
        slam_.reset(slam_.robot_state(), lat0, lon0);
        gps_origin_ready_ = true;
        return;
    }
    slam_.update_gps_latlon(msg->latitude, msg->longitude);
}

void EkfSlamNode::on_cone_observations(const std::vector<fs_slam::ConeObservation>& observations) {
    slam_.process_observations(observations);
    publish_odometry();
    publish_cone_markers();
}

void EkfSlamNode::publish_odometry() {
    const auto st = slam_.robot_state();
    const auto P = slam_.pose_xyyaw_covariance();

    nav_msgs::msg::Odometry odom;
    odom.header.stamp = now();
    odom.header.frame_id = "odom";
    odom.pose.pose.position.x = st.x;
    odom.pose.pose.position.y = st.y;
    odom.pose.pose.orientation.w = std::cos(0.5 * st.yaw);
    odom.pose.pose.orientation.z = std::sin(0.5 * st.yaw);
    odom.twist.twist.linear.x = st.v;
    odom.pose.covariance[0] = P(0, 0);
    odom.pose.covariance[1] = P(0, 1);
    odom.pose.covariance[6] = P(1, 0);
    odom.pose.covariance[7] = P(1, 1);
    odom.pose.covariance[35] = P(2, 2);
    odom_pub_->publish(odom);
}

void EkfSlamNode::publish_cone_markers() {
    visualization_msgs::msg::MarkerArray arr;
    const auto lms = slam_.landmarks();
    arr.markers.reserve(lms.size());
    const auto stamp = now();
    for (const auto& lm : lms) {
        visualization_msgs::msg::Marker m;
        m.header.stamp = stamp;
        m.header.frame_id = "odom";
        m.id = lm.id;
        m.type = visualization_msgs::msg::Marker::CYLINDER;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = lm.x;
        m.pose.position.y = lm.y;
        m.pose.position.z = 0.16;
        m.scale.x = 0.22;
        m.scale.y = 0.22;
        m.scale.z = 0.32;
        m.color.a = 1.0f;
        if (lm.color == fs_slam::ConeColor::Blue) {
            m.color.b = 1.0f;
        } else if (lm.color == fs_slam::ConeColor::Yellow) {
            m.color.r = 1.0f;
            m.color.g = 0.85f;
        } else {
            m.color.r = 1.0f;
            m.color.g = 0.45f;
        }
        arr.markers.push_back(m);
    }
    map_pub_->publish(arr);
}

}  // namespace fs_slam_ros2

#endif  // FS_SLAM_BUILD_ROS2
