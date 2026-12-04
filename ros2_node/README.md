# ROS 2 wrapper

Minimal `rclcpp::Node` adapter around `fs_slam::EkfSlam` (`ekf_slam_node.hpp`, `ekf_slam_node.cpp`).

Topics:
- Subscribes to `/odometry/wheel` (`nav_msgs/msg/Odometry`) and `/imu/data` (`sensor_msgs/msg/Imu`); perception cone detections can call `slam_.update(observations)` directly.
- Publishes `/slam/pose` (`geometry_msgs/msg/PoseWithCovarianceStamped`) and `/slam/cone_map` (`visualization_msgs/msg/MarkerArray`).

Build inside a ROS 2 Humble/Jazzy workspace with `-DFS_SLAM_BUILD_ROS2=ON` linked against `fs_slam_core`.
