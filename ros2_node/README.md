# ROS 2 wrapper

Minimal `rclcpp::Node` adapter around `fs_slam::EkfSlam` (`4 + 2N` rear-axle state + Hybrid JCBB depth-8 data association + covariance-trace duplicate pruning).

Topics and hooks:
- `/imu/data` (`sensor_msgs/msg/Imu`): extracts quaternion yaw + gravity compensation, runs `O(N)` block predict and rank-1 yaw update.
- `/gps` (`sensor_msgs/msg/NavSatFix`): averages initial samples for local tangent-plane ENU origin, applies rear-axle lever-arm offset (`lr = 0.79 m`), and runs gated `O(N^2)` Joseph GPS update.
- `on_cone_observations(...)`: accepts camera-frame polar detections `(r_c, b_c, color)` (`d_cam = 0.71 m`) from any perception message type and runs Hybrid JCBB + sparse 5-column Joseph updates + duplicate pruning.
- Publishes `/slam` (`nav_msgs/msg/Odometry`) and `/slam/cone_markers` (`visualization_msgs/msg/MarkerArray`).

Build inside a ROS 2 Humble/Jazzy workspace with `-DFS_SLAM_BUILD_ROS2=ON` linked against `fs_slam_core`.
