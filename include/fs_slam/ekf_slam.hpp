#pragma once

#include "fs_slam/circuit.hpp"
#include "fs_slam/jcbb.hpp"
#include "fs_slam/math_types.hpp"

#include <cstddef>
#include <vector>

namespace fs_slam {

struct EkfConfig {
    // Initial robot covariance diagonal (4x4): diag(init_cov_diag)
    double init_cov_diag = 1e-5;

    // Robot process noise Q_robot = diag(q_x, q_y, q_v, q_yaw), scaled by max(dt, 1e-3)
    double q_x = 0.1;
    double q_y = 0.1;
    double q_v = 0.1;
    double q_yaw = 0.01;

    // Measurement noise parameters
    double r_yaw = 0.05;               // [rad^2]
    double r_gps_x = 3.27;             // [m^2]
    double r_gps_y = 3.27;             // [m^2]
    double r_lm_range = 0.30 * 0.30;   // [m^2]
    double r_lm_bearing = 0.30 * 0.30; // [rad^2]

    // Gating thresholds
    double mahalanobis_gate_gps = 4.605; // 90% chi-sq gate for 2 DOF
    bool use_gps_gate = true;

    // Vehicle physical constants
    double lr = 0.79;                  // Rear axle to GNSS antenna / CG [m]
    double wheelbase = 1.5;            // [m]
    double d_cam = 0.71;               // Rear axle to camera lens [m]
    double gravity = 9.81;             // [m/s^2]
    double r_earth = 6378137.0;        // WGS84 equatorial radius [m]

    // Stationary clamp thresholds
    double stationary_v_thresh = 0.004;
    double stationary_yaw_rate_thresh = 0.04;

    // Duplicate landmark management
    double min_cone_separation_any = 0.8;        // [m]
    double min_cone_separation_same_color = 1.3; // [m]
    bool use_proximity_redirect = true;
    bool use_covariance_pruning = true;

    // Data association config (ICM + Hybrid JCBB or NN ablation)
    AssocConfig assoc{};
};

struct StepStats {
    int num_observations = 0;
    int num_associated = 0;
    int num_new_landmarks = 0;
    int num_pruned = 0;
    int gps_accepted = 0;
    int gps_rejected = 0;
    double step_latency_us = 0.0;
};

class EkfSlam {
public:
    static constexpr std::size_t kRobotDim = 4;

    explicit EkfSlam(const EkfConfig& cfg = EkfConfig{});

    void reset(const RobotState& initial_state = RobotState{},
               double lat0_deg = 45.0,
               double lon0_deg = 5.0);

    // Block-sparse O(N) covariance prediction with midpoint yaw integration & stationary clamp.
    void predict(const ImuMeasurement& imu);

    // Scalar rank-1 Joseph-simplified IMU yaw update.
    void update_yaw_only(double z_yaw);

    // Local tangent-plane ENU GNSS update with rear-axle lever-arm offset (lr = 0.79 m).
    // Returns true if accepted, false if rejected by Mahalanobis gate or singularity.
    bool update_gps_latlon(double lat_deg, double lon_deg);
    bool update_gps_rear_axle(double x_rear_gps, double y_rear_gps);

    // Full landmark cycle: data association (Hybrid JCBB or NN) -> sparse 5-col Joseph updates ->
    // landmark augmentation -> covariance-trace duplicate pruning.
    StepStats process_observations(const std::vector<ConeObservation>& observations);

    // Direct single-landmark operations (public for deterministic unit testing & ROS 2 wrappers).
    bool update_landmark(std::size_t slot, double z_range, double z_bearing);
    void add_new_landmark(double z_range, double z_bearing, ConeColor color);
    int prune_close_landmarks();

    // Accessors
    RobotState robot_state() const;
    Mat3 pose_xyyaw_covariance() const;
    std::vector<Landmark> landmarks() const;
    std::size_t num_landmarks() const { return landmark_colors_.size(); }
    const std::vector<double>& state() const { return x_; }
    const Matrix& covariance() const { return P_; }
    const EkfConfig& config() const { return cfg_; }

private:
    std::size_t landmark_state_index(std::size_t slot) const {
        return kRobotDim + 2 * slot;
    }

    EkfConfig cfg_;
    double lat0_rad_ = 0.0;
    double lon0_rad_ = 0.0;
    std::vector<double> x_;               // [x, y, v, yaw, lx_0, ly_0, ...]
    Matrix P_;                            // (4 + 2N) x (4 + 2N)
    std::vector<ConeColor> landmark_colors_;
};

// Open-loop dead-reckoning propagation using the exact same rear-axle IMU kinematic model.
RobotState propagate_dead_reckoning(const RobotState& prev, const ImuMeasurement& imu,
                                    double stationary_v_thresh = 0.004,
                                    double stationary_yaw_rate_thresh = 0.04);

}  // namespace fs_slam
