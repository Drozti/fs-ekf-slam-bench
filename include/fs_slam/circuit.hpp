#pragma once

#include "fs_slam/math_types.hpp"

#include <cstdint>
#include <vector>

namespace fs_slam {

enum class ConeColor : int {
    Blue = 0,
    Yellow = 1,
    Orange = 2
};

struct Landmark {
    int id = -1;
    double x = 0.0;
    double y = 0.0;
    ConeColor color = ConeColor::Blue;
};

struct ImuMeasurement {
    double accel_x = 0.0;   // Longitudinal acceleration [m/s^2]
    double yaw_rate = 0.0;  // Angular velocity around z [rad/s]
    double yaw = 0.0;       // Orientation yaw [rad] extracted from quaternion
    double grav_x = 0.0;    // Gravity compensation component along vehicle x [m/s^2]
    double dt = 0.05;       // Step duration [s]
};

struct GpsMeasurement {
    bool valid = false;
    double lat_deg = 0.0;
    double lon_deg = 0.0;
};

// Camera-frame polar cone detection: (r_c, b_c) measured from camera lens (+d_cam forward of rear axle).
struct ConeObservation {
    double range = 0.0;       // r_c [m]
    double bearing = 0.0;     // b_c [rad]
    ConeColor color = ConeColor::Blue;
    int ground_truth_id = -1; // -1 for split/clutter detections (never used by SLAM)
};

struct SimStep {
    double time_s = 0.0;
    RobotState true_state;
    ImuMeasurement true_imu;
    ImuMeasurement noisy_imu;
    GpsMeasurement gps;
    std::vector<ConeObservation> observations;
};

struct SimConfig {
    double dt = 0.05;                    // 20 Hz IMU & perception step
    int gps_every_n_steps = 4;           // 5 Hz GNSS update
    int num_laps = 2;
    double track_half_width = 2.5;       // [m] (5.0 m lane width)
    double cone_spacing = 4.8;           // [m] along centerline
    double nominal_speed = 9.0;          // [m/s]

    // Physical vehicle geometry (rear-axle reference frame)
    double lr = 0.79;                    // Rear axle to GNSS antenna / CG [m]
    double d_cam = 0.71;                 // Rear axle to camera lens [m]
    double lat0_deg = 45.0;              // Synthetic local ENU origin latitude [deg]
    double lon0_deg = 5.0;               // Synthetic local ENU origin longitude [deg]

    // IMU noise & bias (1-sigma)
    double sigma_accel = 0.25;           // [m/s^2]
    double accel_bias = 0.03;            // [m/s^2]
    double sigma_yaw_rate = 0.030;       // [rad/s]
    double yaw_rate_bias = 0.005;        // [rad/s]
    double sigma_imu_yaw = 0.12;         // [rad]
    double imu_yaw_drift_amp = 0.05;     // [rad] low-frequency magnetic disturbance

    // GNSS noise (1-sigma in local ENU meters)
    double sigma_gps = 1.60;             // [m]
    double gps_outlier_prob = 0.02;      // Occasional multipath spike
    double gps_outlier_sigma = 8.0;      // [m]

    // Camera cone detector model
    double min_range = 0.8;              // [m]
    double max_range = 15.0;             // [m]
    double half_fov = 1.05;              // [rad] (~120 deg horizontal FoV)
    double sigma_range = 0.16;           // [m]
    double sigma_bearing = 0.045;        // [rad] (~2.6 deg)
    double detection_prob = 0.92;
    double double_detection_prob = 0.06; // Split bounding-box / ghost near true cone
    double double_detection_range_std = 0.45;   // [m]
    double double_detection_bearing_std = 0.07; // [rad]
    double clutter_rate = 0.0;           // Isolated false positives per frame

    std::uint32_t seed = 42;
};

struct SyntheticDataset {
    RobotState initial_state;
    double lat0_deg = 45.0;
    double lon0_deg = 5.0;
    std::vector<Landmark> true_landmarks;
    std::vector<SimStep> steps;
    double track_length_m = 0.0;
};

SyntheticDataset generate_fs_circuit_dataset(const SimConfig& cfg);

}  // namespace fs_slam
