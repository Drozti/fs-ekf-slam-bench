#pragma once

#include "fs_slam/math_types.hpp"

#include <cstdint>
#include <vector>

namespace fs_slam {

enum class ConeColor : int {
    Blue = 0,    // Left boundary
    Yellow = 1,  // Right boundary
    Unknown = 2
};

struct Landmark {
    int id = -1;
    double x = 0.0;
    double y = 0.0;
    ConeColor color = ConeColor::Unknown;
};

struct ControlInput {
    double v = 0.0;      // Forward wheel speed [m/s]
    double omega = 0.0;  // IMU yaw rate [rad/s]
    double dt = 0.05;    // Time step [s]
};

struct ConeObservation {
    double range = 0.0;       // [m]
    double bearing = 0.0;     // [rad] in vehicle frame
    ConeColor color = ConeColor::Unknown;
    int ground_truth_id = -1; // -1 for synthetic clutter / false positive (never used by SLAM)
};

struct SimStep {
    double time_s = 0.0;
    Pose2D true_pose;
    ControlInput true_control;
    ControlInput noisy_control;
    std::vector<ConeObservation> observations;
};

struct SimConfig {
    double dt = 0.05;                    // 20 Hz estimation loop
    int num_laps = 2;
    double track_half_width = 2.6;       // [m] (5.2 m total Formula Student lane width)
    double cone_spacing = 5.5;           // [m] along centerline
    double nominal_speed = 9.0;          // [m/s] (~32 km/h autocross average)

    // Control sensor noise (1-sigma)
    double sigma_v = 0.18;               // Wheel odometry speed noise [m/s]
    double sigma_omega = 0.035;          // IMU yaw-rate noise [rad/s]
    double omega_bias = 0.004;           // Uncalibrated IMU yaw-rate drift bias [rad/s]

    // Perception (LiDAR / camera cone detector) model
    double max_range = 16.0;             // [m]
    double min_range = 1.0;              // [m]
    double half_fov = 1.15;              // [rad] (~132 deg total horizontal FoV)
    double sigma_range = 0.12;           // [m]
    double sigma_bearing = 0.025;        // [rad] (~1.4 deg)
    double detection_prob = 0.92;        // Probability of detecting a visible cone
    double clutter_rate = 0.10;          // Expected false-positive cone detections per frame

    std::uint32_t seed = 42;
};

struct SyntheticDataset {
    Pose2D initial_pose;
    std::vector<Landmark> true_landmarks;
    std::vector<SimStep> steps;
    double track_length_m = 0.0;
};

SyntheticDataset generate_fs_circuit_dataset(const SimConfig& cfg);

}  // namespace fs_slam
