#pragma once

#include "fs_slam/circuit.hpp"
#include "fs_slam/math_types.hpp"

#include <cstddef>
#include <vector>

namespace fs_slam {

struct EkfConfig {
    // Process noise (matched or slightly conservative relative to sensors)
    double sigma_v = 0.22;         // [m/s]
    double sigma_omega = 0.045;    // [rad/s]

    // Observation noise
    double sigma_range = 0.14;     // [m]
    double sigma_bearing = 0.030;  // [rad]

    // Mahalanobis data association gating (2 DOF chi-square)
    double gate_match_chi2 = 5.991;    // 95% confidence gate for matching existing landmark
    double gate_new_chi2 = 20.0;       // Minimum Mahalanobis^2 distance to spawn new candidate
    double min_new_landmark_dist = 2.2;// Minimum Euclidean distance [m] from existing landmarks
    bool use_color_gating = true;

    // Clutter rejection: require N consistent hits before promoting landmark into EKF state
    int confirm_hits = 3;
    double confirm_radius = 1.0;       // [m]
    int max_tentative_age = 12;        // frames

    std::size_t max_landmarks = 200;
};

struct StepStats {
    int num_observations = 0;
    int num_associated = 0;
    int num_new_landmarks = 0;
    int num_rejected_clutter = 0;
    double step_latency_us = 0.0;
};

struct TentativeLandmark {
    double x = 0.0;
    double y = 0.0;
    ConeColor color = ConeColor::Unknown;
    int hits = 0;
    int last_seen_step = 0;
};

class EkfSlam {
public:
    explicit EkfSlam(const EkfConfig& cfg = EkfConfig{});

    void reset(const Pose2D& initial_pose = Pose2D{});

    // Motion update (unicycle kinematics with analytical sparse Jacobians).
    void predict(const ControlInput& u);

    // Measurement update with Mahalanobis nearest-neighbor association + clutter rejection.
    StepStats update(const std::vector<ConeObservation>& observations);

    Pose2D pose() const;
    Mat3 pose_covariance() const;
    std::vector<Landmark> landmarks() const;
    std::size_t num_landmarks() const { return landmark_colors_.size(); }
    const Matrix& covariance() const { return P_; }
    const std::vector<double>& state() const { return x_; }

private:
    bool associate_observation(const ConeObservation& obs,
                               int& best_idx,
                               double& best_maha2,
                               double& min_euclid) const;

    void update_landmark(int lm_idx, const ConeObservation& obs);
    void augment_landmark(const ConeObservation& obs);
    void handle_tentative(const ConeObservation& obs, int& new_landmarks_added);

    EkfConfig cfg_;
    std::vector<double> x_;               // [px, py, theta, mx_0, my_0, ...]
    Matrix P_;                            // (3 + 2N) x (3 + 2N)
    std::vector<ConeColor> landmark_colors_;
    std::vector<TentativeLandmark> tentative_;
    int step_counter_ = 0;
};

// Pure dead-reckoning baseline for direct RMSE comparison.
Pose2D propagate_dead_reckoning(const Pose2D& prev, const ControlInput& u);

}  // namespace fs_slam
