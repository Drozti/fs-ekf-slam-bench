#pragma once

#include "fs_slam/circuit.hpp"
#include "fs_slam/ekf_slam.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace fs_slam {

struct BenchmarkMetrics {
    double ekf_pos_rmse_m = 0.0;
    double ekf_heading_rmse_deg = 0.0;
    double ekf_final_err_m = 0.0;
    double dr_pos_rmse_m = 0.0;
    double dr_heading_rmse_deg = 0.0;
    double dr_final_err_m = 0.0;
    double landmark_rmse_m = 0.0;
    double mean_nees = 0.0;
    int mapped_landmarks = 0;
    int true_landmarks = 0;
    double latency_mean_us = 0.0;
    double latency_p50_us = 0.0;
    double latency_p95_us = 0.0;
    double latency_p99_us = 0.0;
    double latency_max_us = 0.0;
    bool covariance_psd = true;
};

inline double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline double compute_pose_nees(const Pose2D& est, const Pose2D& truth, const Mat3& P_rr) {
    Mat3 P_inv;
    if (!P_rr.invert(P_inv, 1e-12)) {
        return 0.0;
    }
    const double e[3] = {
        est.x - truth.x,
        est.y - truth.y,
        wrap_angle(est.theta - truth.theta)
    };
    double nees = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            nees += e[r] * P_inv(r, c) * e[c];
        }
    }
    return nees;
}

inline double compute_landmark_rmse(const std::vector<Landmark>& est,
                                    const std::vector<Landmark>& truth) {
    if (est.empty() || truth.empty()) {
        return 0.0;
    }
    double sq_sum = 0.0;
    for (const auto& lm : est) {
        double best_d2 = 1e18;
        for (const auto& gt : truth) {
            const double dx = lm.x - gt.x;
            const double dy = lm.y - gt.y;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
            }
        }
        sq_sum += best_d2;
    }
    return std::sqrt(sq_sum / static_cast<double>(est.size()));
}

}  // namespace fs_slam
