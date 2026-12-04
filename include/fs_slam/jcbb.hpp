#pragma once

#include "fs_slam/circuit.hpp"
#include "fs_slam/math_types.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace fs_slam {

enum class AssociationMode : int {
    HybridJcbb = 0,       // Color gate + chi2=9.21 ICM + Trivial 1-to-1 + Bounded Recursive JCBB (depth 8) + Greedy overflow
    NearestNeighbor = 1   // Color gate + chi2=9.21 ICM + Independent per-observation Nearest-Neighbor (no mutual exclusion)
};

struct AssocConfig {
    double chi_sq_threshold = 9.21;                  // 99% chi-square gate for 2 DOF
    double sigma_range = 0.20;                       // [m]
    double sigma_bearing = 5.0 * kPi / 180.0;        // [rad] (5 deg)
    double d_cam = 0.71;                             // Rear axle -> camera lens lever-arm [m]
    int max_jcbb_depth = 8;                          // Bounded recursive JCBB depth before greedy overflow
    AssociationMode mode = AssociationMode::HybridJcbb;
};

struct CompatibilityData {
    std::size_t n_obs = 0;
    std::size_t n_lm = 0;
    std::vector<bool> icm;       // Flattened n_obs x n_lm compatibility flags
    std::vector<double> maha2;   // Flattened n_obs x n_lm Mahalanobis^2 distances (inf if incompatible)

    bool compatible(std::size_t obs_i, std::size_t lm_j) const {
        return icm[obs_i * n_lm + lm_j];
    }
    double cost(std::size_t obs_i, std::size_t lm_j) const {
        return maha2[obs_i * n_lm + lm_j];
    }
};

struct AssociationResult {
    // Pairs of (obs_idx, landmark_slot); landmark_slot == -1 indicates unmatched / new landmark candidate.
    std::vector<std::pair<int, int>> pairs;
    int trivial_matches = 0;
    int jcbb_matches = 0;
    int greedy_overflow_matches = 0;
    int unmatched = 0;
    double total_maha_cost = 0.0;
};

// Computes Individual Compatibility Matrix (ICM) with color hard gating, camera lever-arm
// polar Jacobians (H_r, H_m), and full innovation covariance S = H_r P_rr H_r^T + H_m P_mm H_m^T + H_r P_rm H_m^T + H_m P_mr H_r^T + R.
CompatibilityData compute_compatibility_matrix(
    const RobotState& robot_state,
    const Matrix& P,
    const std::vector<ConeObservation>& observations,
    const std::vector<Landmark>& landmarks,
    const AssocConfig& cfg);

// Solves data association using either Hybrid Trivial 1-to-1 + Bounded Recursive JCBB (depth 8) + Greedy overflow,
// or Independent Nearest-Neighbor (for ablation).
AssociationResult solve_data_association(
    const RobotState& robot_state,
    const Matrix& P,
    const std::vector<ConeObservation>& observations,
    const std::vector<Landmark>& landmarks,
    const AssocConfig& cfg);

}  // namespace fs_slam
