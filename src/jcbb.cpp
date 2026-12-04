#include "fs_slam/jcbb.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace fs_slam {

namespace {

struct JcbbSearchState {
    std::vector<std::pair<int, int>> best_H;
    std::size_t best_H_count = 0;
    double best_H_cost = std::numeric_limits<double>::infinity();
};

void jcbb_recursive(
    std::size_t sorted_idx,
    std::vector<std::pair<int, int>>& current_H,
    double current_cost,
    std::size_t n_sorted,
    const std::vector<int>& sorted_obs_indices,
    const CompatibilityData& compat,
    std::vector<bool>& landmarks_matched,
    JcbbSearchState& best) {
    if (sorted_idx == n_sorted) {
        const std::size_t count = current_H.size();
        if (count > best.best_H_count) {
            best.best_H = current_H;
            best.best_H_count = count;
            best.best_H_cost = current_cost;
        } else if (count == best.best_H_count && current_cost < best.best_H_cost) {
            best.best_H = current_H;
            best.best_H_cost = current_cost;
        }
        return;
    }

    const std::size_t remaining_obs = n_sorted - sorted_idx;
    const std::size_t potential_matches = current_H.size() + remaining_obs;

    // Upper-bound cardinality pruning
    if (potential_matches < best.best_H_count) {
        return;
    }
    // Lower-bound cost pruning when cardinality can at best tie best_H_count
    if (potential_matches == best.best_H_count && current_cost >= best.best_H_cost) {
        return;
    }

    const int real_obs_idx = sorted_obs_indices[sorted_idx];

    // Option A: match real_obs_idx with each individually compatible, unmatched landmark
    for (std::size_t lm_idx = 0; lm_idx < compat.n_lm; ++lm_idx) {
        if (!compat.compatible(static_cast<std::size_t>(real_obs_idx), lm_idx) ||
            landmarks_matched[lm_idx]) {
            continue;
        }
        const double cost = compat.cost(static_cast<std::size_t>(real_obs_idx), lm_idx);
        landmarks_matched[lm_idx] = true;
        current_H.emplace_back(real_obs_idx, static_cast<int>(lm_idx));

        jcbb_recursive(sorted_idx + 1,
                       current_H,
                       current_cost + cost,
                       n_sorted,
                       sorted_obs_indices,
                       compat,
                       landmarks_matched,
                       best);

        current_H.pop_back();
        landmarks_matched[lm_idx] = false;
    }

    // Option B: leave real_obs_idx unmatched (new landmark candidate or clutter)
    jcbb_recursive(sorted_idx + 1,
                   current_H,
                   current_cost,
                   n_sorted,
                   sorted_obs_indices,
                   compat,
                   landmarks_matched,
                   best);
}

}  // namespace

CompatibilityData compute_compatibility_matrix(
    const RobotState& robot_state,
    const Matrix& P,
    const std::vector<ConeObservation>& observations,
    const std::vector<Landmark>& landmarks,
    const AssocConfig& cfg) {
    CompatibilityData out;
    out.n_obs = observations.size();
    out.n_lm = landmarks.size();
    out.icm.assign(out.n_obs * out.n_lm, false);
    out.maha2.assign(out.n_obs * out.n_lm, std::numeric_limits<double>::infinity());

    if (out.n_obs == 0 || out.n_lm == 0 || P.rows() < 4 || P.cols() < 4) {
        return out;
    }

    const double rx = robot_state.x;
    const double ry = robot_state.y;
    const double ryaw = robot_state.yaw;

    const double d_cam = cfg.d_cam;
    const double xc = rx + d_cam * std::cos(ryaw);
    const double yc = ry + d_cam * std::sin(ryaw);

    const double d_dx_dyaw = d_cam * std::sin(ryaw);
    const double d_dy_dyaw = -d_cam * std::cos(ryaw);

    const double r_var = cfg.sigma_range * cfg.sigma_range;
    const double b_var = cfg.sigma_bearing * cfg.sigma_bearing;

    // Extract 4x4 robot covariance P_rr
    double P_rr[4][4];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            P_rr[r][c] = P(static_cast<std::size_t>(r), static_cast<std::size_t>(c));
        }
    }

    for (std::size_t j = 0; j < out.n_lm; ++j) {
        const std::size_t M_idx = 4 + 2 * j;
        if (M_idx + 2 > P.rows()) {
            continue;
        }

        const double lm_x = landmarks[j].x;
        const double lm_y = landmarks[j].y;
        const ConeColor lm_color = landmarks[j].color;

        const double dx = lm_x - xc;
        const double dy = lm_y - yc;
        const double q_sq = std::max(dx * dx + dy * dy, 1e-12);
        const double q = std::sqrt(q_sq);
        const double pred_range = q;
        const double pred_bearing = normalize_angle(std::atan2(dy, dx) - ryaw);

        // H_m (2x2)
        const double Hm[2][2] = {
            {dx / q, dy / q},
            {-dy / q_sq, dx / q_sq}
        };

        // H_r (2x4)
        const double dr_dyaw = (dx * d_dx_dyaw + dy * d_dy_dyaw) / q;
        const double db_dyaw = (dx * d_dy_dyaw - dy * d_dx_dyaw) / q_sq - 1.0;
        const double Hr[2][4] = {
            {-dx / q, -dy / q, 0.0, dr_dyaw},
            {dy / q_sq, -dx / q_sq, 0.0, db_dyaw}
        };

        // P_mm (2x2) and P_rm (4x2)
        const double P_mm[2][2] = {
            {P(M_idx, M_idx), P(M_idx, M_idx + 1)},
            {P(M_idx + 1, M_idx), P(M_idx + 1, M_idx + 1)}
        };
        double P_rm[4][2];
        for (int r = 0; r < 4; ++r) {
            P_rm[r][0] = P(static_cast<std::size_t>(r), M_idx);
            P_rm[r][1] = P(static_cast<std::size_t>(r), M_idx + 1);
        }

        // term1 = H_r P_rr H_r^T
        double HrPrr[2][4] = {{0.0}};
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 4; ++b) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) {
                    s += Hr[a][k] * P_rr[k][b];
                }
                HrPrr[a][b] = s;
            }
        }
        double term1[2][2] = {{0.0}};
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) {
                    s += HrPrr[a][k] * Hr[b][k];
                }
                term1[a][b] = s;
            }
        }

        // term2 = H_m P_mm H_m^T
        double HmPmm[2][2] = {{0.0}};
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                HmPmm[a][b] = Hm[a][0] * P_mm[0][b] + Hm[a][1] * P_mm[1][b];
            }
        }
        double term2[2][2] = {{0.0}};
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                term2[a][b] = HmPmm[a][0] * Hm[b][0] + HmPmm[a][1] * Hm[b][1];
            }
        }

        // term3 = H_r P_rm H_m^T, term4 = term3^T
        double HrPrm[2][2] = {{0.0}};
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) {
                    s += Hr[a][k] * P_rm[k][b];
                }
                HrPrm[a][b] = s;
            }
        }
        double term3[2][2] = {{0.0}};
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                term3[a][b] = HrPrm[a][0] * Hm[b][0] + HrPrm[a][1] * Hm[b][1];
            }
        }

        Mat2 S;
        S.a00 = term1[0][0] + term2[0][0] + term3[0][0] + term3[0][0] + r_var;
        S.a01 = term1[0][1] + term2[0][1] + term3[0][1] + term3[1][0];
        S.a10 = term1[1][0] + term2[1][0] + term3[1][0] + term3[0][1];
        S.a11 = term1[1][1] + term2[1][1] + term3[1][1] + term3[1][1] + b_var;

        Mat2 S_inv;
        if (!S.invert(S_inv, 1e-12)) {
            continue;
        }

        for (std::size_t i = 0; i < out.n_obs; ++i) {
            // 1. Hard color gating
            if (observations[i].color != lm_color) {
                continue;
            }
            // 2. Polar innovation
            const double y_r = observations[i].range - pred_range;
            const double y_b = normalize_angle(observations[i].bearing - pred_bearing);
            // 3. Mahalanobis squared distance d2 = y^T S^{-1} y
            const double d2 = y_r * (S_inv.a00 * y_r + S_inv.a01 * y_b) +
                              y_b * (S_inv.a10 * y_r + S_inv.a11 * y_b);

            if (d2 < cfg.chi_sq_threshold) {
                out.icm[i * out.n_lm + j] = true;
                out.maha2[i * out.n_lm + j] = d2;
            }
        }
    }

    return out;
}

AssociationResult solve_data_association(
    const RobotState& robot_state,
    const Matrix& P,
    const std::vector<ConeObservation>& observations,
    const std::vector<Landmark>& landmarks,
    const AssocConfig& cfg) {
    AssociationResult result;
    const std::size_t n_obs = observations.size();
    const std::size_t n_lm = landmarks.size();

    if (n_obs == 0) {
        return result;
    }

    if (n_lm == 0) {
        for (std::size_t i = 0; i < n_obs; ++i) {
            result.pairs.emplace_back(static_cast<int>(i), -1);
        }
        result.unmatched = static_cast<int>(n_obs);
        return result;
    }

    const CompatibilityData compat = compute_compatibility_matrix(robot_state, P, observations, landmarks, cfg);

    // Ablation mode: independent Nearest-Neighbor on the same ICM (no mutual exclusion).
    if (cfg.mode == AssociationMode::NearestNeighbor) {
        std::vector<int> unmatched_obs;
        for (std::size_t i = 0; i < n_obs; ++i) {
            int best_lm = -1;
            double best_d2 = std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < n_lm; ++j) {
                if (compat.compatible(i, j)) {
                    const double d2 = compat.cost(i, j);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_lm = static_cast<int>(j);
                    }
                }
            }
            if (best_lm != -1) {
                result.pairs.emplace_back(static_cast<int>(i), best_lm);
                result.total_maha_cost += best_d2;
            } else {
                unmatched_obs.push_back(static_cast<int>(i));
            }
        }
        for (int obs_i : unmatched_obs) {
            result.pairs.emplace_back(obs_i, -1);
        }
        result.unmatched = static_cast<int>(unmatched_obs.size());
        return result;
    }

    // Hybrid Trivial 1-to-1 + Bounded Recursive JCBB (depth 8) + Greedy overflow.
    std::vector<int> obs_counts(n_obs, 0);
    std::vector<int> lm_counts(n_lm, 0);
    for (std::size_t i = 0; i < n_obs; ++i) {
        for (std::size_t j = 0; j < n_lm; ++j) {
            if (compat.compatible(i, j)) {
                ++obs_counts[i];
                ++lm_counts[j];
            }
        }
    }

    std::vector<bool> landmarks_matched(n_lm, false);
    std::vector<std::pair<int, int>> current_H;
    double initial_cost = 0.0;
    std::vector<int> remaining_obs_indices;

    // 1. Identify trivial 1-to-1 matches
    for (std::size_t i = 0; i < n_obs; ++i) {
        if (obs_counts[i] == 1) {
            std::size_t target_lm = 0;
            for (std::size_t j = 0; j < n_lm; ++j) {
                if (compat.compatible(i, j)) {
                    target_lm = j;
                    break;
                }
            }
            if (lm_counts[target_lm] == 1) {
                landmarks_matched[target_lm] = true;
                current_H.emplace_back(static_cast<int>(i), static_cast<int>(target_lm));
                initial_cost += compat.cost(i, target_lm);
                ++result.trivial_matches;
                continue;
            }
        }
        if (obs_counts[i] == 0) {
            continue;
        }
        remaining_obs_indices.push_back(static_cast<int>(i));
    }

    // 2. Sort remaining ambiguous observations ascending by best Mahalanobis cost (tie-break by obs index)
    std::vector<std::pair<double, int>> matchable_remaining;
    for (int obs_i : remaining_obs_indices) {
        double best_dist = std::numeric_limits<double>::infinity();
        bool any = false;
        for (std::size_t j = 0; j < n_lm; ++j) {
            if (compat.compatible(static_cast<std::size_t>(obs_i), j) && !landmarks_matched[j]) {
                best_dist = std::min(best_dist, compat.cost(static_cast<std::size_t>(obs_i), j));
                any = true;
            }
        }
        if (any) {
            matchable_remaining.emplace_back(best_dist, obs_i);
        }
    }
    std::sort(matchable_remaining.begin(), matchable_remaining.end());

    std::vector<int> sorted_obs_indices;
    sorted_obs_indices.reserve(matchable_remaining.size());
    for (const auto& item : matchable_remaining) {
        sorted_obs_indices.push_back(item.second);
    }

    const std::size_t max_depth = static_cast<std::size_t>(std::max(0, cfg.max_jcbb_depth));
    const std::size_t n_matchable = sorted_obs_indices.size();
    const std::size_t n_jcbb = std::min(n_matchable, max_depth);

    std::vector<int> jcbb_obs_indices(sorted_obs_indices.begin(),
                                      sorted_obs_indices.begin() + static_cast<std::ptrdiff_t>(n_jcbb));
    std::vector<int> greedy_obs_indices(sorted_obs_indices.begin() + static_cast<std::ptrdiff_t>(n_jcbb),
                                        sorted_obs_indices.end());

    // 3. Bounded Recursive JCBB on the top max_jcbb_depth ambiguous observations
    JcbbSearchState best;
    best.best_H = current_H;
    best.best_H_count = current_H.size();
    best.best_H_cost = initial_cost;

    if (n_jcbb > 0) {
        jcbb_recursive(0,
                       current_H,
                       initial_cost,
                       n_jcbb,
                       jcbb_obs_indices,
                       compat,
                       landmarks_matched,
                       best);
    }
    result.jcbb_matches = static_cast<int>(best.best_H.size()) - result.trivial_matches;

    // 4. Greedy overflow under mutual exclusion for observations beyond MAX_JCBB_DEPTH
    double total_cost = best.best_H_cost;
    if (!greedy_obs_indices.empty()) {
        std::fill(landmarks_matched.begin(), landmarks_matched.end(), false);
        for (const auto& p : best.best_H) {
            if (p.second != -1) {
                landmarks_matched[static_cast<std::size_t>(p.second)] = true;
            }
        }
        for (int obs_i : greedy_obs_indices) {
            int best_lm = -1;
            double best_d2 = std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < n_lm; ++j) {
                if (compat.compatible(static_cast<std::size_t>(obs_i), j) && !landmarks_matched[j]) {
                    const double d2 = compat.cost(static_cast<std::size_t>(obs_i), j);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_lm = static_cast<int>(j);
                    }
                }
            }
            if (best_lm != -1) {
                landmarks_matched[static_cast<std::size_t>(best_lm)] = true;
                best.best_H.emplace_back(obs_i, best_lm);
                total_cost += best_d2;
                ++result.greedy_overflow_matches;
            }
        }
    }

    // 5. Append unmatched observations (-1) in ascending observation index order
    std::vector<bool> obs_assigned(n_obs, false);
    for (const auto& p : best.best_H) {
        obs_assigned[static_cast<std::size_t>(p.first)] = true;
    }
    for (std::size_t i = 0; i < n_obs; ++i) {
        if (!obs_assigned[i]) {
            best.best_H.emplace_back(static_cast<int>(i), -1);
            ++result.unmatched;
        }
    }

    result.pairs = std::move(best.best_H);
    result.total_maha_cost = total_cost;
    return result;
}

}  // namespace fs_slam
