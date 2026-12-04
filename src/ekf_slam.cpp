#include "fs_slam/ekf_slam.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace fs_slam {

EkfSlam::EkfSlam(const EkfConfig& cfg) : cfg_(cfg) {
    reset();
}

void EkfSlam::reset(const RobotState& initial_state, double lat0_deg, double lon0_deg) {
    lat0_rad_ = lat0_deg * kPi / 180.0;
    lon0_rad_ = lon0_deg * kPi / 180.0;
    x_ = {initial_state.x, initial_state.y, initial_state.v, normalize_angle(initial_state.yaw)};
    P_ = Matrix(kRobotDim, kRobotDim, 0.0);
    for (std::size_t i = 0; i < kRobotDim; ++i) {
        P_(i, i) = cfg_.init_cov_diag;
    }
    landmark_colors_.clear();
}

void EkfSlam::predict(const ImuMeasurement& imu) {
    const std::size_t n = x_.size();
    const double dt = (imu.dt > 0.0) ? imu.dt : 0.001;

    double x = x_[0];
    double y = x_[1];
    double v = x_[2];
    double yaw = x_[3];

    double yaw_rate = imu.yaw_rate;
    double a = imu.accel_x - imu.grav_x;

    // Stationary clamp preventing zero-velocity drift and reverse creep
    if (std::abs(v) < cfg_.stationary_v_thresh &&
        std::abs(yaw_rate) < cfg_.stationary_yaw_rate_thresh) {
        yaw_rate = 0.0;
        v = 0.0;
        if (a < 0.0) {
            a = 0.0;
        }
    }

    const double yaw_pred = normalize_angle(yaw + yaw_rate * dt);
    const double yaw_mid = normalize_angle(yaw + 0.5 * yaw_rate * dt);
    const double c = std::cos(yaw_mid);
    const double s = std::sin(yaw_mid);

    x_[0] = x + v * c * dt;
    x_[1] = y + v * s * dt;
    x_[2] = std::max(0.0, v + a * dt);
    x_[3] = yaw_pred;

    // 4x4 robot motion Jacobian evaluated at midpoint heading
    Mat4 F = Mat4::identity();
    F(0, 2) = c * dt;
    F(0, 3) = -v * s * dt;
    F(1, 2) = s * dt;
    F(1, 3) = v * c * dt;

    // Block-sparse O(N) covariance propagation:
    // P_rr = F P_rr F^T + Q_robot * max(dt, 1e-3)
    const double dt_q = std::max(dt, 1e-3);
    double P_rr[4][4];
    for (std::size_t r = 0; r < kRobotDim; ++r) {
        for (std::size_t col = 0; col < kRobotDim; ++col) {
            P_rr[r][col] = P_(r, col);
        }
    }

    double FP[4][4] = {{0.0}};
    for (std::size_t r = 0; r < kRobotDim; ++r) {
        for (std::size_t col = 0; col < kRobotDim; ++col) {
            double sum = 0.0;
            for (std::size_t k = 0; k < kRobotDim; ++k) {
                sum += F(r, k) * P_rr[k][col];
            }
            FP[r][col] = sum;
        }
    }

    const double q_diag[4] = {
        cfg_.q_x * dt_q,
        cfg_.q_y * dt_q,
        cfg_.q_v * dt_q,
        cfg_.q_yaw * dt_q
    };

    double next_Prr[4][4] = {{0.0}};
    for (std::size_t r = 0; r < kRobotDim; ++r) {
        for (std::size_t col = 0; col < kRobotDim; ++col) {
            double sum = (r == col) ? q_diag[r] : 0.0;
            for (std::size_t k = 0; k < kRobotDim; ++k) {
                sum += FP[r][k] * F(col, k);
            }
            next_Prr[r][col] = sum;
        }
    }

    for (std::size_t r = 0; r < kRobotDim; ++r) {
        for (std::size_t col = 0; col < kRobotDim; ++col) {
            P_(r, col) = 0.5 * (next_Prr[r][col] + next_Prr[col][r]);
        }
    }

    // Cross-covariance block P_rl = F * P[:4, 4:], P_lr = P_rl^T in O(N)
    if (n > kRobotDim) {
        for (std::size_t col = kRobotDim; col < n; ++col) {
            const double p0 = P_(0, col);
            const double p1 = P_(1, col);
            const double p2 = P_(2, col);
            const double p3 = P_(3, col);

            const double np0 = p0 + F(0, 2) * p2 + F(0, 3) * p3;
            const double np1 = p1 + F(1, 2) * p2 + F(1, 3) * p3;

            P_(0, col) = np0;
            P_(1, col) = np1;
            P_(col, 0) = np0;
            P_(col, 1) = np1;
            // Rows 2 and 3 of F are identity rows, so P_(2, col) and P_(3, col) are unchanged.
        }
    }
}

void EkfSlam::update_yaw_only(double z_yaw) {
    const std::size_t n = x_.size();
    const double innovation = normalize_angle(z_yaw - x_[3]);

    std::vector<double> p3(n);
    for (std::size_t i = 0; i < n; ++i) {
        p3[i] = P_(i, 3);
    }

    const double S = p3[3] + cfg_.r_yaw;
    if (S <= 1e-12) {
        return;
    }
    const double inv_S = 1.0 / S;

    for (std::size_t i = 0; i < n; ++i) {
        x_[i] += (p3[i] * inv_S) * innovation;
    }
    x_[3] = normalize_angle(x_[3]);

    // Joseph form P - K p3^T - p3 K^T + K S K^T with K = p3 / S simplifies identically to P - p3 p3^T / S.
    for (std::size_t r = 0; r < n; ++r) {
        const double factor = p3[r] * inv_S;
        double* row_r = P_.row_ptr(r);
        for (std::size_t c = r; c < n; ++c) {
            const double val = row_r[c] - factor * p3[c];
            row_r[c] = val;
            P_(c, r) = val;
        }
    }
}

bool EkfSlam::update_gps_latlon(double lat_deg, double lon_deg) {
    const double lat_rad = lat_deg * kPi / 180.0;
    const double lon_rad = lon_deg * kPi / 180.0;

    // Local tangent-plane ENU projection
    const double x_gps_raw = (lon_rad - lon0_rad_) * std::cos(lat0_rad_) * cfg_.r_earth;
    const double y_gps_raw = (lat_rad - lat0_rad_) * cfg_.r_earth;

    // Transform GNSS antenna (+lr forward of rear axle, initialized at yaw=0) to rear-axle frame
    const double yaw = x_[3];
    const double x_rear_gps = x_gps_raw - cfg_.lr * (std::cos(yaw) - 1.0);
    const double y_rear_gps = y_gps_raw - cfg_.lr * std::sin(yaw);

    return update_gps_rear_axle(x_rear_gps, y_rear_gps);
}

bool EkfSlam::update_gps_rear_axle(double x_rear_gps, double y_rear_gps) {
    const std::size_t n = x_.size();
    const double innov0 = x_rear_gps - x_[0];
    const double innov1 = y_rear_gps - x_[1];

    // H selects [x, y] -> PHt = P[:, 0:2], HP = P[0:2, :]
    std::vector<double> PHt0(n), PHt1(n);
    for (std::size_t i = 0; i < n; ++i) {
        PHt0[i] = P_(i, 0);
        PHt1[i] = P_(i, 1);
    }

    Mat2 S;
    S.a00 = PHt0[0] + cfg_.r_gps_x;
    S.a01 = PHt1[0];
    S.a10 = PHt0[1];
    S.a11 = PHt1[1] + cfg_.r_gps_y;

    Mat2 S_inv;
    if (!S.invert(S_inv, 1e-12)) {
        return false;
    }

    if (cfg_.use_gps_gate) {
        const double d2 = innov0 * (S_inv.a00 * innov0 + S_inv.a01 * innov1) +
                          innov1 * (S_inv.a10 * innov0 + S_inv.a11 * innov1);
        if (d2 >= cfg_.mahalanobis_gate_gps) {
            return false;
        }
    }

    // K = PHt * S^{-1} (n x 2)
    std::vector<double> K0(n), K1(n);
    for (std::size_t i = 0; i < n; ++i) {
        K0[i] = PHt0[i] * S_inv.a00 + PHt1[i] * S_inv.a10;
        K1[i] = PHt0[i] * S_inv.a01 + PHt1[i] * S_inv.a11;
    }

    for (std::size_t i = 0; i < n; ++i) {
        x_[i] += K0[i] * innov0 + K1[i] * innov1;
    }
    x_[3] = normalize_angle(x_[3]);

    // Expanded O(N^2) Joseph form: P - K (HP) - (PH^T) K^T + K S K^T
    // Note HP = PHt^T because P is symmetric.
    std::vector<double> KS0(n), KS1(n);
    for (std::size_t i = 0; i < n; ++i) {
        KS0[i] = K0[i] * S.a00 + K1[i] * S.a10;
        KS1[i] = K0[i] * S.a01 + K1[i] * S.a11;
    }

    for (std::size_t r = 0; r < n; ++r) {
        const double k0r = K0[r], k1r = K1[r];
        const double p0r = PHt0[r], p1r = PHt1[r];
        const double ks0r = KS0[r], ks1r = KS1[r];
        double* row_r = P_.row_ptr(r);
        for (std::size_t c = r; c < n; ++c) {
            const double khp = k0r * PHt0[c] + k1r * PHt1[c];
            const double phtkt = p0r * K0[c] + p1r * K1[c];
            const double kskt = ks0r * K0[c] + ks1r * K1[c];
            const double val = row_r[c] - khp - phtkt + kskt;
            row_r[c] = val;
            P_(c, r) = val;
        }
    }
    return true;
}

bool EkfSlam::update_landmark(std::size_t slot, double z_range, double z_bearing) {
    if (slot >= landmark_colors_.size()) {
        return false;
    }
    const std::size_t n = x_.size();
    const std::size_t idx = landmark_state_index(slot);

    const double xr = x_[0];
    const double yr = x_[1];
    const double yaw = x_[3];
    const double lx = x_[idx];
    const double ly = x_[idx + 1];

    const double d_cam = cfg_.d_cam;
    const double xc = xr + d_cam * std::cos(yaw);
    const double yc = yr + d_cam * std::sin(yaw);
    const double dx = lx - xc;
    const double dy = ly - yc;
    const double q = std::max(dx * dx + dy * dy, 1e-12);
    const double r = std::sqrt(q);

    const double r_hat = r;
    const double b_hat = normalize_angle(std::atan2(dy, dx) - yaw);

    const double innov0 = z_range - r_hat;
    const double innov1 = normalize_angle(z_bearing - b_hat);

    const std::size_t idx_cols[5] = {0, 1, 3, idx, idx + 1};

    const double d_dx_dyaw = d_cam * std::sin(yaw);
    const double d_dy_dyaw = -d_cam * std::cos(yaw);
    const double dr_dyaw = (dx * d_dx_dyaw + dy * d_dy_dyaw) / r;
    const double db_dyaw = (dx * d_dy_dyaw - dy * d_dx_dyaw) / q - 1.0;

    // Sparse 2x5 measurement Jacobian over [x, y, yaw, lx, ly]
    const double H[2][5] = {
        {-dx / r, -dy / r, dr_dyaw, dx / r, dy / r},
        {dy / q, -dx / q, db_dyaw, -dy / q, dx / q}
    };

    // S = H * P_sub * H^T + R_landmark
    double HP_sub[2][5] = {{0.0}};
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 5; ++b) {
            double s = 0.0;
            for (int k = 0; k < 5; ++k) {
                s += H[a][k] * P_(idx_cols[k], idx_cols[b]);
            }
            HP_sub[a][b] = s;
        }
    }

    Mat2 S;
    S.a00 = cfg_.r_lm_range;
    S.a01 = 0.0;
    S.a10 = 0.0;
    S.a11 = cfg_.r_lm_bearing;
    for (int k = 0; k < 5; ++k) {
        S.a00 += HP_sub[0][k] * H[0][k];
        S.a01 += HP_sub[0][k] * H[1][k];
        S.a10 += HP_sub[1][k] * H[0][k];
        S.a11 += HP_sub[1][k] * H[1][k];
    }

    Mat2 S_reg = S;
    S_reg.a00 += 1e-6;
    S_reg.a11 += 1e-6;

    Mat2 S_reg_inv;
    if (!S_reg.invert(S_reg_inv, 1e-12)) {
        return false;
    }

    // PHt = P[:, idx_cols] * H^T  (n x 2)
    // HP  = H * P[idx_cols, :]    (2 x n)
    std::vector<double> PHt0(n), PHt1(n);
    std::vector<double> HP0(n), HP1(n);
    for (std::size_t row = 0; row < n; ++row) {
        double pht0 = 0.0, pht1 = 0.0;
        double hp0 = 0.0, hp1 = 0.0;
        for (int k = 0; k < 5; ++k) {
            const double p_rc = P_(row, idx_cols[k]);
            pht0 += p_rc * H[0][k];
            pht1 += p_rc * H[1][k];
            const double p_cr = P_(idx_cols[k], row);
            hp0 += H[0][k] * p_cr;
            hp1 += H[1][k] * p_cr;
        }
        PHt0[row] = pht0;
        PHt1[row] = pht1;
        HP0[row] = hp0;
        HP1[row] = hp1;
    }

    // K = PHt * S_reg^{-1} (n x 2)
    std::vector<double> K0(n), K1(n);
    for (std::size_t row = 0; row < n; ++row) {
        K0[row] = PHt0[row] * S_reg_inv.a00 + PHt1[row] * S_reg_inv.a10;
        K1[row] = PHt0[row] * S_reg_inv.a01 + PHt1[row] * S_reg_inv.a11;
    }

    for (std::size_t row = 0; row < n; ++row) {
        x_[row] += K0[row] * innov0 + K1[row] * innov1;
    }
    x_[3] = normalize_angle(x_[3]);

    // Expanded O(N^2) Joseph covariance update: P - K HP - PHt K^T + K S K^T
    std::vector<double> KS0(n), KS1(n);
    for (std::size_t row = 0; row < n; ++row) {
        KS0[row] = K0[row] * S.a00 + K1[row] * S.a10;
        KS1[row] = K0[row] * S.a01 + K1[row] * S.a11;
    }

    for (std::size_t row = 0; row < n; ++row) {
        const double k0r = K0[row], k1r = K1[row];
        const double p0r = PHt0[row], p1r = PHt1[row];
        const double ks0r = KS0[row], ks1r = KS1[row];
        double* row_r = P_.row_ptr(row);
        for (std::size_t col = row; col < n; ++col) {
            const double khp = k0r * HP0[col] + k1r * HP1[col];
            const double phtkt = p0r * K0[col] + p1r * K1[col];
            const double kskt = ks0r * K0[col] + ks1r * K1[col];
            const double val = row_r[col] - khp - phtkt + kskt;
            row_r[col] = val;
            P_(col, row) = val;
        }
    }
    return true;
}

void EkfSlam::add_new_landmark(double z_range, double z_bearing, ConeColor color) {
    const double xr = x_[0];
    const double yr = x_[1];
    const double yaw = x_[3];

    const double d_cam = cfg_.d_cam;
    const double phi = normalize_angle(yaw + z_bearing);
    const double xc = xr + d_cam * std::cos(yaw);
    const double yc = yr + d_cam * std::sin(yaw);
    const double lx = xc + z_range * std::cos(phi);
    const double ly = yc + z_range * std::sin(phi);

    // Same-color proximity guard (excludes orange start/finish gate cones)
    const std::size_t nb_landmarks = landmark_colors_.size();
    if (cfg_.use_proximity_redirect && color != ConeColor::Orange && nb_landmarks > 0) {
        double min_sc_dist = std::numeric_limits<double>::infinity();
        std::size_t min_sc_idx = nb_landmarks;
        for (std::size_t i = 0; i < nb_landmarks; ++i) {
            if (landmark_colors_[i] != color) {
                continue;
            }
            const std::size_t idx = landmark_state_index(i);
            const double dist = std::hypot(x_[idx] - lx, x_[idx + 1] - ly);
            if (dist < min_sc_dist) {
                min_sc_dist = dist;
                min_sc_idx = i;
            }
        }
        if (min_sc_idx < nb_landmarks && min_sc_dist < cfg_.min_cone_separation_same_color) {
            update_landmark(min_sc_idx, z_range, z_bearing);
            return;
        }
    }

    const std::size_t old_n = x_.size();
    x_.push_back(lx);
    x_.push_back(ly);

    // Gx (2x4) w.r.t. robot state [xr, yr, v, yaw] including camera lever-arm
    const double Gx[2][4] = {
        {1.0, 0.0, 0.0, -d_cam * std::sin(yaw) - z_range * std::sin(phi)},
        {0.0, 1.0, 0.0,  d_cam * std::cos(yaw) + z_range * std::cos(phi)}
    };

    // Gz (2x2) w.r.t. polar observation [r, b]
    const double Gz[2][2] = {
        {std::cos(phi), -z_range * std::sin(phi)},
        {std::sin(phi),  z_range * std::cos(phi)}
    };

    // P_xl = P[:, :4] * Gx^T  (old_n x 2)
    std::vector<double> Pxl0(old_n), Pxl1(old_n);
    for (std::size_t row = 0; row < old_n; ++row) {
        double s0 = 0.0, s1 = 0.0;
        for (std::size_t k = 0; k < kRobotDim; ++k) {
            const double p_rk = P_(row, k);
            s0 += p_rk * Gx[0][k];
            s1 += p_rk * Gx[1][k];
        }
        Pxl0[row] = s0;
        Pxl1[row] = s1;
    }

    // P_ll = Gx * P_rr * Gx^T + Gz * R_landmark * Gz^T
    double GxPrr[2][4] = {{0.0}};
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 4; ++b) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) {
                s += Gx[a][k] * P_(static_cast<std::size_t>(k), static_cast<std::size_t>(b));
            }
            GxPrr[a][b] = s;
        }
    }
    double P_ll[2][2] = {{0.0}};
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) {
                s += GxPrr[a][k] * Gx[b][k];
            }
            s += Gz[a][0] * cfg_.r_lm_range * Gz[b][0] + Gz[a][1] * cfg_.r_lm_bearing * Gz[b][1];
            P_ll[a][b] = s;
        }
    }

    P_.resize_preserve(old_n + 2, old_n + 2, 0.0);
    for (std::size_t row = 0; row < old_n; ++row) {
        P_(row, old_n) = Pxl0[row];
        P_(row, old_n + 1) = Pxl1[row];
        P_(old_n, row) = Pxl0[row];
        P_(old_n + 1, row) = Pxl1[row];
    }
    P_(old_n, old_n) = P_ll[0][0];
    P_(old_n, old_n + 1) = P_ll[0][1];
    P_(old_n + 1, old_n) = P_ll[1][0];
    P_(old_n + 1, old_n + 1) = P_ll[1][1];
    P_.symmetrize();

    landmark_colors_.push_back(color);
}

int EkfSlam::prune_close_landmarks() {
    const std::size_t nb_landmarks = landmark_colors_.size();
    if (nb_landmarks <= 1) {
        return 0;
    }

    std::vector<bool> to_remove(nb_landmarks, false);
    int removed_count = 0;

    for (std::size_t i = 0; i < nb_landmarks; ++i) {
        if (to_remove[i] || landmark_colors_[i] == ConeColor::Orange) {
            continue;
        }
        const std::size_t idx_i = landmark_state_index(i);
        for (std::size_t j = i + 1; j < nb_landmarks; ++j) {
            if (to_remove[j] || landmark_colors_[j] == ConeColor::Orange) {
                continue;
            }
            const std::size_t idx_j = landmark_state_index(j);
            const double dist = std::hypot(x_[idx_i] - x_[idx_j], x_[idx_i + 1] - x_[idx_j + 1]);
            const bool same_color = (landmark_colors_[i] == landmark_colors_[j]);
            const bool is_duplicate = (dist < cfg_.min_cone_separation_any) ||
                                      (same_color && dist < cfg_.min_cone_separation_same_color);
            if (is_duplicate) {
                // Retain the landmark with lower 2x2 position covariance trace
                const double var_i = P_(idx_i, idx_i) + P_(idx_i + 1, idx_i + 1);
                const double var_j = P_(idx_j, idx_j) + P_(idx_j + 1, idx_j + 1);
                if (var_i <= var_j) {
                    to_remove[j] = true;
                    ++removed_count;
                } else {
                    to_remove[i] = true;
                    ++removed_count;
                    break;
                }
            }
        }
    }

    if (removed_count == 0) {
        return 0;
    }

    std::vector<std::size_t> keep_indices;
    keep_indices.reserve(x_.size() - 2 * static_cast<std::size_t>(removed_count));
    for (std::size_t r = 0; r < kRobotDim; ++r) {
        keep_indices.push_back(r);
    }

    std::vector<ConeColor> next_colors;
    next_colors.reserve(nb_landmarks - static_cast<std::size_t>(removed_count));
    for (std::size_t k = 0; k < nb_landmarks; ++k) {
        if (!to_remove[k]) {
            const std::size_t idx = landmark_state_index(k);
            keep_indices.push_back(idx);
            keep_indices.push_back(idx + 1);
            next_colors.push_back(landmark_colors_[k]);
        }
    }

    const std::size_t new_n = keep_indices.size();
    std::vector<double> next_x(new_n);
    Matrix next_P(new_n, new_n, 0.0);
    for (std::size_t r = 0; r < new_n; ++r) {
        next_x[r] = x_[keep_indices[r]];
        for (std::size_t c = 0; c < new_n; ++c) {
            next_P(r, c) = P_(keep_indices[r], keep_indices[c]);
        }
    }

    x_.swap(next_x);
    P_ = std::move(next_P);
    P_.symmetrize();
    landmark_colors_.swap(next_colors);
    return removed_count;
}

StepStats EkfSlam::process_observations(const std::vector<ConeObservation>& observations) {
    StepStats stats;
    stats.num_observations = static_cast<int>(observations.size());
    if (observations.empty()) {
        return stats;
    }

    const std::vector<Landmark> current_lms = landmarks();
    const AssociationResult assoc = solve_data_association(
        robot_state(), P_, observations, current_lms, cfg_.assoc);

    const std::size_t lm_before = landmark_colors_.size();

    for (const auto& pair : assoc.pairs) {
        const auto& obs = observations[static_cast<std::size_t>(pair.first)];
        const int lm_slot = pair.second;
        if (lm_slot == -1) {
            const std::size_t n_prev = landmark_colors_.size();
            add_new_landmark(obs.range, obs.bearing, obs.color);
            if (landmark_colors_.size() > n_prev) {
                ++stats.num_new_landmarks;
            } else {
                ++stats.num_associated;
            }
        } else {
            if (update_landmark(static_cast<std::size_t>(lm_slot), obs.range, obs.bearing)) {
                ++stats.num_associated;
            }
        }
    }

    (void)lm_before;
    if (cfg_.use_covariance_pruning) {
        stats.num_pruned = prune_close_landmarks();
    }

    return stats;
}

RobotState EkfSlam::robot_state() const {
    return RobotState{x_[0], x_[1], x_[2], x_[3]};
}

Mat3 EkfSlam::pose_xyyaw_covariance() const {
    const std::size_t idxs[3] = {0, 1, 3};
    Mat3 cov;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            cov(r, c) = P_(idxs[r], idxs[c]);
        }
    }
    return cov;
}

std::vector<Landmark> EkfSlam::landmarks() const {
    std::vector<Landmark> out;
    out.reserve(landmark_colors_.size());
    for (std::size_t i = 0; i < landmark_colors_.size(); ++i) {
        const std::size_t idx = landmark_state_index(i);
        out.push_back(Landmark{static_cast<int>(i), x_[idx], x_[idx + 1], landmark_colors_[i]});
    }
    return out;
}

RobotState propagate_dead_reckoning(const RobotState& prev, const ImuMeasurement& imu,
                                    double stationary_v_thresh,
                                    double stationary_yaw_rate_thresh) {
    const double dt = (imu.dt > 0.0) ? imu.dt : 0.001;
    double v = prev.v;
    double yaw_rate = imu.yaw_rate;
    double a = imu.accel_x - imu.grav_x;

    if (std::abs(v) < stationary_v_thresh && std::abs(yaw_rate) < stationary_yaw_rate_thresh) {
        yaw_rate = 0.0;
        v = 0.0;
        if (a < 0.0) {
            a = 0.0;
        }
    }

    const double yaw_pred = normalize_angle(prev.yaw + yaw_rate * dt);
    const double yaw_mid = normalize_angle(prev.yaw + 0.5 * yaw_rate * dt);
    return RobotState{
        prev.x + v * std::cos(yaw_mid) * dt,
        prev.y + v * std::sin(yaw_mid) * dt,
        std::max(0.0, v + a * dt),
        yaw_pred
    };
}

}  // namespace fs_slam
