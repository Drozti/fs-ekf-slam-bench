#include "fs_slam/ekf_slam.hpp"

#include <algorithm>
#include <cmath>

namespace fs_slam {

Pose2D propagate_dead_reckoning(const Pose2D& prev, const ControlInput& u) {
    const double half_dtheta = 0.5 * u.omega * u.dt;
    const double mid_theta = prev.theta + half_dtheta;
    Pose2D next;
    next.x = prev.x + u.v * u.dt * std::cos(mid_theta);
    next.y = prev.y + u.v * u.dt * std::sin(mid_theta);
    next.theta = wrap_angle(prev.theta + u.omega * u.dt);
    return next;
}

EkfSlam::EkfSlam(const EkfConfig& cfg) : cfg_(cfg) {
    reset();
}

void EkfSlam::reset(const Pose2D& initial_pose) {
    x_ = {initial_pose.x, initial_pose.y, wrap_angle(initial_pose.theta)};
    P_ = Matrix(3, 3, 0.0);
    P_(0, 0) = 1e-4;
    P_(1, 1) = 1e-4;
    P_(2, 2) = 1e-5;
    landmark_colors_.clear();
    tentative_.clear();
    step_counter_ = 0;
}

Pose2D EkfSlam::pose() const {
    return Pose2D{x_[0], x_[1], x_[2]};
}

Mat3 EkfSlam::pose_covariance() const {
    Mat3 cov;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            cov(r, c) = P_(r, c);
        }
    }
    return cov;
}

std::vector<Landmark> EkfSlam::landmarks() const {
    std::vector<Landmark> out;
    out.reserve(landmark_colors_.size());
    for (std::size_t i = 0; i < landmark_colors_.size(); ++i) {
        out.push_back(Landmark{
            static_cast<int>(i),
            x_[3 + 2 * i],
            x_[3 + 2 * i + 1],
            landmark_colors_[i]
        });
    }
    return out;
}

void EkfSlam::predict(const ControlInput& u) {
    const double theta = x_[2];
    const double half_dtheta = 0.5 * u.omega * u.dt;
    const double mid_theta = theta + half_dtheta;
    const double c = std::cos(mid_theta);
    const double s = std::sin(mid_theta);

    // Midpoint RK2 kinematic state transition
    x_[0] += u.v * u.dt * c;
    x_[1] += u.v * u.dt * s;
    x_[2] = wrap_angle(theta + u.omega * u.dt);

    // Robot motion Jacobian Gx (3x3)
    Mat3 Gx = Mat3::identity();
    Gx(0, 2) = -u.v * u.dt * s;
    Gx(1, 2) = u.v * u.dt * c;

    // Control Jacobian Gu (3x2) -> Q_u = Gu * diag(sigma_v^2, sigma_w^2) * Gu^T
    const double gu00 = u.dt * c;
    const double gu01 = -0.5 * u.v * u.dt * u.dt * s;
    const double gu10 = u.dt * s;
    const double gu11 = 0.5 * u.v * u.dt * u.dt * c;
    const double gu20 = 0.0;
    const double gu21 = u.dt;

    const double sv2 = cfg_.sigma_v * cfg_.sigma_v;
    const double sw2 = cfg_.sigma_omega * cfg_.sigma_omega;

    // Sparse covariance update:
    // 1) P_rr <- Gx * P_rr * Gx^T + Q_u
    double prr[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c_idx = 0; c_idx < 3; ++c_idx) {
            prr[r][c_idx] = P_(r, c_idx);
        }
    }
    double gp[3][3] = {};
    for (int r = 0; r < 3; ++r) {
        for (int c_idx = 0; c_idx < 3; ++c_idx) {
            gp[r][c_idx] = Gx(r, 0) * prr[0][c_idx] + Gx(r, 1) * prr[1][c_idx] + Gx(r, 2) * prr[2][c_idx];
        }
    }
    const double gu[3][2] = {{gu00, gu01}, {gu10, gu11}, {gu20, gu21}};
    for (int r = 0; r < 3; ++r) {
        for (int c_idx = 0; c_idx < 3; ++c_idx) {
            const double val = gp[r][0] * Gx(c_idx, 0) + gp[r][1] * Gx(c_idx, 1) + gp[r][2] * Gx(c_idx, 2)
                               + gu[r][0] * sv2 * gu[c_idx][0] + gu[r][1] * sw2 * gu[c_idx][1];
            P_(r, c_idx) = val;
        }
    }

    // 2) Cross-covariance blocks: P_rm <- Gx * P_rm, P_mr <- P_rm^T (O(N) work)
    const std::size_t dim = x_.size();
    for (std::size_t j = 3; j < dim; ++j) {
        const double p0 = P_(0, j);
        const double p1 = P_(1, j);
        const double p2 = P_(2, j);
        const double n0 = p0 + Gx(0, 2) * p2;
        const double n1 = p1 + Gx(1, 2) * p2;
        const double n2 = p2;
        P_(0, j) = n0;
        P_(1, j) = n1;
        P_(2, j) = n2;
        P_(j, 0) = n0;
        P_(j, 1) = n1;
        P_(j, 2) = n2;
    }
}

bool EkfSlam::associate_observation(const ConeObservation& obs,
                                    int& best_idx,
                                    double& best_maha2,
                                    double& min_euclid) const {
    best_idx = -1;
    best_maha2 = 1e18;
    double second_maha2 = 1e18;
    min_euclid = 1e18;

    const double px = x_[0];
    const double py = x_[1];
    const double th = x_[2];
    const double obs_gx = px + obs.range * std::cos(th + obs.bearing);
    const double obs_gy = py + obs.range * std::sin(th + obs.bearing);

    const double r00 = cfg_.sigma_range * cfg_.sigma_range;
    const double r11 = cfg_.sigma_bearing * cfg_.sigma_bearing;

    const std::size_t n_lm = landmark_colors_.size();
    for (std::size_t i = 0; i < n_lm; ++i) {
        const std::size_t idx = 3 + 2 * i;
        const double mx = x_[idx];
        const double my = x_[idx + 1];

        const double euclid = std::hypot(mx - obs_gx, my - obs_gy);
        if (euclid < min_euclid) {
            min_euclid = euclid;
        }

        if (cfg_.use_color_gating &&
            obs.color != ConeColor::Unknown &&
            landmark_colors_[i] != ConeColor::Unknown &&
            obs.color != landmark_colors_[i]) {
            continue;
        }

        const double dx = mx - px;
        const double dy = my - py;
        const double q = dx * dx + dy * dy;
        if (q < 1e-8) {
            continue;
        }
        const double sq = std::sqrt(q);
        const double pred_r = sq;
        const double pred_b = wrap_angle(std::atan2(dy, dx) - th);

        const double nu0 = obs.range - pred_r;
        const double nu1 = wrap_angle(obs.bearing - pred_b);

        // Sparse Jacobian blocks Hr (2x3) and Hm (2x2)
        const double hr00 = -dx / sq, hr01 = -dy / sq, hr02 = 0.0;
        const double hr10 = dy / q,   hr11 = -dx / q,  hr12 = -1.0;
        const double hm00 = dx / sq,  hm01 = dy / sq;
        const double hm10 = -dy / q,  hm11 = dx / q;

        // Compute S = H * P * H^T + R in O(1) using 5 active state indices
        const std::size_t ids[5] = {0, 1, 2, idx, idx + 1};
        const double h0[5] = {hr00, hr01, hr02, hm00, hm01};
        const double h1[5] = {hr10, hr11, hr12, hm10, hm11};

        double ph0[5] = {};
        double ph1[5] = {};
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                const double pab = P_(ids[a], ids[b]);
                ph0[a] += pab * h0[b];
                ph1[a] += pab * h1[b];
            }
        }
        Mat2 S;
        S.a00 = r00;
        S.a01 = 0.0;
        S.a10 = 0.0;
        S.a11 = r11;
        for (int a = 0; a < 5; ++a) {
            S.a00 += h0[a] * ph0[a];
            S.a01 += h0[a] * ph1[a];
            S.a10 += h1[a] * ph0[a];
            S.a11 += h1[a] * ph1[a];
        }

        Mat2 S_inv;
        if (!S.invert(S_inv, 1e-12)) {
            continue;
        }
        const double maha2 = nu0 * (S_inv.a00 * nu0 + S_inv.a01 * nu1)
                           + nu1 * (S_inv.a10 * nu0 + S_inv.a11 * nu1);

        if (maha2 < best_maha2) {
            second_maha2 = best_maha2;
            best_maha2 = maha2;
            best_idx = static_cast<int>(i);
        } else if (maha2 < second_maha2) {
            second_maha2 = maha2;
        }
    }

    if (best_idx >= 0 && best_maha2 <= cfg_.gate_match_chi2) {
        // Reject highly ambiguous associations if two landmarks are nearly tied
        if (second_maha2 < cfg_.gate_match_chi2 && (second_maha2 - best_maha2) < 1.0 && best_maha2 > 1.5) {
            return false;
        }
        return true;
    }
    return false;
}

void EkfSlam::update_landmark(int lm_idx, const ConeObservation& obs) {
    const std::size_t idx = 3 + 2 * static_cast<std::size_t>(lm_idx);
    const std::size_t dim = x_.size();

    const double dx = x_[idx] - x_[0];
    const double dy = x_[idx + 1] - x_[1];
    const double q = dx * dx + dy * dy;
    if (q < 1e-8) {
        return;
    }
    const double sq = std::sqrt(q);

    const double nu0 = obs.range - sq;
    const double nu1 = wrap_angle(obs.bearing - wrap_angle(std::atan2(dy, dx) - x_[2]));

    const std::size_t ids[5] = {0, 1, 2, idx, idx + 1};
    const double h0[5] = {-dx / sq, -dy / sq, 0.0, dx / sq, dy / sq};
    const double h1[5] = {dy / q, -dx / q, -1.0, -dy / q, dx / q};

    // A = P * H^T (dim x 2), computed in O(dim)
    std::vector<double> a0(dim, 0.0);
    std::vector<double> a1(dim, 0.0);
    for (std::size_t r = 0; r < dim; ++r) {
        double s0 = 0.0;
        double s1 = 0.0;
        for (int k = 0; k < 5; ++k) {
            const double p_rk = P_(r, ids[k]);
            s0 += p_rk * h0[k];
            s1 += p_rk * h1[k];
        }
        a0[r] = s0;
        a1[r] = s1;
    }

    // Innovation covariance S = H * A + R (2x2)
    Mat2 S;
    S.a00 = cfg_.sigma_range * cfg_.sigma_range;
    S.a01 = 0.0;
    S.a10 = 0.0;
    S.a11 = cfg_.sigma_bearing * cfg_.sigma_bearing;
    for (int k = 0; k < 5; ++k) {
        S.a00 += h0[k] * a0[ids[k]];
        S.a01 += h0[k] * a1[ids[k]];
        S.a10 += h1[k] * a0[ids[k]];
        S.a11 += h1[k] * a1[ids[k]];
    }

    Mat2 S_inv;
    if (!S.invert(S_inv, 1e-12)) {
        return;
    }

    // Kalman gain K = A * S^-1 (dim x 2)
    std::vector<double> k0(dim, 0.0);
    std::vector<double> k1(dim, 0.0);
    for (std::size_t r = 0; r < dim; ++r) {
        k0[r] = a0[r] * S_inv.a00 + a1[r] * S_inv.a10;
        k1[r] = a0[r] * S_inv.a01 + a1[r] * S_inv.a11;
    }

    // State update
    for (std::size_t r = 0; r < dim; ++r) {
        x_[r] += k0[r] * nu0 + k1[r] * nu1;
    }
    x_[2] = wrap_angle(x_[2]);

    // Exact Joseph-form covariance update in O(dim^2):
    // P <- P - K * A^T - A * K^T + K * S * K^T
    for (std::size_t r = 0; r < dim; ++r) {
        const double ks0 = k0[r] * S.a00 + k1[r] * S.a10;
        const double ks1 = k0[r] * S.a01 + k1[r] * S.a11;
        for (std::size_t c = r; c < dim; ++c) {
            const double delta = -(k0[r] * a0[c] + k1[r] * a1[c])
                                 -(a0[r] * k0[c] + a1[r] * k1[c])
                                 + (ks0 * k0[c] + ks1 * k1[c]);
            const double val = P_(r, c) + delta;
            P_(r, c) = val;
            P_(c, r) = val;
        }
    }
}

void EkfSlam::augment_landmark(const ConeObservation& obs) {
    if (landmark_colors_.size() >= cfg_.max_landmarks) {
        return;
    }
    const std::size_t old_dim = x_.size();
    const std::size_t new_dim = old_dim + 2;

    const double phi = x_[2] + obs.bearing;
    const double c = std::cos(phi);
    const double s = std::sin(phi);
    const double mx = x_[0] + obs.range * c;
    const double my = x_[1] + obs.range * s;

    x_.push_back(mx);
    x_.push_back(my);
    landmark_colors_.push_back(obs.color);

    // Inverse observation Jacobians:
    // G_x = d(m)/d(pose) (2x3), G_z = d(m)/d(obs) (2x2)
    const double gx[2][3] = {
        {1.0, 0.0, -obs.range * s},
        {0.0, 1.0,  obs.range * c}
    };
    const double gz[2][2] = {
        {c, -obs.range * s},
        {s,  obs.range * c}
    };
    const double sr2 = cfg_.sigma_range * cfg_.sigma_range;
    const double sb2 = cfg_.sigma_bearing * cfg_.sigma_bearing;

    P_.resize_preserve(new_dim, new_dim, 0.0);

    // P_mm = G_x * P_rr * G_x^T + G_z * R * G_z^T
    double gx_prr[2][3] = {};
    for (int r = 0; r < 2; ++r) {
        for (int k = 0; k < 3; ++k) {
            gx_prr[r][k] = gx[r][0] * P_(0, k) + gx[r][1] * P_(1, k) + gx[r][2] * P_(2, k);
        }
    }
    for (int r = 0; r < 2; ++r) {
        for (int c_idx = 0; c_idx < 2; ++c_idx) {
            const double val = gx_prr[r][0] * gx[c_idx][0]
                             + gx_prr[r][1] * gx[c_idx][1]
                             + gx_prr[r][2] * gx[c_idx][2]
                             + gz[r][0] * sr2 * gz[c_idx][0]
                             + gz[r][1] * sb2 * gz[c_idx][1];
            P_(old_dim + r, old_dim + c_idx) = val;
        }
    }

    // Cross-covariance with all existing states: P_m_all = G_x * P_r_all
    for (std::size_t col = 0; col < old_dim; ++col) {
        const double p0 = P_(0, col);
        const double p1 = P_(1, col);
        const double p2 = P_(2, col);
        const double v0 = gx[0][0] * p0 + gx[0][1] * p1 + gx[0][2] * p2;
        const double v1 = gx[1][0] * p0 + gx[1][1] * p1 + gx[1][2] * p2;
        P_(old_dim, col) = v0;
        P_(old_dim + 1, col) = v1;
        P_(col, old_dim) = v0;
        P_(col, old_dim + 1) = v1;
    }
}

void EkfSlam::handle_tentative(const ConeObservation& obs, int& new_landmarks_added) {
    const double phi = x_[2] + obs.bearing;
    const double gx = x_[0] + obs.range * std::cos(phi);
    const double gy = x_[1] + obs.range * std::sin(phi);

    for (auto it = tentative_.begin(); it != tentative_.end(); ++it) {
        if (cfg_.use_color_gating &&
            obs.color != ConeColor::Unknown &&
            it->color != ConeColor::Unknown &&
            obs.color != it->color) {
            continue;
        }
        const double d = std::hypot(gx - it->x, gy - it->y);
        if (d <= cfg_.confirm_radius) {
            it->hits += 1;
            it->x = 0.5 * (it->x + gx);
            it->y = 0.5 * (it->y + gy);
            it->last_seen_step = step_counter_;
            if (it->hits >= cfg_.confirm_hits) {
                augment_landmark(obs);
                tentative_.erase(it);
                new_landmarks_added += 1;
            }
            return;
        }
    }

    if (cfg_.confirm_hits <= 1) {
        augment_landmark(obs);
        new_landmarks_added += 1;
    } else {
        tentative_.push_back(TentativeLandmark{gx, gy, obs.color, 1, step_counter_});
    }
}

StepStats EkfSlam::update(const std::vector<ConeObservation>& observations) {
    step_counter_ += 1;
    StepStats stats;
    stats.num_observations = static_cast<int>(observations.size());

    for (const auto& obs : observations) {
        int best_idx = -1;
        double best_maha2 = 1e18;
        double min_euclid = 1e18;
        const bool matched = associate_observation(obs, best_idx, best_maha2, min_euclid);

        if (matched && best_idx >= 0) {
            update_landmark(best_idx, obs);
            stats.num_associated += 1;
        } else if (best_maha2 > cfg_.gate_new_chi2 && min_euclid > cfg_.min_new_landmark_dist) {
            handle_tentative(obs, stats.num_new_landmarks);
        } else {
            stats.num_rejected_clutter += 1;
        }
    }

    // Prune stale unconfirmed tentative candidates (clutter rejection).
    tentative_.erase(
        std::remove_if(tentative_.begin(), tentative_.end(),
                       [&](const TentativeLandmark& t) {
                           return (step_counter_ - t.last_seen_step) > cfg_.max_tentative_age;
                       }),
        tentative_.end());

    return stats;
}

}  // namespace fs_slam
