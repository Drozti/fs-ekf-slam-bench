#include "fs_slam/circuit.hpp"
#include "fs_slam/ekf_slam.hpp"
#include "fs_slam/jcbb.hpp"
#include "fs_slam/metrics.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace fs_slam;

int g_failures = 0;

void expect_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void expect_near(double a, double b, double tol, const std::string& msg) {
    if (std::abs(a - b) > tol) {
        std::cerr << "[FAIL] " << msg << " (got " << a << ", expected " << b
                  << ", diff " << std::abs(a - b) << " > " << tol << ")\n";
        ++g_failures;
    }
}

void test_angle_and_quaternion() {
    expect_near(normalize_angle(0.0), 0.0, 1e-12, "normalize_angle(0)");
    expect_near(normalize_angle(kPi), -kPi, 1e-12, "normalize_angle(+pi) -> -pi");
    expect_near(normalize_angle(-kPi), -kPi, 1e-12, "normalize_angle(-pi) -> -pi");
    expect_near(normalize_angle(3.0 * kPi), -kPi, 1e-12, "normalize_angle(3*pi)");
    expect_near(normalize_angle(-2.5 * kPi), -0.5 * kPi, 1e-12, "normalize_angle(-2.5*pi)");

    const double yaw_true = 0.73;
    Quaternion q{0.0, 0.0, std::sin(0.5 * yaw_true), std::cos(0.5 * yaw_true)};
    expect_near(quaternion_to_yaw(q), yaw_true, 1e-12, "quaternion_to_yaw pure yaw");
    expect_near(gravity_x_from_quaternion(q), 0.0, 1e-12, "gravity_x zero pitch");

    const double pitch = 0.1;
    Quaternion qp{0.0, std::sin(0.5 * pitch), 0.0, std::cos(0.5 * pitch)};
    expect_near(gravity_x_from_quaternion(qp, 9.81), 9.81 * std::sin(pitch), 1e-12, "gravity_x pitch");
}

void test_stationary_clamp_and_block_predict() {
    EkfConfig cfg;
    EkfSlam ekf(cfg);
    ekf.reset(RobotState{1.0, 2.0, 0.002, 0.5});
    // Stationary clamp triggers: |v| < 0.004, |w| < 0.04, negative accel clamped to 0
    ekf.predict(ImuMeasurement{-1.5, 0.02, 0.5, 0.0, 0.05});
    const RobotState st = ekf.robot_state();
    expect_near(st.x, 1.0, 1e-12, "stationary clamp x");
    expect_near(st.y, 2.0, 1e-12, "stationary clamp y");
    expect_near(st.v, 0.0, 1e-12, "stationary clamp v");
    expect_near(st.yaw, 0.5, 1e-12, "stationary clamp yaw");

    // Verify O(N) block-sparse predict matches dense F * P * F^T + Q with landmarks present
    ekf.reset(RobotState{0.5, -0.3, 6.0, 0.4});
    ekf.add_new_landmark(5.0, 0.3, ConeColor::Blue);
    ekf.add_new_landmark(7.5, -0.4, ConeColor::Yellow);

    const Matrix P_before = ekf.covariance();
    const RobotState r_before = ekf.robot_state();
    const ImuMeasurement imu{1.2, 0.25, 0.41, 0.0, 0.05};
    ekf.predict(imu);

    const std::size_t n = P_before.rows();
    Matrix F(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        F(i, i) = 1.0;
    }
    const double yaw_mid = normalize_angle(r_before.yaw + 0.5 * imu.yaw_rate * imu.dt);
    F(0, 2) = std::cos(yaw_mid) * imu.dt;
    F(0, 3) = -r_before.v * std::sin(yaw_mid) * imu.dt;
    F(1, 2) = std::sin(yaw_mid) * imu.dt;
    F(1, 3) = r_before.v * std::cos(yaw_mid) * imu.dt;

    // Dense F * P_before * F^T + Q
    Matrix FP(n, n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            double s = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                s += F(r, k) * P_before(k, c);
            }
            FP(r, c) = s;
        }
    }
    Matrix P_dense(n, n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            double s = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                s += FP(r, k) * F(c, k);
            }
            P_dense(r, c) = s;
        }
    }
    P_dense(0, 0) += cfg.q_x * imu.dt;
    P_dense(1, 1) += cfg.q_y * imu.dt;
    P_dense(2, 2) += cfg.q_v * imu.dt;
    P_dense(3, 3) += cfg.q_yaw * imu.dt;
    P_dense.symmetrize();

    double max_diff = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            max_diff = std::max(max_diff, std::abs(ekf.covariance()(r, c) - P_dense(r, c)));
        }
    }
    expect_near(max_diff, 0.0, 1e-12, "O(N) block predict matches dense FPF^T + Q");
}

void test_lever_arm_jacobians_finite_diff() {
    const double d_cam = 0.71;
    const double xr = 2.3, yr = -1.4, yaw = 0.62;
    const double lx = 7.8, ly = 3.1;
    const double eps = 1e-6;

    auto h = [&](double x, double y, double th, double mx, double my) -> Vec2 {
        const double xc = x + d_cam * std::cos(th);
        const double yc = y + d_cam * std::sin(th);
        const double dx = mx - xc;
        const double dy = my - yc;
        return Vec2{std::hypot(dx, dy), normalize_angle(std::atan2(dy, dx) - th)};
    };

    const double xc = xr + d_cam * std::cos(yaw);
    const double yc = yr + d_cam * std::sin(yaw);
    const double dx = lx - xc;
    const double dy = ly - yc;
    const double q = dx * dx + dy * dy;
    const double r = std::sqrt(q);
    const double d_dx_dyaw = d_cam * std::sin(yaw);
    const double d_dy_dyaw = -d_cam * std::cos(yaw);
    const double dr_dyaw = (dx * d_dx_dyaw + dy * d_dy_dyaw) / r;
    const double db_dyaw = (dx * d_dy_dyaw - dy * d_dx_dyaw) / q - 1.0;

    const Vec2 hp_yaw = h(xr, yr, yaw + eps, lx, ly);
    const Vec2 hm_yaw = h(xr, yr, yaw - eps, lx, ly);
    expect_near(dr_dyaw, (hp_yaw.x - hm_yaw.x) / (2.0 * eps), 1e-6, "dr_dyaw finite diff");
    expect_near(db_dyaw, normalize_angle(hp_yaw.y - hm_yaw.y) / (2.0 * eps), 1e-6, "db_dyaw finite diff");

    // Augmentation Jacobian Gx / Gz finite diff
    const double z_r = 6.2, z_b = -0.35;
    auto g = [&](double x, double y, double th, double rr, double bb) -> Vec2 {
        const double phi = normalize_angle(th + bb);
        return Vec2{
            x + d_cam * std::cos(th) + rr * std::cos(phi),
            y + d_cam * std::sin(th) + rr * std::sin(phi)
        };
    };
    const double phi = normalize_angle(yaw + z_b);
    const double gx_03 = -d_cam * std::sin(yaw) - z_r * std::sin(phi);
    const double gx_13 = d_cam * std::cos(yaw) + z_r * std::cos(phi);
    const Vec2 gp = g(xr, yr, yaw + eps, z_r, z_b);
    const Vec2 gm = g(xr, yr, yaw - eps, z_r, z_b);
    expect_near(gx_03, (gp.x - gm.x) / (2.0 * eps), 1e-6, "Gx(0,3) finite diff");
    expect_near(gx_13, (gp.y - gm.y) / (2.0 * eps), 1e-6, "Gx(1,3) finite diff");
}

void test_gps_lever_arm_and_gating() {
    EkfConfig cfg;
    cfg.use_gps_gate = true;
    cfg.mahalanobis_gate_gps = 4.605;
    EkfSlam ekf(cfg);
    ekf.reset(RobotState{0.0, 0.0, 5.0, 0.0}, 45.0, 5.0);
    ekf.predict(ImuMeasurement{0.0, 0.5, 0.025, 0.0, 0.05});

    // Exact lever-arm round-trip at yaw = 1.1 rad, rear axle at (10, -4)
    ekf.reset(RobotState{10.0, -4.0, 5.0, 1.1}, 45.0, 5.0);
    const double lat0_rad = 45.0 * kPi / 180.0;
    const double lon0_rad = 5.0 * kPi / 180.0;
    const double x_gps_raw = 10.0 + cfg.lr * (std::cos(1.1) - 1.0);
    const double y_gps_raw = -4.0 + cfg.lr * std::sin(1.1);
    const double lat_deg = (lat0_rad + y_gps_raw / cfg.r_earth) * 180.0 / kPi;
    const double lon_deg = (lon0_rad + x_gps_raw / (std::cos(lat0_rad) * cfg.r_earth)) * 180.0 / kPi;

    expect_true(ekf.update_gps_latlon(lat_deg, lon_deg), "zero-innovation GNSS accepted");
    expect_near(ekf.robot_state().x, 10.0, 1e-9, "zero-innovation GNSS leaves x exact");
    expect_near(ekf.robot_state().y, -4.0, 1e-9, "zero-innovation GNSS leaves y exact");

    // Huge 50 m multipath outlier must be rejected by 4.605 gate
    const double lat_out = (lat0_rad + (y_gps_raw + 50.0) / cfg.r_earth) * 180.0 / kPi;
    expect_true(!ekf.update_gps_latlon(lat_out, lon_deg), "50 m GNSS outlier rejected by chi2=4.605 gate");
    expect_true(ekf.covariance().is_psd(), "covariance stays PSD after GPS update");
}

void test_jcbb_mutual_exclusion_and_depth_overflow() {
    // Setup 2 closely spaced Blue cones and 1 Yellow cone
    RobotState st{0.0, 0.0, 5.0, 0.0};
    Matrix P(10, 10, 0.0);
    for (std::size_t i = 0; i < 10; ++i) P(i, i) = 0.01;
    P(3, 3) = 0.002;

    std::vector<Landmark> lms = {
        {0, 6.0, 0.40, ConeColor::Blue},
        {1, 6.0, -0.40, ConeColor::Blue},
        {2, 6.0, 0.40, ConeColor::Yellow}
    };

    // Camera is at (0.71, 0):
    // Cone 0 relative to camera: (5.29, +0.40) -> r=5.3051, b=+0.07547
    // Cone 1 relative to camera: (5.29, -0.40) -> r=5.3051, b=-0.07547
    // Place two Blue observations: obs 0 at b=+0.05 (closer to lm 0), obs 1 at b=+0.02 (also closer to lm 0, but compatible with lm 1!)
    std::vector<ConeObservation> obs = {
        {5.30, 0.055, ConeColor::Blue, -1},
        {5.30, 0.005, ConeColor::Blue, -1},
        {5.30, 0.075, ConeColor::Yellow, -1}
    };

    AssocConfig cfg_nn;
    cfg_nn.mode = AssociationMode::NearestNeighbor;
    const AssociationResult res_nn = solve_data_association(st, P, obs, lms, cfg_nn);
    // NN maps both obs 0 and obs 1 to lm 0 (duplicate match!)
    int nn_lm0_hits = 0;
    for (const auto& p : res_nn.pairs) {
        if (p.second == 0) ++nn_lm0_hits;
    }
    expect_true(nn_lm0_hits == 2, "NN double-assigns both blue obs to landmark 0");

    AssocConfig cfg_jcbb;
    cfg_jcbb.mode = AssociationMode::HybridJcbb;
    const AssociationResult res_jcbb = solve_data_association(st, P, obs, lms, cfg_jcbb);
    // JCBB enforces strict 1-to-1 mutual exclusion: matches obs 0 -> lm 0, obs 1 -> lm 1, obs 2 -> lm 2 (trivial)
    int matched_0 = -1, matched_1 = -1, matched_2 = -1;
    for (const auto& p : res_jcbb.pairs) {
        if (p.first == 0) matched_0 = p.second;
        if (p.first == 1) matched_1 = p.second;
        if (p.first == 2) matched_2 = p.second;
    }
    expect_true(matched_0 == 0, "JCBB assigns obs 0 -> lm 0");
    expect_true(matched_1 == 1, "JCBB assigns obs 1 -> lm 1 under mutual exclusion");
    expect_true(matched_2 == 2, "JCBB color-gates yellow obs 2 -> lm 2 (trivial)");
    expect_true(res_jcbb.trivial_matches == 1, "JCBB counts 1 trivial match");

    // Depth > 8 overflow test: 10 ambiguous blue cones in a tight cluster
    const std::size_t M = 10;
    Matrix P_big(4 + 2 * M, 4 + 2 * M, 0.0);
    for (std::size_t i = 0; i < P_big.rows(); ++i) P_big(i, i) = 0.01;
    std::vector<Landmark> lms_big;
    std::vector<ConeObservation> obs_big;
    for (std::size_t i = 0; i < M; ++i) {
        const double ly = -2.25 + 0.50 * static_cast<double>(i);
        lms_big.push_back(Landmark{static_cast<int>(i), 8.0, ly, ConeColor::Blue});
        const double dx = 8.0 - 0.71;
        obs_big.push_back(ConeObservation{std::hypot(dx, ly), std::atan2(ly, dx) + 0.01, ConeColor::Blue, -1});
    }
    const AssociationResult res_overflow = solve_data_association(st, P_big, obs_big, lms_big, cfg_jcbb);
    std::vector<int> lm_counts(M, 0);
    int total_matched = 0;
    for (const auto& p : res_overflow.pairs) {
        if (p.second >= 0) {
            ++lm_counts[static_cast<std::size_t>(p.second)];
            ++total_matched;
        }
    }
    expect_true(total_matched == static_cast<int>(M), "JCBB depth-8 + greedy overflow matches all 10 cones");
    expect_true(res_overflow.greedy_overflow_matches >= 2, "JCBB triggers greedy overflow beyond depth 8");
    for (std::size_t i = 0; i < M; ++i) {
        expect_true(lm_counts[i] == 1, "Strict 1-to-1 mutual exclusion preserved across JCBB + greedy overflow");
    }
}

void test_covariance_trace_pruning_and_orange_exclusion() {
    EkfConfig cfg;
    cfg.use_proximity_redirect = false;
    cfg.use_covariance_pruning = true;
    EkfSlam ekf(cfg);
    ekf.reset(RobotState{0.0, 0.0, 0.0, 0.0});

    // Add 2 Orange start/finish gate cones 0.50 m apart (< 0.8 m) -> must NOT be pruned
    ekf.add_new_landmark(4.0, 0.0, ConeColor::Orange);
    ekf.add_new_landmark(4.5, 0.0, ConeColor::Orange);

    // Add 2 Blue cones 1.0 m apart (< 1.3 m same-color threshold)
    ekf.add_new_landmark(6.0, 0.2, ConeColor::Blue);  // slot 2
    ekf.add_new_landmark(7.0, 0.2, ConeColor::Blue);  // slot 3
    // Repeatedly observe slot 3 so its covariance trace is strictly smaller than slot 2
    for (int k = 0; k < 5; ++k) {
        ekf.update_landmark(3, 7.0, 0.2);
    }
    const double x_keep = ekf.landmarks()[3].x;

    // Add a Yellow cone 0.5 m from a Blue cone (< 0.8 m any-color threshold)
    ekf.add_new_landmark(10.0, 0.0, ConeColor::Blue);   // slot 4
    ekf.add_new_landmark(10.5, 0.0, ConeColor::Yellow); // slot 5
    for (int k = 0; k < 5; ++k) {
        ekf.update_landmark(4, 10.0, 0.0);
    }

    const int pruned = ekf.prune_close_landmarks();
    expect_true(pruned == 2, "pruned exactly 2 duplicates (1 same-color <1.3m, 1 any-color <0.8m)");
    const auto lms = ekf.landmarks();
    expect_true(lms.size() == 4, "4 landmarks remain (2 orange + 1 blue + 1 blue)");
    expect_true(lms[0].color == ConeColor::Orange && lms[1].color == ConeColor::Orange,
                "Orange start/finish gate cones excluded from pruning");
    expect_near(lms[2].x, x_keep, 1e-6, "Lower covariance-trace Blue cone retained");
    expect_true(ekf.covariance().is_psd(), "Covariance remains PSD after pruning");
}

void test_end_to_end_circuit_convergence() {
    SimConfig sim;
    sim.seed = 42;
    const SyntheticDataset ds = generate_fs_circuit_dataset(sim);

    EkfConfig cfg;
    cfg.assoc.mode = AssociationMode::HybridJcbb;
    cfg.use_proximity_redirect = true;
    cfg.use_covariance_pruning = true;
    EkfSlam ekf(cfg);
    ekf.reset(ds.initial_state, ds.lat0_deg, ds.lon0_deg);

    RobotState dr = ds.initial_state;
    double sq_ekf = 0.0, sq_dr = 0.0;
    for (const auto& step : ds.steps) {
        dr = propagate_dead_reckoning(dr, step.noisy_imu);
        ekf.predict(step.noisy_imu);
        ekf.update_yaw_only(step.noisy_imu.yaw);
        if (step.gps.valid) {
            ekf.update_gps_latlon(step.gps.lat_deg, step.gps.lon_deg);
        }
        ekf.process_observations(step.observations);

        const RobotState est = ekf.robot_state();
        sq_ekf += std::pow(est.x - step.true_state.x, 2) + std::pow(est.y - step.true_state.y, 2);
        sq_dr += std::pow(dr.x - step.true_state.x, 2) + std::pow(dr.y - step.true_state.y, 2);
    }

    const double rmse_ekf = std::sqrt(sq_ekf / static_cast<double>(ds.steps.size()));
    const double rmse_dr = std::sqrt(sq_dr / static_cast<double>(ds.steps.size()));
    const double lm_rmse = compute_landmark_rmse(ekf.landmarks(), ds.true_landmarks);

    expect_true(rmse_ekf < 0.8, "Nominal EKF-SLAM position RMSE < 0.8 m");
    expect_true(rmse_ekf < 0.15 * rmse_dr, "Nominal EKF-SLAM reduces RMSE by >85% vs dead reckoning");
    expect_true(lm_rmse < 0.8, "Nominal landmark RMSE < 0.8 m");
    expect_true(ekf.covariance().is_psd(1e-8), "Final EKF covariance is PSD");
}

}  // namespace

int main() {
    test_angle_and_quaternion();
    test_stationary_clamp_and_block_predict();
    test_lever_arm_jacobians_finite_diff();
    test_gps_lever_arm_and_gating();
    test_jcbb_mutual_exclusion_and_depth_overflow();
    test_covariance_trace_pruning_and_orange_exclusion();
    test_end_to_end_circuit_convergence();

    if (g_failures == 0) {
        std::cout << "All C++17 EKF-SLAM + Hybrid JCBB unit tests passed.\n";
        return 0;
    }
    std::cerr << g_failures << " test assertion(s) failed.\n";
    return 1;
}
