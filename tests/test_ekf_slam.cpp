#include "fs_slam/circuit.hpp"
#include "fs_slam/ekf_slam.hpp"
#include "fs_slam/metrics.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace fs_slam;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        g_failures += 1;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

void test_math_primitives() {
    check(std::abs(wrap_angle(3.0 * kPi) - kPi) < 1e-12 || std::abs(wrap_angle(3.0 * kPi) + kPi) < 1e-12,
          "wrap_angle(3*pi) wraps to +/-pi");
    check(std::abs(wrap_angle(-2.5 * kPi) + 0.5 * kPi) < 1e-12,
          "wrap_angle(-2.5*pi) wraps to -pi/2");

    Mat2 m{4.0, 1.0, 1.0, 3.0};
    Mat2 inv;
    check(m.invert(inv), "Mat2 invertible");
    check(std::abs(m.a00 * inv.a00 + m.a01 * inv.a10 - 1.0) < 1e-12 &&
          std::abs(m.a00 * inv.a01 + m.a01 * inv.a11) < 1e-12,
          "Mat2 * Mat2^-1 == I");

    Matrix psd(3, 3, 0.0);
    psd(0, 0) = 2.0; psd(1, 1) = 3.0; psd(2, 2) = 4.0;
    psd(0, 1) = 0.5; psd(1, 0) = 0.5;
    check(psd.is_psd(), "Positive definite Matrix passes Cholesky PSD check");

    Matrix non_psd(2, 2, 0.0);
    non_psd(0, 0) = 1.0; non_psd(1, 1) = -0.5;
    check(!non_psd.is_psd(), "Indefinite Matrix fails PSD check");
}

void test_synthetic_circuit_geometry() {
    SimConfig cfg;
    cfg.num_laps = 1;
    cfg.seed = 123;
    const auto ds = generate_fs_circuit_dataset(cfg);

    check(ds.track_length_m > 180.0 && ds.track_length_m < 320.0,
          "Synthetic Formula Student track perimeter in realistic 180-320 m range");
    check(ds.true_landmarks.size() >= 60 && ds.true_landmarks.size() % 2 == 0,
          "Even count of paired Blue/Yellow boundary cones");
    check(!ds.steps.empty(), "Non-empty trajectory simulation");

    const Pose2D first = ds.steps.front().true_pose;
    const Pose2D last = ds.steps.back().true_pose;
    const double closure_dist = std::hypot(last.x - first.x, last.y - first.y);
    check(closure_dist < 1.5, "Single-lap closed-loop trajectory closes within 1.5 m");
}

void test_ekf_slam_loop_closure_and_clutter_rejection() {
    SimConfig cfg;
    cfg.num_laps = 2;
    cfg.seed = 42;
    const auto ds = generate_fs_circuit_dataset(cfg);

    EkfConfig ecfg;
    ecfg.sigma_v = cfg.sigma_v * 1.15;
    ecfg.sigma_omega = cfg.sigma_omega * 1.25;
    ecfg.sigma_range = cfg.sigma_range * 1.15;
    ecfg.sigma_bearing = cfg.sigma_bearing * 1.15;

    EkfSlam slam(ecfg);
    slam.reset(ds.initial_pose);
    Pose2D dr = ds.initial_pose;

    double ekf_sq = 0.0;
    double dr_sq = 0.0;
    for (const auto& st : ds.steps) {
        dr = propagate_dead_reckoning(dr, st.noisy_control);
        slam.predict(st.noisy_control);
        slam.update(st.observations);

        const Pose2D est = slam.pose();
        ekf_sq += std::pow(est.x - st.true_pose.x, 2) + std::pow(est.y - st.true_pose.y, 2);
        dr_sq += std::pow(dr.x - st.true_pose.x, 2) + std::pow(dr.y - st.true_pose.y, 2);
    }

    const double ekf_rmse = std::sqrt(ekf_sq / static_cast<double>(ds.steps.size()));
    const double dr_rmse = std::sqrt(dr_sq / static_cast<double>(ds.steps.size()));
    const double lm_rmse = compute_landmark_rmse(slam.landmarks(), ds.true_landmarks);
    const Pose2D final_est = slam.pose();
    const Pose2D final_gt = ds.steps.back().true_pose;
    const double final_ekf_err = std::hypot(final_est.x - final_gt.x, final_est.y - final_gt.y);
    const double final_dr_err = std::hypot(dr.x - final_gt.x, dr.y - final_gt.y);

    std::cout << "  -> DR RMSE=" << dr_rmse << " m (final " << final_dr_err << " m), "
              << "EKF-SLAM RMSE=" << ekf_rmse << " m (final " << final_ekf_err << " m), "
              << "Map RMSE=" << lm_rmse << " m, Landmarks="
              << slam.num_landmarks() << "/" << ds.true_landmarks.size() << "\n";

    check(ekf_rmse < 0.45 * dr_rmse, "EKF-SLAM reduces 2-lap position RMSE by >55% vs dead-reckoning");
    check(final_ekf_err < 0.50 && final_ekf_err < 0.15 * final_dr_err,
          "Loop closure keeps end-of-lap-2 error < 0.50 m (>85% reduction vs dead-reckoning)");
    check(lm_rmse < 1.3, "Estimated cone map RMSE < 1.3 m");
    check(slam.num_landmarks() <= ds.true_landmarks.size() + 6,
          "Tentative 3-hit filter prevents clutter landmark explosion");
    check(slam.covariance().is_psd(), "Final EKF covariance remains strictly PSD (Joseph update)");
}

void test_deterministic_reproducibility() {
    SimConfig cfg;
    cfg.num_laps = 1;
    cfg.seed = 99;
    const auto ds1 = generate_fs_circuit_dataset(cfg);
    const auto ds2 = generate_fs_circuit_dataset(cfg);

    EkfSlam s1, s2;
    s1.reset(ds1.initial_pose);
    s2.reset(ds2.initial_pose);
    for (std::size_t i = 0; i < ds1.steps.size(); ++i) {
        s1.predict(ds1.steps[i].noisy_control);
        s1.update(ds1.steps[i].observations);
        s2.predict(ds2.steps[i].noisy_control);
        s2.update(ds2.steps[i].observations);
    }
    const Pose2D p1 = s1.pose();
    const Pose2D p2 = s2.pose();
    check(std::abs(p1.x - p2.x) < 1e-12 && std::abs(p1.y - p2.y) < 1e-12 && std::abs(p1.theta - p2.theta) < 1e-12,
          "Identical seed produces bit-identical EKF-SLAM trajectory");
}

}  // namespace

int main() {
    test_math_primitives();
    test_synthetic_circuit_geometry();
    test_ekf_slam_loop_closure_and_clutter_rejection();
    test_deterministic_reproducibility();

    if (g_failures > 0) {
        std::cerr << "\nFAILED " << g_failures << " test(s).\n";
        return 1;
    }
    std::cout << "\nALL C++ UNIT TESTS PASSED.\n";
    return 0;
}
