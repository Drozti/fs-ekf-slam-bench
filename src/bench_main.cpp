#include "fs_slam/circuit.hpp"
#include "fs_slam/ekf_slam.hpp"
#include "fs_slam/metrics.hpp"
#include "fs_slam/timer.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace fs_slam;

struct ScenarioSpec {
    std::string name;
    double noise_scale;
    double clutter_rate;
    std::uint32_t seed;
};

BenchmarkMetrics run_scenario(const ScenarioSpec& spec,
                              const std::string& out_dir,
                              bool dump_nominal_csv) {
    SimConfig sim_cfg;
    sim_cfg.seed = spec.seed;
    sim_cfg.sigma_v *= spec.noise_scale;
    sim_cfg.sigma_omega *= spec.noise_scale;
    sim_cfg.omega_bias *= spec.noise_scale;
    sim_cfg.sigma_range *= spec.noise_scale;
    sim_cfg.sigma_bearing *= spec.noise_scale;
    sim_cfg.clutter_rate = spec.clutter_rate;

    const SyntheticDataset ds = generate_fs_circuit_dataset(sim_cfg);

    EkfConfig ekf_cfg;
    // Slight conservatism (1.15x) to account for uncalibrated yaw-rate bias + linearization.
    ekf_cfg.sigma_v = std::max(0.10, sim_cfg.sigma_v * 1.15);
    ekf_cfg.sigma_omega = std::max(0.02, sim_cfg.sigma_omega * 1.25);
    ekf_cfg.sigma_range = std::max(0.06, sim_cfg.sigma_range * 1.15);
    ekf_cfg.sigma_bearing = std::max(0.015, sim_cfg.sigma_bearing * 1.15);

    const Pose2D init_pose = ds.initial_pose;
    EkfSlam slam(ekf_cfg);
    slam.reset(init_pose);
    Pose2D dr_pose = init_pose;

    std::ofstream traj_csv;
    std::ofstream lat_csv;
    if (dump_nominal_csv && !out_dir.empty()) {
        traj_csv.open(out_dir + "/trajectory_nominal.csv");
        traj_csv << "step,time_s,true_x,true_y,true_theta,dr_x,dr_y,dr_theta,ekf_x,ekf_y,ekf_theta,ekf_err_m,dr_err_m,num_landmarks\n";
        lat_csv.open(out_dir + "/latency_nominal.csv");
        lat_csv << "step,num_obs,num_landmarks,latency_us\n";
    }

    std::vector<double> latencies_us;
    latencies_us.reserve(ds.steps.size());

    double ekf_pos_sq = 0.0;
    double ekf_hdg_sq = 0.0;
    double dr_pos_sq = 0.0;
    double dr_hdg_sq = 0.0;
    double nees_sum = 0.0;
    double ekf_final_err = 0.0;
    double dr_final_err = 0.0;

    HighResTimer timer;
    for (std::size_t i = 0; i < ds.steps.size(); ++i) {
        const auto& st = ds.steps[i];

        dr_pose = propagate_dead_reckoning(dr_pose, st.noisy_control);

        timer.reset();
        slam.predict(st.noisy_control);
        const StepStats stats = slam.update(st.observations);
        const double step_us = timer.elapsed_us();
        latencies_us.push_back(step_us);

        const Pose2D est = slam.pose();
        const double ekf_dx = est.x - st.true_pose.x;
        const double ekf_dy = est.y - st.true_pose.y;
        const double ekf_err = std::hypot(ekf_dx, ekf_dy);
        const double ekf_dth = wrap_angle(est.theta - st.true_pose.theta);

        const double dr_dx = dr_pose.x - st.true_pose.x;
        const double dr_dy = dr_pose.y - st.true_pose.y;
        const double dr_err = std::hypot(dr_dx, dr_dy);
        const double dr_dth = wrap_angle(dr_pose.theta - st.true_pose.theta);

        ekf_pos_sq += ekf_dx * ekf_dx + ekf_dy * ekf_dy;
        ekf_hdg_sq += ekf_dth * ekf_dth;
        dr_pos_sq += dr_dx * dr_dx + dr_dy * dr_dy;
        dr_hdg_sq += dr_dth * dr_dth;
        nees_sum += compute_pose_nees(est, st.true_pose, slam.pose_covariance());
        ekf_final_err = ekf_err;
        dr_final_err = dr_err;

        if (traj_csv.is_open()) {
            traj_csv << i << "," << std::fixed << std::setprecision(4)
                     << st.time_s << ","
                     << st.true_pose.x << "," << st.true_pose.y << "," << st.true_pose.theta << ","
                     << dr_pose.x << "," << dr_pose.y << "," << dr_pose.theta << ","
                     << est.x << "," << est.y << "," << est.theta << ","
                     << ekf_err << "," << dr_err << "," << slam.num_landmarks() << "\n";
        }
        if (lat_csv.is_open()) {
            lat_csv << i << "," << stats.num_observations << ","
                    << slam.num_landmarks() << "," << std::fixed << std::setprecision(3) << step_us << "\n";
        }
    }

    if (dump_nominal_csv && !out_dir.empty()) {
        std::ofstream lm_csv(out_dir + "/landmarks_nominal.csv");
        lm_csv << "kind,id,x,y,color\n";
        for (const auto& gt : ds.true_landmarks) {
            lm_csv << "true," << gt.id << "," << gt.x << "," << gt.y << "," << static_cast<int>(gt.color) << "\n";
        }
        for (const auto& lm : slam.landmarks()) {
            lm_csv << "est," << lm.id << "," << lm.x << "," << lm.y << "," << static_cast<int>(lm.color) << "\n";
        }
    }

    const double n_steps = static_cast<double>(std::max<std::size_t>(1, ds.steps.size()));
    std::vector<double> sorted_lat = latencies_us;
    std::sort(sorted_lat.begin(), sorted_lat.end());
    double lat_sum = 0.0;
    for (double v : latencies_us) {
        lat_sum += v;
    }

    BenchmarkMetrics m;
    m.ekf_pos_rmse_m = std::sqrt(ekf_pos_sq / n_steps);
    m.ekf_heading_rmse_deg = std::sqrt(ekf_hdg_sq / n_steps) * (180.0 / kPi);
    m.ekf_final_err_m = ekf_final_err;
    m.dr_pos_rmse_m = std::sqrt(dr_pos_sq / n_steps);
    m.dr_heading_rmse_deg = std::sqrt(dr_hdg_sq / n_steps) * (180.0 / kPi);
    m.dr_final_err_m = dr_final_err;
    m.landmark_rmse_m = compute_landmark_rmse(slam.landmarks(), ds.true_landmarks);
    m.mean_nees = nees_sum / n_steps;
    m.mapped_landmarks = static_cast<int>(slam.num_landmarks());
    m.true_landmarks = static_cast<int>(ds.true_landmarks.size());
    m.latency_mean_us = lat_sum / n_steps;
    m.latency_p50_us = percentile_sorted(sorted_lat, 0.50);
    m.latency_p95_us = percentile_sorted(sorted_lat, 0.95);
    m.latency_p99_us = percentile_sorted(sorted_lat, 0.99);
    m.latency_max_us = sorted_lat.empty() ? 0.0 : sorted_lat.back();
    m.covariance_psd = slam.covariance().is_psd();
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = "results";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--out-dir") {
            out_dir = argv[i + 1];
        }
    }

    const std::vector<ScenarioSpec> scenarios = {
        {"low_noise",     0.5, 0.05, 42},
        {"nominal",       1.0, 0.10, 42},
        {"high_noise",    1.5, 0.25, 42},
        {"stress_clutter",2.0, 0.50, 42}
    };

    std::ofstream sweep_csv(out_dir + "/noise_sweep.csv");
    if (sweep_csv.is_open()) {
        sweep_csv << "scenario,noise_scale,clutter_rate,dr_pos_rmse_m,ekf_pos_rmse_m,ekf_hdg_rmse_deg,"
                  << "dr_final_err_m,ekf_final_err_m,landmark_rmse_m,mapped_lm,true_lm,mean_nees,"
                  << "lat_mean_us,lat_p50_us,lat_p95_us,lat_p99_us,cov_psd\n";
    }

    std::cout << "| Scenario | Noise x | Clutter/fr | DR RMSE (m) | EKF RMSE (m) | Hdg RMSE (deg) | Map RMSE (m) | Landmarks | p50 (us) | p95 (us) | p99 (us) | PSD |\n";
    std::cout << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n";

    for (const auto& sc : scenarios) {
        const bool is_nominal = (sc.name == "nominal");
        const BenchmarkMetrics m = run_scenario(sc, out_dir, is_nominal);

        std::cout << "| " << sc.name << " | "
                  << std::fixed << std::setprecision(1) << sc.noise_scale << " | "
                  << std::setprecision(2) << sc.clutter_rate << " | "
                  << std::setprecision(3) << m.dr_pos_rmse_m << " | "
                  << m.ekf_pos_rmse_m << " | "
                  << std::setprecision(2) << m.ekf_heading_rmse_deg << " | "
                  << std::setprecision(3) << m.landmark_rmse_m << " | "
                  << m.mapped_landmarks << "/" << m.true_landmarks << " | "
                  << std::setprecision(1) << m.latency_p50_us << " | "
                  << m.latency_p95_us << " | "
                  << m.latency_p99_us << " | "
                  << (m.covariance_psd ? "PASS" : "FAIL") << " |\n";

        if (sweep_csv.is_open()) {
            sweep_csv << sc.name << "," << sc.noise_scale << "," << sc.clutter_rate << ","
                      << std::fixed << std::setprecision(4)
                      << m.dr_pos_rmse_m << "," << m.ekf_pos_rmse_m << "," << m.ekf_heading_rmse_deg << ","
                      << m.dr_final_err_m << "," << m.ekf_final_err_m << "," << m.landmark_rmse_m << ","
                      << m.mapped_landmarks << "," << m.true_landmarks << "," << m.mean_nees << ","
                      << m.latency_mean_us << "," << m.latency_p50_us << "," << m.latency_p95_us << ","
                      << m.latency_p99_us << "," << (m.covariance_psd ? 1 : 0) << "\n";
        }
    }

    return 0;
}
