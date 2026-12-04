#include "fs_slam/circuit.hpp"
#include "fs_slam/ekf_slam.hpp"
#include "fs_slam/metrics.hpp"
#include "fs_slam/timer.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace fs_slam;

struct RegimeSpec {
    std::string name;
    SimConfig sim;
};

struct RunOutput {
    BenchmarkMetrics metrics;
    std::vector<RobotState> traj;
    std::vector<Landmark> landmarks;
    std::vector<double> step_us;
    std::vector<int> step_num_lms;
    std::vector<int> step_num_obs;
    std::vector<double> final_state;
    Matrix final_P;
};

EkfConfig make_ekf_config(AssociationMode mode, bool use_pruning_and_guard) {
    EkfConfig cfg;
    cfg.assoc.mode = mode;
    cfg.assoc.chi_sq_threshold = 9.21;
    cfg.assoc.sigma_range = 0.20;
    cfg.assoc.sigma_bearing = 5.0 * kPi / 180.0;
    cfg.assoc.d_cam = 0.71;
    cfg.assoc.max_jcbb_depth = 8;
    cfg.use_proximity_redirect = use_pruning_and_guard;
    cfg.use_covariance_pruning = use_pruning_and_guard;
    cfg.use_gps_gate = true;
    cfg.mahalanobis_gate_gps = 4.605;
    return cfg;
}

RunOutput run_dead_reckoning(const SyntheticDataset& ds) {
    RunOutput out;
    out.traj.reserve(ds.steps.size());
    out.metrics.true_landmarks = static_cast<int>(ds.true_landmarks.size());

    RobotState dr = ds.initial_state;
    double sq_pos = 0.0;
    double sq_yaw = 0.0;
    double sq_v = 0.0;

    for (const auto& step : ds.steps) {
        dr = propagate_dead_reckoning(dr, step.noisy_imu);
        out.traj.push_back(dr);

        const double ex = dr.x - step.true_state.x;
        const double ey = dr.y - step.true_state.y;
        const double eyaw = normalize_angle(dr.yaw - step.true_state.yaw);
        const double ev = dr.v - step.true_state.v;
        sq_pos += ex * ex + ey * ey;
        sq_yaw += eyaw * eyaw;
        sq_v += ev * ev;
    }

    const double n = static_cast<double>(ds.steps.size());
    out.metrics.pos_rmse_m = std::sqrt(sq_pos / n);
    out.metrics.heading_rmse_deg = std::sqrt(sq_yaw / n) * (180.0 / kPi);
    out.metrics.speed_rmse_mps = std::sqrt(sq_v / n);
    if (!ds.steps.empty()) {
        const auto& last_est = out.traj.back();
        const auto& last_gt = ds.steps.back().true_state;
        out.metrics.final_err_m = std::hypot(last_est.x - last_gt.x, last_est.y - last_gt.y);
    }
    out.metrics.covariance_psd = true;
    return out;
}

RunOutput run_ekf_slam(const SyntheticDataset& ds, const EkfConfig& cfg) {
    RunOutput out;
    const std::size_t n_steps = ds.steps.size();
    out.traj.reserve(n_steps);
    out.step_us.reserve(n_steps);
    out.step_num_lms.reserve(n_steps);
    out.step_num_obs.reserve(n_steps);

    EkfSlam ekf(cfg);
    ekf.reset(ds.initial_state, ds.lat0_deg, ds.lon0_deg);

    double sq_pos = 0.0;
    double sq_yaw = 0.0;
    double sq_v = 0.0;
    double nees_sum = 0.0;
    int total_pruned = 0;
    bool all_psd = true;

    HighResTimer timer;
    for (std::size_t k = 0; k < n_steps; ++k) {
        const auto& step = ds.steps[k];

        timer.reset();
        ekf.predict(step.noisy_imu);
        ekf.update_yaw_only(step.noisy_imu.yaw);
        if (step.gps.valid) {
            ekf.update_gps_latlon(step.gps.lat_deg, step.gps.lon_deg);
        }
        const StepStats stats = ekf.process_observations(step.observations);
        const double elapsed = timer.elapsed_us();

        total_pruned += stats.num_pruned;
        out.step_us.push_back(elapsed);
        out.step_num_lms.push_back(static_cast<int>(ekf.num_landmarks()));
        out.step_num_obs.push_back(static_cast<int>(step.observations.size()));

        const RobotState est = ekf.robot_state();
        out.traj.push_back(est);

        const double ex = est.x - step.true_state.x;
        const double ey = est.y - step.true_state.y;
        const double eyaw = normalize_angle(est.yaw - step.true_state.yaw);
        const double ev = est.v - step.true_state.v;
        sq_pos += ex * ex + ey * ey;
        sq_yaw += eyaw * eyaw;
        sq_v += ev * ev;
        nees_sum += compute_pose_nees(est, step.true_state, ekf.pose_xyyaw_covariance());

        if ((k % 40 == 0) || (k + 1 == n_steps)) {
            if (!ekf.covariance().is_psd(1e-8)) {
                all_psd = false;
            }
        }
    }

    out.landmarks = ekf.landmarks();
    out.final_state = ekf.state();
    out.final_P = ekf.covariance();

    const double n = static_cast<double>(n_steps);
    out.metrics.pos_rmse_m = std::sqrt(sq_pos / n);
    out.metrics.heading_rmse_deg = std::sqrt(sq_yaw / n) * (180.0 / kPi);
    out.metrics.speed_rmse_mps = std::sqrt(sq_v / n);
    if (!ds.steps.empty()) {
        const auto& last_est = out.traj.back();
        const auto& last_gt = ds.steps.back().true_state;
        out.metrics.final_err_m = std::hypot(last_est.x - last_gt.x, last_est.y - last_gt.y);
    }
    out.metrics.landmark_rmse_m = compute_landmark_rmse(out.landmarks, ds.true_landmarks);
    out.metrics.mean_nees = nees_sum / n;
    out.metrics.mapped_landmarks = static_cast<int>(out.landmarks.size());
    out.metrics.true_landmarks = static_cast<int>(ds.true_landmarks.size());
    out.metrics.total_pruned = total_pruned;
    out.metrics.covariance_psd = all_psd;

    std::vector<double> sorted_lat = out.step_us;
    std::sort(sorted_lat.begin(), sorted_lat.end());
    out.metrics.latency_mean_us = std::accumulate(sorted_lat.begin(), sorted_lat.end(), 0.0) / n;
    out.metrics.latency_p50_us = percentile_sorted(sorted_lat, 0.50);
    out.metrics.latency_p95_us = percentile_sorted(sorted_lat, 0.95);
    out.metrics.latency_p99_us = percentile_sorted(sorted_lat, 0.99);
    out.metrics.latency_max_us = sorted_lat.empty() ? 0.0 : sorted_lat.back();

    return out;
}

void write_replay_json(const std::string& path,
                       const SyntheticDataset& ds,
                       const RunOutput& jcbb_out) {
    std::ofstream f(path);
    f << std::setprecision(15);
    f << "{\n";
    f << "  \"lat0_deg\": " << ds.lat0_deg << ",\n";
    f << "  \"lon0_deg\": " << ds.lon0_deg << ",\n";
    f << "  \"initial_state\": ["
      << ds.initial_state.x << ", " << ds.initial_state.y << ", "
      << ds.initial_state.v << ", " << ds.initial_state.yaw << "],\n";
    f << "  \"cpp_latency_us\": [";
    for (std::size_t i = 0; i < jcbb_out.step_us.size(); ++i) {
        if (i > 0) f << ",";
        f << jcbb_out.step_us[i];
    }
    f << "],\n";
    f << "  \"cpp_final_state\": [";
    for (std::size_t i = 0; i < jcbb_out.final_state.size(); ++i) {
        if (i > 0) f << ",";
        f << jcbb_out.final_state[i];
    }
    f << "],\n";
    f << "  \"cpp_final_P_diag\": [";
    for (std::size_t i = 0; i < jcbb_out.final_P.rows(); ++i) {
        if (i > 0) f << ",";
        f << jcbb_out.final_P(i, i);
    }
    f << "],\n";
    f << "  \"cpp_final_landmarks\": [";
    for (std::size_t i = 0; i < jcbb_out.landmarks.size(); ++i) {
        if (i > 0) f << ",";
        const auto& lm = jcbb_out.landmarks[i];
        f << "[" << lm.x << "," << lm.y << "," << static_cast<int>(lm.color) << "]";
    }
    f << "],\n";
    f << "  \"steps\": [\n";
    for (std::size_t k = 0; k < ds.steps.size(); ++k) {
        const auto& st = ds.steps[k];
        f << "    {\"dt\":" << st.noisy_imu.dt
          << ",\"ax\":" << st.noisy_imu.accel_x
          << ",\"w\":" << st.noisy_imu.yaw_rate
          << ",\"yaw\":" << st.noisy_imu.yaw
          << ",\"gx\":" << st.noisy_imu.grav_x
          << ",\"gps_v\":" << (st.gps.valid ? 1 : 0)
          << ",\"lat\":" << st.gps.lat_deg
          << ",\"lon\":" << st.gps.lon_deg
          << ",\"obs\":[";
        for (std::size_t m = 0; m < st.observations.size(); ++m) {
            if (m > 0) f << ",";
            const auto& o = st.observations[m];
            f << "[" << o.range << "," << o.bearing << "," << static_cast<int>(o.color) << "]";
        }
        f << "]}";
        if (k + 1 < ds.steps.size()) f << ",";
        f << "\n";
    }
    f << "  ]\n";
    f << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = "results";
    std::string replay_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--export-replay" && i + 1 < argc) {
            replay_path = argv[++i];
        }
    }

    std::vector<RegimeSpec> regimes;

    // 1. Low noise
    {
        SimConfig c;
        c.seed = 42;
        c.sigma_accel = 0.12;
        c.accel_bias = 0.01;
        c.sigma_yaw_rate = 0.015;
        c.yaw_rate_bias = 0.002;
        c.sigma_imu_yaw = 0.06;
        c.imu_yaw_drift_amp = 0.02;
        c.sigma_gps = 0.90;
        c.gps_outlier_prob = 0.0;
        c.sigma_range = 0.09;
        c.sigma_bearing = 0.025;
        c.double_detection_prob = 0.02;
        c.clutter_rate = 0.0;
        regimes.push_back({"low_noise", c});
    }

    // 2. Nominal
    {
        SimConfig c;
        c.seed = 42;
        regimes.push_back({"nominal", c});
    }

    // 3. High noise
    {
        SimConfig c;
        c.seed = 42;
        c.sigma_accel = 0.40;
        c.accel_bias = 0.05;
        c.sigma_yaw_rate = 0.055;
        c.yaw_rate_bias = 0.009;
        c.sigma_imu_yaw = 0.22;
        c.imu_yaw_drift_amp = 0.09;
        c.sigma_gps = 2.40;
        c.gps_outlier_prob = 0.05;
        c.sigma_range = 0.24;
        c.sigma_bearing = 0.065;
        c.double_detection_prob = 0.10;
        c.clutter_rate = 0.0;
        regimes.push_back({"high_noise", c});
    }

    // 4. Stress clutter (heavy split/duplicate detections + tighter spacing + high noise)
    {
        SimConfig c;
        c.seed = 42;
        c.cone_spacing = 3.8;
        c.sigma_accel = 0.35;
        c.accel_bias = 0.04;
        c.sigma_yaw_rate = 0.045;
        c.yaw_rate_bias = 0.007;
        c.sigma_imu_yaw = 0.18;
        c.imu_yaw_drift_amp = 0.07;
        c.sigma_gps = 2.00;
        c.gps_outlier_prob = 0.08;
        c.sigma_range = 0.22;
        c.sigma_bearing = 0.060;
        c.detection_prob = 0.90;
        c.double_detection_prob = 0.28;
        c.double_detection_range_std = 0.65;
        c.double_detection_bearing_std = 0.09;
        c.clutter_rate = 0.0;
        regimes.push_back({"stress_clutter", c});
    }

    std::ofstream sweep_csv(out_dir + "/ablation_sweep.csv");
    if (!sweep_csv) {
        std::cerr << "Failed to open " << out_dir << "/ablation_sweep.csv for writing.\n";
        return 1;
    }
    sweep_csv << "regime,method,pos_rmse_m,heading_rmse_deg,speed_rmse_mps,final_err_m,"
              << "landmark_rmse_m,mean_nees,mapped_landmarks,true_landmarks,total_pruned,"
              << "latency_mean_us,latency_p50_us,latency_p95_us,latency_p99_us,latency_max_us,covariance_psd\n";
    sweep_csv << std::fixed << std::setprecision(4);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Regime           | Method         | Pos RMSE | Yaw RMSE | FinalErr | LM RMSE | Mapped/True | Pruned | p50 us | p95 us | p99 us | PSD\n";
    std::cout << "-----------------+----------------+----------+----------+----------+---------+-------------+--------+--------+--------+--------+----\n";

    auto emit_row = [&](const std::string& regime, const std::string& method, const BenchmarkMetrics& m) {
        sweep_csv << regime << "," << method << ","
                  << m.pos_rmse_m << "," << m.heading_rmse_deg << "," << m.speed_rmse_mps << ","
                  << m.final_err_m << "," << m.landmark_rmse_m << "," << m.mean_nees << ","
                  << m.mapped_landmarks << "," << m.true_landmarks << "," << m.total_pruned << ","
                  << m.latency_mean_us << "," << m.latency_p50_us << "," << m.latency_p95_us << ","
                  << m.latency_p99_us << "," << m.latency_max_us << "," << (m.covariance_psd ? 1 : 0) << "\n";

        std::cout << std::left << std::setw(16) << regime << " | "
                  << std::setw(14) << method << " | "
                  << std::right << std::setw(7) << m.pos_rmse_m << "m | "
                  << std::setw(6) << m.heading_rmse_deg << "dg | "
                  << std::setw(7) << m.final_err_m << "m | "
                  << std::setw(6) << m.landmark_rmse_m << "m | "
                  << std::setw(5) << m.mapped_landmarks << "/" << std::left << std::setw(5) << m.true_landmarks << " | "
                  << std::right << std::setw(6) << m.total_pruned << " | "
                  << std::setw(6) << m.latency_p50_us << " | "
                  << std::setw(6) << m.latency_p95_us << " | "
                  << std::setw(6) << m.latency_p99_us << " | "
                  << (m.covariance_psd ? "YES" : "NO") << "\n";
    };

    const EkfConfig cfg_nn = make_ekf_config(AssociationMode::NearestNeighbor, false);
    const EkfConfig cfg_jcbb = make_ekf_config(AssociationMode::HybridJcbb, true);

    for (const auto& reg : regimes) {
        const SyntheticDataset ds = generate_fs_circuit_dataset(reg.sim);

        const RunOutput dr_out = run_dead_reckoning(ds);
        const RunOutput nn_out = run_ekf_slam(ds, cfg_nn);
        const RunOutput jcbb_out = run_ekf_slam(ds, cfg_jcbb);

        emit_row(reg.name, "dead_reckoning", dr_out.metrics);
        emit_row(reg.name, "ekf_nn", nn_out.metrics);
        emit_row(reg.name, "ekf_jcbb_prune", jcbb_out.metrics);

        if (reg.name == "nominal") {
            // Export nominal trajectory
            std::ofstream traj_csv(out_dir + "/trajectory_nominal.csv");
            traj_csv << std::fixed << std::setprecision(5);
            traj_csv << "time_s,true_x,true_y,true_v,true_yaw,dr_x,dr_y,dr_yaw,nn_x,nn_y,nn_yaw,jcbb_x,jcbb_y,jcbb_v,jcbb_yaw\n";
            for (std::size_t k = 0; k < ds.steps.size(); ++k) {
                const auto& gt = ds.steps[k].true_state;
                const auto& dr = dr_out.traj[k];
                const auto& nn = nn_out.traj[k];
                const auto& jc = jcbb_out.traj[k];
                traj_csv << ds.steps[k].time_s << ","
                         << gt.x << "," << gt.y << "," << gt.v << "," << gt.yaw << ","
                         << dr.x << "," << dr.y << "," << dr.yaw << ","
                         << nn.x << "," << nn.y << "," << nn.yaw << ","
                         << jc.x << "," << jc.y << "," << jc.v << "," << jc.yaw << "\n";
            }

            // Export nominal landmarks
            std::ofstream lm_csv(out_dir + "/landmarks_nominal.csv");
            lm_csv << std::fixed << std::setprecision(5);
            lm_csv << "kind,id,x,y,color\n";
            for (const auto& lm : ds.true_landmarks) {
                lm_csv << "true," << lm.id << "," << lm.x << "," << lm.y << "," << static_cast<int>(lm.color) << "\n";
            }
            for (const auto& lm : nn_out.landmarks) {
                lm_csv << "ekf_nn," << lm.id << "," << lm.x << "," << lm.y << "," << static_cast<int>(lm.color) << "\n";
            }
            for (const auto& lm : jcbb_out.landmarks) {
                lm_csv << "ekf_jcbb," << lm.id << "," << lm.x << "," << lm.y << "," << static_cast<int>(lm.color) << "\n";
            }

            // Export per-step C++ latency profile
            std::ofstream lat_csv(out_dir + "/latency_steps_nominal.csv");
            lat_csv << std::fixed << std::setprecision(4);
            lat_csv << "step,num_landmarks,num_obs,cpp_step_us\n";
            for (std::size_t k = 0; k < jcbb_out.step_us.size(); ++k) {
                lat_csv << k << "," << jcbb_out.step_num_lms[k] << ","
                        << jcbb_out.step_num_obs[k] << "," << jcbb_out.step_us[k] << "\n";
            }

            if (!replay_path.empty()) {
                write_replay_json(replay_path, ds, jcbb_out);
            }
        }
    }

    return 0;
}
