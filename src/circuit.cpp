#include "fs_slam/circuit.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace fs_slam {

namespace {

constexpr double kREarth = 6378137.0;

// Smooth closed-loop Formula Student style autocross circuit with chicanes and tight corners.
// Parameter s in [0, 2*pi).
Vec2 raw_centerline(double s) {
    const double x = 34.0 * std::cos(s) + 6.5 * std::cos(2.0 * s) - 3.0 * std::sin(3.0 * s);
    const double y = 22.0 * std::sin(s) + 5.5 * std::sin(2.0 * s) + 2.5 * std::cos(3.0 * s);
    return Vec2{x, y};
}

Vec2 raw_tangent(double s) {
    const double eps = 1e-5;
    const Vec2 p1 = raw_centerline(s + eps);
    const Vec2 p0 = raw_centerline(s - eps);
    const double dx = (p1.x - p0.x) / (2.0 * eps);
    const double dy = (p1.y - p0.y) / (2.0 * eps);
    const double n = std::hypot(dx, dy);
    return Vec2{dx / n, dy / n};
}

// Rigidly transform the centerline so that s = 0 starts at (x = 0, y = 0, yaw = 0).
struct CircuitTransform {
    Vec2 origin;
    double c0 = 1.0;
    double s0 = 0.0;

    CircuitTransform() {
        origin = raw_centerline(0.0);
        const Vec2 t0 = raw_tangent(0.0);
        const double yaw0 = std::atan2(t0.y, t0.x);
        c0 = std::cos(-yaw0);
        s0 = std::sin(-yaw0);
    }

    Vec2 point(double s) const {
        const Vec2 r = raw_centerline(s);
        const double dx = r.x - origin.x;
        const double dy = r.y - origin.y;
        return Vec2{c0 * dx - s0 * dy, s0 * dx + c0 * dy};
    }

    Vec2 tangent(double s) const {
        const Vec2 t = raw_tangent(s);
        return Vec2{c0 * t.x - s0 * t.y, s0 * t.x + c0 * t.y};
    }
};

}  // namespace

SyntheticDataset generate_fs_circuit_dataset(const SimConfig& cfg) {
    SyntheticDataset ds;
    ds.lat0_deg = cfg.lat0_deg;
    ds.lon0_deg = cfg.lon0_deg;

    const CircuitTransform xform;

    // 1. Sample dense centerline and build arc-length lookup table.
    constexpr int kDenseN = 2400;
    std::vector<double> s_grid(kDenseN + 1, 0.0);
    std::vector<double> arc_grid(kDenseN + 1, 0.0);
    std::vector<Vec2> pts(kDenseN + 1);

    for (int i = 0; i <= kDenseN; ++i) {
        s_grid[i] = (2.0 * kPi * static_cast<double>(i)) / static_cast<double>(kDenseN);
        pts[i] = xform.point(s_grid[i]);
        if (i > 0) {
            arc_grid[i] = arc_grid[i - 1] + std::hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
        }
    }
    const double track_len = arc_grid.back();
    ds.track_length_m = track_len;

    auto sample_param_at_arc = [&](double arc) -> double {
        double wrapped = std::fmod(arc, track_len);
        if (wrapped < 0.0) {
            wrapped += track_len;
        }
        auto it = std::lower_bound(arc_grid.begin(), arc_grid.end(), wrapped);
        const std::size_t idx = static_cast<std::size_t>(it - arc_grid.begin());
        if (idx == 0) {
            return s_grid[0];
        }
        if (idx >= arc_grid.size()) {
            return s_grid.back();
        }
        const double a0 = arc_grid[idx - 1];
        const double a1 = arc_grid[idx];
        const double t = (a1 > a0) ? ((wrapped - a0) / (a1 - a0)) : 0.0;
        return s_grid[idx - 1] + t * (s_grid[idx] - s_grid[idx - 1]);
    };

    // 2. Place cones along the closed circuit:
    //    - 4 Orange start/finish gate cones (2 closely spaced pairs ~0.56 m apart on left/right)
    //    - Blue (left) and Yellow (right) boundary cones spaced by cfg.cone_spacing.
    int lm_id = 0;
    const double gate_offsets[2] = {-0.28, 0.28};
    for (double arc_off : gate_offsets) {
        const double s = sample_param_at_arc(arc_off);
        const Vec2 c = xform.point(s);
        const Vec2 tan = xform.tangent(s);
        const Vec2 n_left{-tan.y, tan.x};
        ds.true_landmarks.push_back(Landmark{
            lm_id++,
            c.x + cfg.track_half_width * n_left.x,
            c.y + cfg.track_half_width * n_left.y,
            ConeColor::Orange
        });
        ds.true_landmarks.push_back(Landmark{
            lm_id++,
            c.x - cfg.track_half_width * n_left.x,
            c.y - cfg.track_half_width * n_left.y,
            ConeColor::Orange
        });
    }

    const int num_pairs = std::max(14, static_cast<int>(std::round(track_len / cfg.cone_spacing)));
    for (int i = 1; i < num_pairs; ++i) {
        const double arc = (static_cast<double>(i) / static_cast<double>(num_pairs)) * track_len;
        const double s = sample_param_at_arc(arc);
        const Vec2 c = xform.point(s);
        const Vec2 tan = xform.tangent(s);
        const Vec2 n_left{-tan.y, tan.x};

        ds.true_landmarks.push_back(Landmark{
            lm_id++,
            c.x + cfg.track_half_width * n_left.x,
            c.y + cfg.track_half_width * n_left.y,
            ConeColor::Blue
        });
        ds.true_landmarks.push_back(Landmark{
            lm_id++,
            c.x - cfg.track_half_width * n_left.x,
            c.y - cfg.track_half_width * n_left.y,
            ConeColor::Yellow
        });
    }

    // 3. Simulate ground-truth rear-axle trajectory + IMU + GNSS (lr) + camera polar cones (d_cam).
    std::mt19937 rng(cfg.seed);
    std::normal_distribution<double> n_acc(0.0, cfg.sigma_accel);
    std::normal_distribution<double> n_w(0.0, cfg.sigma_yaw_rate);
    std::normal_distribution<double> n_yaw(0.0, cfg.sigma_imu_yaw);
    std::normal_distribution<double> n_gps(0.0, cfg.sigma_gps);
    std::normal_distribution<double> n_gps_out(0.0, cfg.gps_outlier_sigma);
    std::normal_distribution<double> n_r(0.0, cfg.sigma_range);
    std::normal_distribution<double> n_b(0.0, cfg.sigma_bearing);
    std::normal_distribution<double> n_dup_r(0.0, cfg.double_detection_range_std);
    std::normal_distribution<double> n_dup_b(0.0, cfg.double_detection_bearing_std);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::poisson_distribution<int> clutter_pois(std::max(0.0, cfg.clutter_rate));
    std::uniform_real_distribution<double> clutter_r(cfg.min_range + 0.6, cfg.max_range - 0.5);
    std::uniform_real_distribution<double> clutter_b(-cfg.half_fov, cfg.half_fov);

    auto target_speed_at_arc = [&](double arc) -> double {
        const double s_now = sample_param_at_arc(arc);
        const Vec2 t0 = xform.tangent(s_now);
        const Vec2 t1 = xform.tangent(s_now + 0.04);
        const double dtheta = std::abs(normalize_angle(std::atan2(t1.y, t1.x) - std::atan2(t0.y, t0.x)));
        return std::max(5.0, cfg.nominal_speed * (1.0 - 1.4 * dtheta));
    };

    auto pose_at_arc = [&](double arc) -> RobotState {
        const double s = sample_param_at_arc(arc);
        const Vec2 p = xform.point(s);
        const Vec2 t = xform.tangent(s);
        return RobotState{p.x, p.y, target_speed_at_arc(arc), normalize_angle(std::atan2(t.y, t.x))};
    };

    const double lat0_rad = cfg.lat0_deg * kPi / 180.0;
    const double lon0_rad = cfg.lon0_deg * kPi / 180.0;
    const double cos_lat0 = std::cos(lat0_rad);

    const double total_arc = track_len * static_cast<double>(cfg.num_laps);
    double cur_arc = 0.0;
    double cur_time = 0.0;
    int step_idx = 0;

    RobotState prev_state = pose_at_arc(0.0);
    ds.initial_state = prev_state;

    while (cur_arc < total_arc) {
        const double speed = target_speed_at_arc(cur_arc);
        const double next_arc = cur_arc + speed * cfg.dt;
        RobotState next_state = pose_at_arc(next_arc);

        const double dx = next_state.x - prev_state.x;
        const double dy = next_state.y - prev_state.y;
        const double true_v_step = std::hypot(dx, dy) / cfg.dt;
        next_state.v = true_v_step;

        const double true_a = (next_state.v - prev_state.v) / cfg.dt;
        const double true_w = normalize_angle(next_state.yaw - prev_state.yaw) / cfg.dt;

        SimStep step;
        step.time_s = cur_time + cfg.dt;
        step.true_state = next_state;

        // Low-frequency magnetic yaw disturbance (e.g. traction inverter field on EV racecar)
        const double mag_disturb = cfg.imu_yaw_drift_amp * std::sin(0.18 * step.time_s + 0.4);

        step.true_imu = ImuMeasurement{true_a, true_w, next_state.yaw, 0.0, cfg.dt};
        step.noisy_imu = ImuMeasurement{
            true_a + cfg.accel_bias + n_acc(rng),
            true_w + cfg.yaw_rate_bias + n_w(rng),
            normalize_angle(next_state.yaw + mag_disturb + n_yaw(rng)),
            0.0,
            cfg.dt
        };

        // GNSS at 1 / gps_every_n_steps frequency, antenna located at +lr forward of rear axle.
        if (cfg.gps_every_n_steps > 0 && ((step_idx + 1) % cfg.gps_every_n_steps == 0)) {
            double ex = n_gps(rng);
            double ey = n_gps(rng);
            if (u01(rng) < cfg.gps_outlier_prob) {
                ex += n_gps_out(rng);
                ey += n_gps_out(rng);
            }
            const double x_gps_raw = next_state.x + cfg.lr * (std::cos(next_state.yaw) - 1.0) + ex;
            const double y_gps_raw = next_state.y + cfg.lr * std::sin(next_state.yaw) + ey;
            const double lat_rad = lat0_rad + y_gps_raw / kREarth;
            const double lon_rad = lon0_rad + x_gps_raw / (cos_lat0 * kREarth);
            step.gps = GpsMeasurement{true, lat_rad * 180.0 / kPi, lon_rad * 180.0 / kPi};
        }

        // Camera-frame polar cone detections from lens at (+d_cam, 0) in rear-axle frame.
        const double xc = next_state.x + cfg.d_cam * std::cos(next_state.yaw);
        const double yc = next_state.y + cfg.d_cam * std::sin(next_state.yaw);

        for (const auto& lm : ds.true_landmarks) {
            const double rx = lm.x - xc;
            const double ry = lm.y - yc;
            const double range = std::hypot(rx, ry);
            if (range < cfg.min_range || range > cfg.max_range) {
                continue;
            }
            const double bearing = normalize_angle(std::atan2(ry, rx) - next_state.yaw);
            if (std::abs(bearing) > cfg.half_fov) {
                continue;
            }
            if (u01(rng) > cfg.detection_prob) {
                continue;
            }
            const double r_meas = std::max(0.2, range + n_r(rng));
            const double b_meas = normalize_angle(bearing + n_b(rng));
            step.observations.push_back(ConeObservation{r_meas, b_meas, lm.color, lm.id});

            // Perception split / duplicate ghost detection near true cone (non-orange cones)
            if (lm.color != ConeColor::Orange && u01(rng) < cfg.double_detection_prob) {
                const double r_dup = std::max(0.2, range + n_dup_r(rng));
                const double b_dup = normalize_angle(bearing + n_dup_b(rng));
                step.observations.push_back(ConeObservation{r_dup, b_dup, lm.color, -1});
            }
        }

        // Optional isolated clutter false positives.
        if (cfg.clutter_rate > 0.0) {
            const int n_clutter = clutter_pois(rng);
            for (int c = 0; c < n_clutter; ++c) {
                step.observations.push_back(ConeObservation{
                    clutter_r(rng),
                    clutter_b(rng),
                    (u01(rng) < 0.5) ? ConeColor::Blue : ConeColor::Yellow,
                    -1
                });
            }
        }

        ds.steps.push_back(std::move(step));
        prev_state = next_state;
        cur_arc = next_arc;
        cur_time += cfg.dt;
        ++step_idx;
    }

    return ds;
}

}  // namespace fs_slam
