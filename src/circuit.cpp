#include "fs_slam/circuit.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace fs_slam {

namespace {

// Smooth closed-loop Formula Student style circuit with chicanes and tight corners.
// Parameter s in [0, 2*pi).
Vec2 circuit_centerline(double s) {
    // Base deformed kidney/autocross loop (~235 m perimeter).
    const double x = 34.0 * std::cos(s) + 6.5 * std::cos(2.0 * s) - 3.0 * std::sin(3.0 * s);
    const double y = 22.0 * std::sin(s) + 5.5 * std::sin(2.0 * s) + 2.5 * std::cos(3.0 * s);
    return Vec2{x, y};
}

Vec2 circuit_tangent(double s) {
    const double eps = 1e-5;
    const Vec2 p1 = circuit_centerline(s + eps);
    const Vec2 p0 = circuit_centerline(s - eps);
    const double dx = (p1.x - p0.x) / (2.0 * eps);
    const double dy = (p1.y - p0.y) / (2.0 * eps);
    const double n = std::hypot(dx, dy);
    return Vec2{dx / n, dy / n};
}

}  // namespace

SyntheticDataset generate_fs_circuit_dataset(const SimConfig& cfg) {
    SyntheticDataset ds;

    // 1. Sample dense centerline and build arc-length lookup table.
    constexpr int kDenseN = 2000;
    std::vector<double> s_grid(kDenseN + 1, 0.0);
    std::vector<double> arc_grid(kDenseN + 1, 0.0);
    std::vector<Vec2> pts(kDenseN + 1);

    for (int i = 0; i <= kDenseN; ++i) {
        s_grid[i] = (2.0 * kPi * static_cast<double>(i)) / static_cast<double>(kDenseN);
        pts[i] = circuit_centerline(s_grid[i]);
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
        std::size_t idx = static_cast<std::size_t>(it - arc_grid.begin());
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

    // 2. Place left (Blue) and right (Yellow) cones along the closed circuit.
    const int num_pairs = std::max(12, static_cast<int>(std::round(track_len / cfg.cone_spacing)));
    int lm_id = 0;
    for (int i = 0; i < num_pairs; ++i) {
        const double arc = (static_cast<double>(i) / static_cast<double>(num_pairs)) * track_len;
        const double s = sample_param_at_arc(arc);
        const Vec2 c = circuit_centerline(s);
        const Vec2 tan = circuit_tangent(s);
        // Left normal = (-ty, tx), Right normal = (ty, -tx)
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

    // 3. Simulate ground-truth vehicle trajectory along the centerline over num_laps.
    std::mt19937 rng(cfg.seed);
    std::normal_distribution<double> n_v(0.0, cfg.sigma_v);
    std::normal_distribution<double> n_w(0.0, cfg.sigma_omega);
    std::normal_distribution<double> n_r(0.0, cfg.sigma_range);
    std::normal_distribution<double> n_b(0.0, cfg.sigma_bearing);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::poisson_distribution<int> clutter_pois(cfg.clutter_rate);
    std::uniform_real_distribution<double> clutter_r(cfg.min_range + 0.5, cfg.max_range);
    std::uniform_real_distribution<double> clutter_b(-cfg.half_fov, cfg.half_fov);

    const double total_arc = track_len * static_cast<double>(cfg.num_laps);
    double cur_arc = 0.0;
    double cur_time = 0.0;

    auto pose_at_arc = [&](double arc) -> Pose2D {
        const double s = sample_param_at_arc(arc);
        const Vec2 p = circuit_centerline(s);
        const Vec2 t = circuit_tangent(s);
        return Pose2D{p.x, p.y, std::atan2(t.y, t.x)};
    };

    Pose2D prev_pose = pose_at_arc(0.0);
    ds.initial_pose = prev_pose;

    while (cur_arc < total_arc) {
        // Gentle speed modulation around corners (higher curvature -> slower speed)
        const double s_now = sample_param_at_arc(cur_arc);
        const Vec2 t0 = circuit_tangent(s_now);
        const Vec2 t1 = circuit_tangent(s_now + 0.04);
        const double dtheta_approx = std::abs(wrap_angle(std::atan2(t1.y, t1.x) - std::atan2(t0.y, t0.x)));
        const double speed = std::max(5.0, cfg.nominal_speed * (1.0 - 1.4 * dtheta_approx));

        const double next_arc = cur_arc + speed * cfg.dt;
        const Pose2D next_pose = pose_at_arc(next_arc);

        const double dx = next_pose.x - prev_pose.x;
        const double dy = next_pose.y - prev_pose.y;
        const double true_v = std::hypot(dx, dy) / cfg.dt;
        const double true_w = wrap_angle(next_pose.theta - prev_pose.theta) / cfg.dt;

        SimStep step;
        step.time_s = cur_time;
        step.true_pose = next_pose;
        step.true_control = ControlInput{true_v, true_w, cfg.dt};
        step.noisy_control = ControlInput{
            std::max(0.0, true_v + n_v(rng)),
            true_w + cfg.omega_bias + n_w(rng),
            cfg.dt
        };

        // Generate range-bearing cone observations in vehicle frame at next_pose.
        for (const auto& lm : ds.true_landmarks) {
            const double rx = lm.x - next_pose.x;
            const double ry = lm.y - next_pose.y;
            const double range = std::hypot(rx, ry);
            if (range < cfg.min_range || range > cfg.max_range) {
                continue;
            }
            const double bearing = wrap_angle(std::atan2(ry, rx) - next_pose.theta);
            if (std::abs(bearing) > cfg.half_fov) {
                continue;
            }
            if (u01(rng) > cfg.detection_prob) {
                continue;
            }
            step.observations.push_back(ConeObservation{
                std::max(0.2, range + n_r(rng)),
                wrap_angle(bearing + n_b(rng)),
                lm.color,
                lm.id
            });
        }

        // Inject synthetic clutter (false-positive detections).
        const int n_clutter = clutter_pois(rng);
        for (int c = 0; c < n_clutter; ++c) {
            step.observations.push_back(ConeObservation{
                clutter_r(rng),
                clutter_b(rng),
                (u01(rng) < 0.5) ? ConeColor::Blue : ConeColor::Yellow,
                -1
            });
        }

        ds.steps.push_back(std::move(step));
        prev_pose = next_pose;
        cur_arc = next_arc;
        cur_time += cfg.dt;
    }

    return ds;
}

}  // namespace fs_slam
