"""Generate trajectory/map and JCBB ablation + Python-vs-C++ latency figures from benchmark CSVs."""

import argparse
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wrap_deg(rad_diff: np.ndarray) -> np.ndarray:
    wrapped = (rad_diff + np.pi) % (2.0 * np.pi) - np.pi
    return np.degrees(np.abs(wrapped))


def plot_trajectory_and_map(results_dir: str, out_dir: str) -> None:
    traj = load_csv(os.path.join(results_dir, "trajectory_nominal.csv"))
    lms = load_csv(os.path.join(results_dir, "landmarks_nominal.csv"))

    t = np.array([float(r["time_s"]) for r in traj])
    tx = np.array([float(r["true_x"]) for r in traj])
    ty = np.array([float(r["true_y"]) for r in traj])
    tyaw = np.array([float(r["true_yaw"]) for r in traj])

    dx = np.array([float(r["dr_x"]) for r in traj])
    dy = np.array([float(r["dr_y"]) for r in traj])
    dyaw = np.array([float(r["dr_yaw"]) for r in traj])

    nx = np.array([float(r["nn_x"]) for r in traj])
    ny = np.array([float(r["nn_y"]) for r in traj])
    nyaw = np.array([float(r["nn_yaw"]) for r in traj])

    jx = np.array([float(r["jcbb_x"]) for r in traj])
    jy = np.array([float(r["jcbb_y"]) for r in traj])
    jyaw = np.array([float(r["jcbb_yaw"]) for r in traj])

    err_dr = np.hypot(dx - tx, dy - ty)
    err_nn = np.hypot(nx - tx, ny - ty)
    err_jcbb = np.hypot(jx - tx, jy - ty)
    yaw_err_dr = wrap_deg(dyaw - tyaw)
    yaw_err_jcbb = wrap_deg(jyaw - tyaw)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(13.2, 5.4), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], hspace=0.34, wspace=0.25)

    # Panel A: 2D Track & Cone Map
    ax_map = fig.add_subplot(gs[:, 0])
    color_map = {0: "#1f77b4", 1: "#d4a017", 2: "#e66101"}

    for c_id, label in [(0, "Blue cones (true)"), (1, "Yellow cones (true)"), (2, "Orange start/finish gate")]:
        pts = [(float(r["x"]), float(r["y"])) for r in lms if r["kind"] == "true" and int(r["color"]) == c_id]
        if pts:
            arr = np.array(pts)
            sz = 46 if c_id == 2 else 26
            ax_map.scatter(arr[:, 0], arr[:, 1], s=sz, facecolors="none", edgecolors=color_map[c_id],
                           linewidths=1.2, label=label, zorder=2)

    est_pts = np.array([(float(r["x"]), float(r["y"]), int(r["color"])) for r in lms if r["kind"] == "ekf_jcbb"])
    if len(est_pts) > 0:
        est_colors = [color_map[int(c)] for c in est_pts[:, 2]]
        ax_map.scatter(est_pts[:, 0], est_pts[:, 1], s=14, c=est_colors, marker="x",
                       linewidths=1.1, label="EKF-JCBB mapped cones", zorder=3)

    ax_map.plot(tx, ty, color="#111111", lw=2.0, label="Ground truth", zorder=4)
    ax_map.plot(dx, dy, color="#c0392b", lw=1.3, ls="--", alpha=0.85, label="Dead reckoning (IMU)", zorder=3)
    ax_map.plot(jx, jy, color="#1b9e77", lw=1.6, label="EKF-SLAM (Hybrid JCBB + Prune)", zorder=5)
    ax_map.scatter([0.0], [0.0], c="#000000", s=50, marker="s", zorder=6, label="Start / Origin (0, 0)")

    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_xlabel("X [m] (rear-axle ENU)")
    ax_map.set_ylabel("Y [m] (rear-axle ENU)")
    ax_map.set_title("Nominal 2-Lap Synthetic Circuit: Trajectory & Cone Map")
    ax_map.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.6,
                  frameon=True, framealpha=0.95, ncol=2)

    # Panel B (top-right): Position error over time
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_pos.plot(t, err_dr, color="#c0392b", ls="--", lw=1.3, label=f"Dead reckoning (RMSE {np.sqrt(np.mean(err_dr**2)):.2f} m)")
    ax_pos.plot(t, err_nn, color="#7570b3", lw=1.2, alpha=0.85, label=f"EKF-NN (RMSE {np.sqrt(np.mean(err_nn**2)):.2f} m)")
    ax_pos.plot(t, err_jcbb, color="#1b9e77", lw=1.5, label=f"EKF-JCBB+Prune (RMSE {np.sqrt(np.mean(err_jcbb**2)):.2f} m)")
    ax_pos.axvline(t[-1] * 0.5, color="#555555", ls=":", lw=1.0)
    ax_pos.text(t[-1] * 0.52, ax_pos.get_ylim()[1] * 0.62, "Lap 2", fontsize=8.2, color="#444444")
    ax_pos.set_ylabel("Position error [m]")
    ax_pos.set_title("Position & Heading Error Over 2 Laps (Nominal)")
    ax_pos.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel C (bottom-right): Heading error over time
    ax_yaw = fig.add_subplot(gs[1, 1], sharex=ax_pos)
    ax_yaw.plot(t, yaw_err_dr, color="#c0392b", ls="--", lw=1.3, label=f"Dead reckoning (RMSE {np.sqrt(np.mean(yaw_err_dr**2)):.2f} deg)")
    ax_yaw.plot(t, yaw_err_jcbb, color="#1b9e77", lw=1.5, label=f"EKF-JCBB+Prune (RMSE {np.sqrt(np.mean(yaw_err_jcbb**2)):.2f} deg)")
    ax_yaw.axvline(t[-1] * 0.5, color="#555555", ls=":", lw=1.0)
    ax_yaw.set_xlabel("Time [s]")
    ax_yaw.set_ylabel("|Heading error| [deg]")
    ax_yaw.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.savefig(os.path.join(out_dir, "trajectory_and_map.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_latency(results_dir: str, out_dir: str) -> None:
    sweep = load_csv(os.path.join(results_dir, "ablation_sweep.csv"))
    lat_comp = load_csv(os.path.join(results_dir, "latency_comparison.csv"))
    lat_steps = load_csv(os.path.join(results_dir, "latency_steps_nominal.csv"))

    regimes = ["low_noise", "nominal", "high_noise", "stress_clutter"]
    regime_labels = ["Low Noise", "Nominal", "High Noise", "Stress Clutter"]

    def get_val(reg: str, method: str, key: str) -> float:
        for row in sweep:
            if row["regime"] == reg and row["method"] == method:
                return float(row[key])
        return 0.0

    lm_rmse_nn = [get_val(r, "ekf_nn", "landmark_rmse_m") for r in regimes]
    lm_rmse_jc = [get_val(r, "ekf_jcbb_prune", "landmark_rmse_m") for r in regimes]
    ratio_nn = [get_val(r, "ekf_nn", "mapped_landmarks") / get_val(r, "ekf_nn", "true_landmarks") for r in regimes]
    ratio_jc = [get_val(r, "ekf_jcbb_prune", "mapped_landmarks") / get_val(r, "ekf_jcbb_prune", "true_landmarks") for r in regimes]

    py_row = next(r for r in lat_comp if r["impl"] == "python_numpy")
    cpp_row = next(r for r in lat_comp if r["impl"] == "cpp17_O3")

    steps = np.array([int(r["step"]) for r in lat_steps])
    cpp_us = np.array([float(r["cpp_step_us"]) for r in lat_steps])
    py_us = np.array([float(r["py_step_us"]) for r in lat_steps])
    n_lms = np.array([int(r["num_landmarks"]) for r in lat_steps])

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4), dpi=180)
    x = np.arange(len(regimes))
    w = 0.36

    # Panel 1: Landmark RMSE ablation (NN vs Hybrid JCBB + Pruning)
    ax = axes[0]
    b1 = ax.bar(x - w / 2, lm_rmse_nn, width=w, color="#7570b3", label="EKF-NN (no pruning)")
    b2 = ax.bar(x + w / 2, lm_rmse_jc, width=w, color="#1b9e77", label="EKF-JCBB (d=8) + Prune")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels, rotation=12)
    ax.set_ylabel("Landmark Map RMSE [m]")
    ax.set_title("Map Accuracy: NN vs. Hybrid JCBB + Pruning")
    ax.set_ylim(0, max(lm_rmse_nn) * 1.22)
    ax.legend(fontsize=8.0, frameon=True)

    # Panel 2: Mapped / True landmark ratio (duplicate bloat control)
    ax = axes[1]
    b1 = ax.bar(x - w / 2, ratio_nn, width=w, color="#d95f02", label="EKF-NN (no pruning)")
    b2 = ax.bar(x + w / 2, ratio_jc, width=w, color="#1b9e77", label="EKF-JCBB (d=8) + Prune")
    ax.axhline(1.0, color="#222222", ls="--", lw=1.0, label="Ideal 1.0x (exact map size)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}x", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels, rotation=12)
    ax.set_ylabel("Mapped / True Cone Count Ratio")
    ax.set_title("Duplicate Landmark Control Across Regimes")
    ax.set_ylim(0, max(ratio_nn) * 1.18)
    ax.legend(fontsize=7.8, frameon=True)

    # Panel 3: Real measured Python NumPy vs C++17 (-O3) per-step latency
    ax = axes[2]
    ax.plot(steps, py_us, color="#e66101", lw=0.85, alpha=0.85,
            label=f"Python NumPy (p50={float(py_row['p50_us']):.0f} us, p99={float(py_row['p99_us']):.0f} us)")
    ax.plot(steps, cpp_us, color="#1f78b4", lw=0.95, alpha=0.95,
            label=f"C++17 -O3 (p50={float(cpp_row['p50_us']):.0f} us, p99={float(cpp_row['p99_us']):.0f} us)")
    ax.axhline(50000.0, color="#c0392b", ls=":", lw=1.1, label="20 Hz budget (50,000 us)")
    ax.set_yscale("log")
    ax.set_xlabel(f"Step index (final map N={n_lms[-1]} cones)")
    ax.set_ylabel("Per-step wall time [us] (log scale)")
    speedup = float(cpp_row["speedup_vs_python_p50"])
    ax.set_title(f"Python vs. C++17 (-O3) Latency ({speedup:.1f}x p50 speedup)")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "jcbb_ablation_and_latency.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot EKF-SLAM benchmark figures.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="docs/figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    plot_trajectory_and_map(args.results_dir, args.out_dir)
    plot_ablation_and_latency(args.results_dir, args.out_dir)
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
