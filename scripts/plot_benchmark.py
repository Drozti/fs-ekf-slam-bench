"""Generate publication-quality diagnostic plots from fs_slam_bench CSV outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_trajectory_and_map(results_dir: Path, out_dir: Path) -> None:
    traj = load_csv(results_dir / "trajectory_nominal.csv")
    lms = load_csv(results_dir / "landmarks_nominal.csv")

    t = np.array([float(r["time_s"]) for r in traj])
    tx = np.array([float(r["true_x"]) for r in traj])
    ty = np.array([float(r["true_y"]) for r in traj])
    dx = np.array([float(r["dr_x"]) for r in traj])
    dy = np.array([float(r["dr_y"]) for r in traj])
    ex = np.array([float(r["ekf_x"]) for r in traj])
    ey = np.array([float(r["ekf_y"]) for r in traj])
    ekf_err = np.array([float(r["ekf_err_m"]) for r in traj])
    dr_err = np.array([float(r["dr_err_m"]) for r in traj])

    true_blue = [(float(r["x"]), float(r["y"])) for r in lms if r["kind"] == "true" and r["color"] == "0"]
    true_yel = [(float(r["x"]), float(r["y"])) for r in lms if r["kind"] == "true" and r["color"] == "1"]
    est_pts = [(float(r["x"]), float(r["y"])) for r in lms if r["kind"] == "est"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: 2D circuit map & trajectories
    if true_blue:
        bx, by = zip(*true_blue)
        ax1.scatter(bx, by, s=26, c="#1f77b4", marker="^", alpha=0.85, label="True Blue Cones")
    if true_yel:
        yx, yy = zip(*true_yel)
        ax1.scatter(yx, yy, s=26, c="#d4a017", marker="^", alpha=0.85, label="True Yellow Cones")
    if est_pts:
        mx, my = zip(*est_pts)
        ax1.scatter(mx, my, s=42, facecolors="none", edgecolors="#2ca02c", linewidths=1.1, label="EKF Mapped Cones")

    ax1.plot(tx, ty, color="#111111", lw=1.8, label="Ground Truth (2 laps)")
    ax1.plot(dx, dy, color="#d62728", lw=1.3, ls="--", alpha=0.85, label="Dead Reckoning (Odom+IMU)")
    ax1.plot(ex, ey, color="#0066cc", lw=1.6, label="EKF-SLAM (Mahalanobis NN)")
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("X [m]")
    ax1.set_ylabel("Y [m]")
    ax1.set_title("Synthetic Formula Student Closed-Loop Circuit (2 Laps)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5, framealpha=0.92)

    # Right panel: Position error over time
    ax2.plot(t, dr_err, color="#d62728", lw=1.6, ls="--", label=f"Dead Reckoning (RMSE={np.sqrt(np.mean(dr_err**2)):.2f} m)")
    ax2.plot(t, ekf_err, color="#0066cc", lw=1.8, label=f"EKF-SLAM (RMSE={np.sqrt(np.mean(ekf_err**2)):.2f} m)")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Euclidean Position Error [m]")
    ax2.set_title("Localization Error Over 2 Laps (Loop Closure Drift Control)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "trajectory_and_map.png", dpi=160)
    plt.close(fig)


def plot_noise_sweep_and_latency(results_dir: Path, out_dir: Path) -> None:
    sweep = load_csv(results_dir / "noise_sweep.csv")
    lat = load_csv(results_dir / "latency_nominal.csv")

    names = [r["scenario"] for r in sweep]
    dr_rmse = [float(r["dr_pos_rmse_m"]) for r in sweep]
    ekf_rmse = [float(r["ekf_pos_rmse_m"]) for r in sweep]
    lm_rmse = [float(r["landmark_rmse_m"]) for r in sweep]
    lat_us = np.array([float(r["latency_us"]) for r in lat])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    x = np.arange(len(names))
    w = 0.27
    ax1.bar(x - w, dr_rmse, width=w, color="#d62728", alpha=0.85, label="Dead Reckoning RMSE [m]")
    ax1.bar(x, ekf_rmse, width=w, color="#0066cc", alpha=0.90, label="EKF-SLAM Pose RMSE [m]")
    ax1.bar(x + w, lm_rmse, width=w, color="#2ca02c", alpha=0.85, label="EKF-SLAM Map RMSE [m]")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=10)
    ax1.set_ylabel("RMSE [m]")
    ax1.set_title("Localization & Map RMSE vs Sensor Noise / Clutter")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=8.8)

    # Latency histogram (clip extreme OS scheduling spikes above 99.5th pct for visual clarity)
    p50, p95, p99 = np.percentile(lat_us, [50, 95, 99])
    hi = max(p99 * 1.35, 10.0)
    clipped = lat_us[lat_us <= hi]
    ax2.hist(clipped, bins=40, color="#3b6ea5", alpha=0.82, edgecolor="white", linewidth=0.4)
    ax2.axvline(p50, color="#111111", ls="-", lw=1.6, label=f"p50 = {p50:.1f} us")
    ax2.axvline(p95, color="#ff7f0e", ls="--", lw=1.6, label=f"p95 = {p95:.1f} us")
    ax2.axvline(p99, color="#d62728", ls=":", lw=1.8, label=f"p99 = {p99:.1f} us")
    ax2.set_xlabel("Per-Step C++ Latency [microseconds]")
    ax2.set_ylabel("Step Count")
    ax2.set_title("C++17 EKF-SLAM Per-Step Latency Distribution (Nominal, 20 Hz)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "noise_sweep_and_latency.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot fs-ekf-slam-bench CSV results.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_trajectory_and_map(args.results_dir, args.out_dir)
    plot_noise_sweep_and_latency(args.results_dir, args.out_dir)
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
