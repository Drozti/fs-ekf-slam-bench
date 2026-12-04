"""Replay C++ benchmark stream through Python NumPy EKF-SLAM to verify exact parity and measure latency speedup."""

import argparse
import csv
import json
import os
import time
import numpy as np

from .ekf_slam import EkfConfig, EkfSlam


def run_replay_parity_and_latency(replay_json: str, out_dir: str) -> dict:
    with open(replay_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    cfg = EkfConfig()
    ekf = EkfSlam(cfg)
    ekf.reset(tuple(data["initial_state"]), lat0_deg=data["lat0_deg"], lon0_deg=data["lon0_deg"])

    steps = data["steps"]
    py_lat_us = []
    step_lms = []
    step_obs = []

    for st in steps:
        obs = [(float(o[0]), float(o[1]), int(o[2])) for o in st["obs"]]
        t0 = time.perf_counter_ns()
        ekf.predict(float(st["dt"]), float(st["ax"]), float(st["w"]), float(st["gx"]))
        ekf.update_yaw_only(float(st["yaw"]))
        if int(st["gps_v"]) == 1:
            ekf.update_gps_latlon(float(st["lat"]), float(st["lon"]))
        ekf.process_observations(obs)
        t1 = time.perf_counter_ns()
        py_lat_us.append((t1 - t0) * 1e-3)
        step_lms.append(ekf.landmark_count())
        step_obs.append(len(obs))

    cpp_state = np.array(data["cpp_final_state"], dtype=np.float64)
    py_state = ekf.x_est[:, 0]
    cpp_p_diag = np.array(data["cpp_final_P_diag"], dtype=np.float64)
    py_p_diag = np.diag(ekf.P_est)

    state_len_match = (len(cpp_state) == len(py_state))
    max_state_diff = float(np.max(np.abs(cpp_state - py_state))) if state_len_match else float("inf")
    max_p_diag_diff = float(np.max(np.abs(cpp_p_diag - py_p_diag))) if state_len_match else float("inf")

    cpp_lat = np.array(data["cpp_latency_us"], dtype=np.float64)
    py_lat = np.array(py_lat_us, dtype=np.float64)

    def summarize(arr: np.ndarray) -> dict:
        return {
            "mean_us": float(np.mean(arr)),
            "p50_us": float(np.percentile(arr, 50)),
            "p95_us": float(np.percentile(arr, 95)),
            "p99_us": float(np.percentile(arr, 99)),
            "max_us": float(np.max(arr)),
        }

    cpp_s = summarize(cpp_lat)
    py_s = summarize(py_lat)

    os.makedirs(out_dir, exist_ok=True)
    comp_path = os.path.join(out_dir, "latency_comparison.csv")
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["impl", "mean_us", "p50_us", "p95_us", "p99_us", "max_us", "speedup_vs_python_p50"])
        w.writerow([
            "python_numpy",
            f"{py_s['mean_us']:.4f}",
            f"{py_s['p50_us']:.4f}",
            f"{py_s['p95_us']:.4f}",
            f"{py_s['p99_us']:.4f}",
            f"{py_s['max_us']:.4f}",
            "1.00",
        ])
        speedup_p50 = py_s["p50_us"] / max(cpp_s["p50_us"], 1e-9)
        w.writerow([
            "cpp17_O3",
            f"{cpp_s['mean_us']:.4f}",
            f"{cpp_s['p50_us']:.4f}",
            f"{cpp_s['p95_us']:.4f}",
            f"{cpp_s['p99_us']:.4f}",
            f"{cpp_s['max_us']:.4f}",
            f"{speedup_p50:.2f}",
        ])

    # Augment per-step latency CSV with Python timings
    steps_path = os.path.join(out_dir, "latency_steps_nominal.csv")
    with open(steps_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "num_landmarks", "num_obs", "cpp_step_us", "py_step_us"])
        for k in range(len(steps)):
            w.writerow([k, step_lms[k], step_obs[k], f"{cpp_lat[k]:.4f}", f"{py_lat[k]:.4f}"])

    summary = {
        "steps": len(steps),
        "state_len_match": state_len_match,
        "state_dim": int(len(py_state)),
        "max_state_diff": max_state_diff,
        "max_p_diag_diff": max_p_diag_diff,
        "python": py_s,
        "cpp17": cpp_s,
        "speedup_p50": float(py_s["p50_us"] / max(cpp_s["p50_us"], 1e-9)),
        "speedup_p95": float(py_s["p95_us"] / max(cpp_s["p95_us"], 1e-9)),
        "speedup_p99": float(py_s["p99_us"] / max(cpp_s["p99_us"], 1e-9)),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Python/C++ EKF-SLAM parity and compare per-step latency.")
    parser.add_argument("--replay", required=True, help="Path to replay JSON exported by fs_slam_bench.")
    parser.add_argument("--out-dir", default="results", help="Output directory for latency_comparison.csv.")
    parser.add_argument("--tol", type=float, default=1e-9, help="Maximum allowed state/covariance parity error.")
    args = parser.parse_args()

    res = run_replay_parity_and_latency(args.replay, args.out_dir)
    print(f"Parity check ({res['steps']} steps, state_dim={res['state_dim']}):")
    print(f"  max |x_py - x_cpp|       = {res['max_state_diff']:.3e}")
    print(f"  max |diag(P_py - P_cpp)| = {res['max_p_diag_diff']:.3e}")
    print("Per-step latency (us):")
    print(
        f"  Python NumPy : p50={res['python']['p50_us']:.2f}  p95={res['python']['p95_us']:.2f}  "
        f"p99={res['python']['p99_us']:.2f}  mean={res['python']['mean_us']:.2f}"
    )
    print(
        f"  C++17 (-O3)  : p50={res['cpp17']['p50_us']:.2f}  p95={res['cpp17']['p95_us']:.2f}  "
        f"p99={res['cpp17']['p99_us']:.2f}  mean={res['cpp17']['mean_us']:.2f}"
    )
    print(
        f"  Speedup (C++ vs Python): p50={res['speedup_p50']:.2f}x  "
        f"p95={res['speedup_p95']:.2f}x  p99={res['speedup_p99']:.2f}x"
    )

    if (not res["state_len_match"]) or res["max_state_diff"] > args.tol or res["max_p_diag_diff"] > args.tol:
        raise SystemExit(
            f"Parity violation: max_state_diff={res['max_state_diff']:.3e}, "
            f"max_p_diag_diff={res['max_p_diag_diff']:.3e} (tol={args.tol:.1e})"
        )


if __name__ == "__main__":
    main()
