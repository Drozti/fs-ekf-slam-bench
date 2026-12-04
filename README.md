# fs-ekf-slam-bench

[![CI](https://github.com/Drozti/fs-ekf-slam-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Drozti/fs-ekf-slam-bench/actions/workflows/ci.yml)

2D EKF-SLAM and hybrid JCBB cone data-association benchmark on a synthetic closed-loop Formula Student circuit, implemented with bit-level algorithmic parity in standalone Python (NumPy) and dependency-free C++17 (`-O3`).

## Mathematical Formulation

### State and Rear-Axle Motion Model (`4 + 2N`)

The joint state stacks the rear-axle vehicle state and `N` 2D cone landmarks:

```text
x = [x, y, v, yaw, lx_0, ly_0, ..., lx_{N-1}, ly_{N-1}]^T  in R^{4 + 2N}
```

At IMU step `dt` with gravity-compensated longitudinal acceleration `a = a_x - g_x` and yaw rate `w`:

- Stationary clamp: if `|v| < 0.004 m/s` and `|w| < 0.04 rad/s`, set `v = 0`, `w = 0`, and clamp `a >= 0`.
- Midpoint heading integration: `yaw_mid = wrap(yaw + 0.5 * w * dt)`, `x' = x + v cos(yaw_mid) dt`, `y' = y + v sin(yaw_mid) dt`, `v' = max(0, v + a dt)`, `yaw' = wrap(yaw + w dt)`.
- Block-sparse `O(N)` covariance propagation exploits static landmarks (`F = diag(F_robot, I_{2N})`):

```text
P_rr <- 0.5 * (F_r P_rr F_r^T + Q_r max(dt, 1e-3) + sym)
P_rl <- F_r P_rl,   P_lr <- P_rl^T
```

### Multi-Sensor Updates and Lever-Arm Geometry

- **IMU yaw**: rank-1 exact simplification of the Joseph form with `H = e_3`, `S = P_{3,3} + R_yaw`, `K = P_{:,3} / S`, `P <- P - (P_{:,3} P_{:,3}^T) / S`.
- **GNSS (local tangent-plane ENU)**: projects `(lat, lon)` around `(lat0, lon0)`, shifts the antenna lever-arm (`lr = 0.79 m` forward of the rear axle) via `x_rear = x_raw - lr (cos(yaw) - 1)`, `y_rear = y_raw - lr sin(yaw)`, applies a 2-DOF `chi2 = 4.605` (90%) Mahalanobis outlier gate, and updates `P` with the expanded `O(N^2)` Joseph form `P - K(HP) - (PH^T)K^T + K S K^T`.
- **Camera-frame polar cones (`d_cam = 0.71 m`)**: detections remain in polar coordinates `(r_c, b_c, color)` from the camera lens `(x_c, y_c) = (x + d_cam cos(yaw), y + d_cam sin(yaw))`. The sparse 2x5 Jacobian on columns `[0, 1, 3, 4+2j, 5+2j]` includes exact lever-arm heading derivatives:

```text
dr/dyaw = (dx * d_cam sin(yaw) - dy * d_cam cos(yaw)) / r
db/dyaw = (-dx * d_cam cos(yaw) - dy * d_cam sin(yaw)) / r^2 - 1
```

Landmark initialization propagates both robot pose uncertainty and polar sensor noise (`P_ll = G_x P_rr G_x^T + G_z R_lm G_z^T`). Every update uses the expanded `O(N^2)` Joseph covariance form with numerical symmetrization, verified positive semi-definite via Cholesky factorization.

### Hybrid JCBB Data Association and Covariance-Trace Pruning

1. **Individual Compatibility Matrix (ICM)**: hard color gating (`Blue`, `Yellow`, `Orange`) plus 2-DOF `chi2 = 9.21` (99%) Mahalanobis gating propagating the full joint innovation covariance `S = H_r P_rr H_r^T + H_m P_mm H_m^T + H_r P_rm H_m^T + H_m P_mr H_r^T + R_assoc`.
2. **Hybrid solver**: locks unambiguous 1-to-1 trivial matches first, sorts remaining ambiguous observations by minimum Mahalanobis distance, solves the top `MAX_JCBB_DEPTH = 8` observations via recursive branch-and-bound maximizing match cardinality and minimizing cumulative Mahalanobis cost under strict mutual exclusion, and resolves any overflow beyond depth 8 greedily under mutual exclusion.
3. **Duplicate pruning**: post-update pairwise pass removes duplicates closer than `0.8 m` (any color) or `1.3 m` (same color), retaining whichever landmark has the smaller 2x2 position covariance trace `P_{xx} + P_{yy}`. Orange start/finish gate cones (placed `0.56 m` apart on the circuit) are explicitly excluded from pruning.

## Benchmark Results

Evaluated over 2 laps (~470 m, 899 steps at 20 Hz IMU/camera, 5 Hz GNSS, 80 cones including 4 orange gate cones; 102 cones in `stress_clutter`). Measured with MinGW `g++ 6.3.0 -O3` (`QueryPerformanceCounter`) and Python 3.11 / NumPy (`perf_counter_ns`) on the exact same replay stream.

### Ablation Across Noise and Clutter Regimes (C++17 `-O3`)

| Regime | Method | Pos RMSE (m) | Yaw RMSE (deg) | Final Err (m) | Map RMSE (m) | Mapped / True | Pruned | p50 (us) | p95 (us) | p99 (us) | PSD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `low_noise` | Dead reckoning | 1.637 | 2.165 | 2.314 | — | 0 / 80 | 0 | — | — | — | YES |
| `low_noise` | EKF-NN | 0.184 | 0.617 | 0.023 | 0.391 | 88 / 80 | 0 | 233.7 | 446.2 | 697.2 | YES |
| `low_noise` | EKF-JCBB + Prune | 0.184 | 0.622 | 0.043 | 0.276 | 82 / 80 | 4 | 466.9 | 970.6 | 1118.6 | YES |
| `nominal` | Dead reckoning | 7.243 | 11.083 | 12.436 | — | 0 / 80 | 0 | — | — | — | YES |
| `nominal` | EKF-NN | 0.383 | 1.464 | 0.051 | 0.944 | 112 / 80 | 0 | 407.6 | 1115.8 | 1731.5 | YES |
| `nominal` | EKF-JCBB + Prune | 0.361 | 1.367 | 0.113 | 0.289 | 81 / 80 | 31 | 514.2 | 1188.7 | 2166.6 | YES |
| `high_noise` | Dead reckoning | 12.744 | 20.908 | 23.535 | — | 0 / 80 | 0 | — | — | — | YES |
| `high_noise` | EKF-NN | 1.118 | 2.273 | 0.163 | 0.565 | 137 / 80 | 0 | 575.3 | 1388.7 | 1892.9 | YES |
| `high_noise` | EKF-JCBB + Prune | 1.078 | 2.291 | 0.074 | 0.341 | 80 / 80 | 60 | 450.4 | 963.3 | 1240.8 | YES |
| `stress_clutter` | Dead reckoning | 6.892 | 9.573 | 16.598 | — | 0 / 102 | 0 | — | — | — | YES |
| `stress_clutter` | EKF-NN | 0.745 | 2.617 | 0.202 | 1.010 | 299 / 102 | 0 | 3312.9 | 8857.6 | 12403.0 | YES |
| `stress_clutter` | EKF-JCBB + Prune | 0.731 | 2.371 | 0.142 | 0.908 | 132 / 102 | 258 | 1322.4 | 3019.4 | 4118.4 | YES |

Under `nominal`, Hybrid JCBB + pruning cuts landmark map RMSE from `0.944 m` to `0.289 m` and holds map cardinality at `81 / 80` vs. `112 / 80` for NN. Under `stress_clutter` (28% split detections, 3.8 m cone spacing), preventing duplicate map bloat (`132` vs. `299` cones) also makes Hybrid JCBB `2.5x` faster at p50 (`1.32 ms` vs. `3.31 ms`) than NN because `O(N^2)` covariance updates scale quadratically with spurious landmarks.

### Python NumPy vs. C++17 (`-O3`) Parity and Per-Step Latency (`nominal`, 899 steps, `dim = 166`)

| Implementation | Mean (us) | p50 (us) | p95 (us) | p99 (us) | Max (us) | p50 Speedup | Max `\|x_py - x_cpp\|` | Max `\|diag(P_py - P_cpp)\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python 3.11 + NumPy (`python_ekf/`) | 11867.3 | 11602.4 | 23142.2 | 27342.2 | 56669.4 | 1.00x | `1.925e-10` | `1.082e-12` |
| C++17 `-O3` (`src/` + `include/`) | 567.8 | 514.2 | 1188.7 | 2166.6 | 13534.3 | **22.56x** | `1.925e-10` | `1.082e-12` |

Both implementations stay below the 20 Hz (`50,000 us`) frame budget at p99, though Python NumPy briefly spikes past `50 ms` (`56.7 ms` max) during full-map frames whereas C++17 stays at `2.17 ms` p99.

![Nominal trajectory and cone map](docs/figures/trajectory_and_map.png)

![JCBB ablation and Python vs C++ latency](docs/figures/jcbb_ablation_and_latency.png)

## Repository Layout

- `include/fs_slam/`, `src/`: dependency-free C++17 core (`math_types`, `timer`, `circuit`, `jcbb`, `ekf_slam`, `metrics`, `bench_main`).
- `tests/test_ekf_slam.cpp`: C++17 unit tests (stationary clamp, `O(N)` predict vs. dense, finite-difference lever-arm Jacobians, GNSS ENU + gating, JCBB mutual exclusion & depth-8 overflow, covariance-trace pruning & orange exclusion, end-to-end convergence).
- `python_ekf/`: standalone Python NumPy port (`ekf_slam.py`, `jcbb.py`), replay parity/latency harness (`benchmark_python.py`), and `unittest` suite (`test_ekf_and_parity.py`).
- `ros2_node/`: optional `rclcpp::Node` wrapper skeleton (`FS_SLAM_BUILD_ROS2`) matching the `4 + 2N` IMU + NavSatFix + camera cone interface.
- `scripts/plot_benchmark.py`: regenerates figures in `docs/figures/` from CSV outputs in `results/`.

## Build and Run

### CMake (Linux / macOS / Windows)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/fs_slam_bench --out-dir results --export-replay /tmp/fs_slam_replay.json
```

### Direct MinGW g++ (Windows PowerShell)

```powershell
$env:PATH = "C:\MinGW\bin;" + $env:PATH
mkdir build -Force | Out-Null
g++ -O3 -std=c++1z -Wall -Wextra -Wpedantic -Iinclude src/circuit.cpp src/jcbb.cpp src/ekf_slam.cpp tests/test_ekf_slam.cpp -o build/fs_slam_tests.exe
g++ -O3 -std=c++1z -Wall -Wextra -Wpedantic -Iinclude src/circuit.cpp src/jcbb.cpp src/ekf_slam.cpp src/bench_main.cpp -o build/fs_slam_bench.exe
.\build\fs_slam_tests.exe
.\build\fs_slam_bench.exe --out-dir results --export-replay "$env:TEMP\fs_slam_replay.json"
```

### Python Unit Tests, C++/Python Parity, and Figures

```bash
python -m unittest discover -s python_ekf -v
python -m python_ekf.benchmark_python --replay /tmp/fs_slam_replay.json --out-dir results
python scripts/plot_benchmark.py --results-dir results --out-dir docs/figures
```

## Limitations

- **No tentative landmark buffer**: unmatched detections beyond the `1.3 m` same-color proximity guard are immediately augmented into the state vector. Under heavy isolated false-positive clutter far from real cones, stray landmarks would persist until pruned or evicted by an external tracker.
- **2D planar kinematics**: roll, pitch dynamics, lateral tire slip, and wheel-speed odometry fusion are omitted; gravity compensation assumes IMU orientation accurately tracks pitch.
- **Dense `O(N^2)` covariance updates**: adequate for autocross/trackdrive maps (`N ~ 80-150` cones), but larger environments would require a sparse information filter (SEIF) or factor-graph backend.
- **Synthetic sensor model**: perception double-detections and GNSS multipath outliers are generated synthetically rather than replayed from vehicle logs.

## License

MIT — see [LICENSE](LICENSE).
