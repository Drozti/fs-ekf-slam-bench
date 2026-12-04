# fs-ekf-slam-bench

Standalone C++17 implementation and benchmark of 2D EKF-SLAM with Mahalanobis data association on a synthetic Formula Student cone track. Includes a NumPy reference implementation, plotting script, unit tests, and an optional ROS 2 node wrapper.

## Implementation

The core library (`include/fs_slam/`, `src/`) has no external dependencies.

- **Motion model:** midpoint RK2 bicycle-like kinematics driven by wheel speed and IMU yaw rate. Cross-covariance propagation exploits sparsity ($P_{rm} \leftarrow G_x P_{rm}$) in $O(N)$ per step.
- **Observation update:** analytical range-bearing Jacobians ($H_r \in \mathbb{R}^{2\times 3}$, $H_m \in \mathbb{R}^{2\times 2}$) with Joseph-form covariance update written via $A = P H^T \in \mathbb{R}^{D\times 2}$:
  $$P \leftarrow P - K A^T - A K^T + K S K^T$$
  This runs in $O(D^2)$ instead of $O(D^3)$ and preserves symmetry and positive semi-definiteness (checked with Cholesky at the end of each run).
- **Data association:** color-consistent nearest-neighbor gating at $\chi^2_{2, 0.95} = 5.991$, ambiguity check against the second-closest candidate, and a 3-hit tentative landmark buffer to drop single-frame false positives.
- **Timing:** `QueryPerformanceCounter` on Windows (older MinGW `steady_clock` quantizes to coarse ticks) and `std::chrono::steady_clock` on Linux/macOS.

## Benchmarks

Run on a 2-lap synthetic circuit (~236 m perimeter, 68 blue/yellow cones, 20 Hz / 50 ms step budget) compiled with MinGW GCC 6.3.0 (`-O3 -std=c++1z`):

| Scenario | Noise | Clutter/frame | DR RMSE (m) | EKF RMSE (m) | Hdg RMSE (deg) | Map RMSE (m) | Landmarks | p50 (us) | p95 (us) | p99 (us) | PSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `low_noise` | 0.5x | 0.05 | 2.320 | 0.457 | 0.75 | 0.382 | 68/68 | 358.4 | 911.2 | 1233.3 | PASS |
| `nominal` | 1.0x | 0.10 | 3.959 | 1.581 | 2.31 | 1.167 | 68/68 | 305.7 | 866.8 | 1221.2 | PASS |
| `high_noise` | 1.5x | 0.25 | 7.143 | 0.741 | 1.15 | 0.650 | 68/68 | 337.0 | 799.1 | 1057.8 | PASS |
| `stress_clutter` | 2.0x | 0.50 | 6.228 | 5.918 | 12.10 | 2.187 | 69/68 | 389.6 | 950.8 | 1265.5 | PASS |

In the nominal run (with a 0.004 rad/s uncalibrated IMU yaw bias), final lap-2 position error drops from 6.959 m (dead reckoning) to 0.177 m, with all 68 cones mapped and ~0.31 ms median step time ($D = 139$).

At `stress_clutter` (2x noise, 0.50 false positives per frame), single-hypothesis nearest-neighbor association mis-associates near loop closure (EKF RMSE 5.918 m). Fixing that regime requires joint compatibility (JCBB) or a factor-graph backend (e.g. GTSAM/iSAM2).

![Trajectory and map error](docs/figures/trajectory_and_map.png)

![Noise sweep and step latency](docs/figures/noise_sweep_and_latency.png)

## Layout

- `include/fs_slam/`, `src/`: C++17 EKF-SLAM core, synthetic circuit generator, and benchmark driver
- `tests/test_ekf_slam.cpp`: 16 standalone C++ tests (Jacobians, PSD, loop closure, clutter rejection)
- `python_ref/`: NumPy reference filter and parity checks
- `scripts/plot_benchmark.py`: generates the plots in `docs/figures/`
- `ros2_node/`: optional `rclcpp::Node` wrapper (`FS_SLAM_BUILD_ROS2=ON`)

## Build and run

With CMake:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
mkdir -p results
./build/fs_slam_bench --out-dir results
```

Without CMake (`g++` directly):

```bash
g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Iinclude src/circuit.cpp src/ekf_slam.cpp tests/test_ekf_slam.cpp -o build/fs_slam_tests
./build/fs_slam_tests

g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -Iinclude src/circuit.cpp src/ekf_slam.cpp src/bench_main.cpp -o build/fs_slam_bench
./build/fs_slam_bench --out-dir results
```

Python reference tests and plots (`py` instead of `python` on Windows):

```bash
python -m unittest discover -s python_ref -v
python scripts/plot_benchmark.py --results-dir results --out-dir docs/figures
```

## License

MIT ([LICENSE](LICENSE)).
