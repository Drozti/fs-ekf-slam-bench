"""Unit tests for standalone Python NumPy EKF-SLAM, Hybrid JCBB, and optional C++17 parity."""

import os
import subprocess
import tempfile
import unittest
import numpy as np

from python_ekf.benchmark_python import run_replay_parity_and_latency
from python_ekf.ekf_slam import (
    BLUE,
    ORANGE,
    YELLOW,
    EkfConfig,
    EkfSlam,
    gravity_x_from_quaternion,
    normalize_angle,
    quaternion_to_yaw,
)
from python_ekf.jcbb import AssocConfig, solve_data_association


class TestPythonEkfSlamAndJcbb(unittest.TestCase):
    def test_quaternion_and_angle_normalization(self):
        self.assertAlmostEqual(normalize_angle(np.pi), -np.pi, places=12)
        self.assertAlmostEqual(normalize_angle(-np.pi), -np.pi, places=12)
        yaw = 0.85
        self.assertAlmostEqual(quaternion_to_yaw(0.0, 0.0, np.sin(0.5 * yaw), np.cos(0.5 * yaw)), yaw, places=12)
        pitch = 0.12
        gx = gravity_x_from_quaternion(0.0, np.sin(0.5 * pitch), 0.0, np.cos(0.5 * pitch), 9.81)
        self.assertAlmostEqual(gx, 9.81 * np.sin(pitch), places=12)

    def test_stationary_clamp_and_block_predict_matches_dense(self):
        ekf = EkfSlam(EkfConfig())
        ekf.reset((1.0, 2.0, 0.002, 0.4))
        ekf.predict(0.05, accel_x=-2.0, yaw_rate=0.01)
        st = ekf.robot_state()
        for got, exp in zip(st, (1.0, 2.0, 0.0, 0.4)):
            self.assertAlmostEqual(got, exp, places=12)

        ekf.reset((0.5, -0.3, 6.0, 0.4))
        ekf.add_new_landmark(5.0, 0.25, BLUE)
        ekf.add_new_landmark(7.2, -0.35, YELLOW)
        P_before = ekf.P_est.copy()
        r_before = ekf.robot_state()

        dt, ax, w = 0.05, 1.1, 0.22
        ekf.predict(dt, accel_x=ax, yaw_rate=w)

        n = P_before.shape[0]
        F = np.eye(n)
        yaw_mid = normalize_angle(r_before[3] + 0.5 * w * dt)
        F[0, 2] = np.cos(yaw_mid) * dt
        F[0, 3] = -r_before[2] * np.sin(yaw_mid) * dt
        F[1, 2] = np.sin(yaw_mid) * dt
        F[1, 3] = r_before[2] * np.cos(yaw_mid) * dt
        Q = np.zeros((n, n))
        Q[:4, :4] = ekf.Q_robot * dt
        P_dense = F @ P_before @ F.T + Q
        P_dense = 0.5 * (P_dense + P_dense.T)
        self.assertLess(float(np.max(np.abs(ekf.P_est - P_dense))), 1e-12)

    def test_sparse_joseph_matches_full_joseph_and_finite_diff_jacobian(self):
        ekf = EkfSlam(EkfConfig())
        ekf.reset((2.0, -1.0, 5.0, 0.5))
        ekf.predict(0.05, 0.5, 0.2)
        ekf.add_new_landmark(6.0, 0.2, BLUE)
        ekf.add_new_landmark(8.0, -0.3, YELLOW)

        # Finite-diff check on H_sparse
        eps = 1e-6
        z0, H_sparse, idx_cols = ekf.measurement_model_landmark_opt(0)
        x_orig = ekf.x_est.copy()
        H_fd = np.zeros_like(H_sparse)
        for col_i, state_idx in enumerate(idx_cols):
            ekf.x_est = x_orig.copy()
            ekf.x_est[state_idx, 0] += eps
            zp, _, _ = ekf.measurement_model_landmark_opt(0)
            ekf.x_est = x_orig.copy()
            ekf.x_est[state_idx, 0] -= eps
            zm, _, _ = ekf.measurement_model_landmark_opt(0)
            H_fd[0, col_i] = (zp[0] - zm[0]) / (2.0 * eps)
            H_fd[1, col_i] = normalize_angle(float(zp[1] - zm[1])) / (2.0 * eps)
        ekf.x_est = x_orig.copy()
        self.assertLess(float(np.max(np.abs(H_sparse - H_fd))), 1e-6)

        # Full Joseph vs expanded O(N^2) sparse Joseph
        n = ekf.x_est.shape[0]
        H_full = np.zeros((2, n))
        for col_i, state_idx in enumerate(idx_cols):
            H_full[:, state_idx] = H_sparse[:, col_i]
        P0 = ekf.P_est.copy()
        S = H_full @ P0 @ H_full.T + ekf.R_landmark
        K = P0 @ H_full.T @ np.linalg.inv(S + 1e-6 * np.eye(2))
        I_KH = np.eye(n) - K @ H_full
        P_joseph = I_KH @ P0 @ I_KH.T + K @ ekf.R_landmark @ K.T
        P_joseph = 0.5 * (P_joseph + P_joseph.T)

        ekf.update_landmark(0, float(z0[0] + 0.15), float(z0[1] - 0.04))
        self.assertLess(float(np.max(np.abs(ekf.P_est - P_joseph))), 1e-11)
        self.assertTrue(ekf.is_psd())

    def test_jcbb_mutual_exclusion_and_depth_overflow(self):
        st = (0.0, 0.0, 5.0, 0.0)
        P = np.eye(10) * 0.01
        P[3, 3] = 0.002
        lms = [(6.0, 0.40, 0, BLUE), (6.0, -0.40, 1, BLUE), (6.0, 0.40, 2, YELLOW)]
        obs = [(5.30, 0.055, BLUE), (5.30, 0.005, BLUE), (5.30, 0.075, YELLOW)]

        res_nn = solve_data_association(st, P, obs, lms, AssocConfig(mode="nearest_neighbor"))
        nn_map = dict(res_nn.pairs)
        self.assertEqual(nn_map[0], 0)
        self.assertEqual(nn_map[1], 0)  # NN double-assigns landmark 0

        res_jcbb = solve_data_association(st, P, obs, lms, AssocConfig(mode="hybrid_jcbb"))
        jc_map = dict(res_jcbb.pairs)
        self.assertEqual(jc_map[0], 0)
        self.assertEqual(jc_map[1], 1)  # JCBB enforces mutual exclusion
        self.assertEqual(jc_map[2], 2)
        self.assertEqual(res_jcbb.trivial_matches, 1)

        # Depth > 8 overflow
        M = 10
        P_big = np.eye(4 + 2 * M) * 0.01
        lms_big = [(8.0, -2.25 + 0.50 * i, i, BLUE) for i in range(M)]
        obs_big = [
            (float(np.hypot(8.0 - 0.71, lm[1])), float(np.arctan2(lm[1], 8.0 - 0.71)) + 0.01, BLUE)
            for lm in lms_big
        ]
        res_over = solve_data_association(st, P_big, obs_big, lms_big, AssocConfig(mode="hybrid_jcbb"))
        matched_lms = [lm for _, lm in res_over.pairs if lm != -1]
        self.assertEqual(len(matched_lms), M)
        self.assertEqual(len(set(matched_lms)), M)
        self.assertGreaterEqual(res_over.greedy_overflow_matches, 2)

    def test_covariance_trace_pruning_preserves_orange(self):
        cfg = EkfConfig(use_proximity_redirect=False, use_covariance_pruning=True)
        ekf = EkfSlam(cfg)
        ekf.reset()
        ekf.add_new_landmark(4.0, 0.0, ORANGE)
        ekf.add_new_landmark(4.5, 0.0, ORANGE)
        ekf.add_new_landmark(6.0, 0.2, BLUE)
        ekf.add_new_landmark(7.0, 0.2, BLUE)
        for _ in range(5):
            ekf.update_landmark(3, 7.0, 0.2)
        x_keep = ekf.landmarks()[3][0]

        ekf.add_new_landmark(10.0, 0.0, BLUE)
        ekf.add_new_landmark(10.5, 0.0, YELLOW)
        for _ in range(5):
            ekf.update_landmark(4, 10.0, 0.0)

        pruned = ekf.prune_close_landmarks()
        self.assertEqual(pruned, 2)
        lms = ekf.landmarks()
        self.assertEqual(len(lms), 4)
        self.assertEqual(lms[0][3], ORANGE)
        self.assertEqual(lms[1][3], ORANGE)
        self.assertAlmostEqual(lms[2][0], x_keep, places=6)
        self.assertTrue(ekf.is_psd())

    def test_cpp_python_parity_if_binary_available(self):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidates = [
            os.path.join(repo_root, "build", "fs_slam_bench.exe"),
            os.path.join(repo_root, "build", "fs_slam_bench"),
        ]
        bench_bin = next((p for p in candidates if os.path.isfile(p)), None)
        if bench_bin is None:
            self.skipTest("Compiled fs_slam_bench binary not found in build/")

        with tempfile.TemporaryDirectory() as tmpdir:
            replay_path = os.path.join(tmpdir, "replay.json")
            env = os.environ.copy()
            if os.name == "nt" and os.path.isdir(r"C:\MinGW\bin"):
                env["PATH"] = r"C:\MinGW\bin;" + env.get("PATH", "")
            proc = subprocess.run(
                [bench_bin, "--out-dir", tmpdir, "--export-replay", replay_path],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            res = run_replay_parity_and_latency(replay_path, tmpdir)
            self.assertTrue(res["state_len_match"])
            self.assertLess(res["max_state_diff"], 1e-9)
            self.assertLess(res["max_p_diag_diff"], 1e-9)


if __name__ == "__main__":
    unittest.main()
