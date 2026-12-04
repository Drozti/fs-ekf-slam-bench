"""Unit tests for the Python NumPy reference EKF-SLAM implementation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from ekf_slam_ref import ReferenceEkfSlam, wrap_angle


class TestReferenceEkfSlam(unittest.TestCase):
    def test_wrap_angle(self) -> None:
        self.assertAlmostEqual(abs(wrap_angle(3.0 * math.pi)), math.pi, places=10)
        self.assertAlmostEqual(wrap_angle(-2.5 * math.pi), -0.5 * math.pi, places=10)

    def test_circular_loop_reduces_drift_and_preserves_psd(self) -> None:
        rng = np.random.default_rng(7)
        radius = 18.0
        n_cones = 24
        true_cones = []
        for i in range(n_cones):
            ang = 2.0 * math.pi * i / n_cones
            true_cones.append(((radius - 2.5) * math.cos(ang), (radius - 2.5) * math.sin(ang), 0))
            true_cones.append(((radius + 2.5) * math.cos(ang), (radius + 2.5) * math.sin(ang), 1))

        dt = 0.1
        omega_true = 0.35
        v_true = radius * omega_true
        steps = int(2.0 * (2.0 * math.pi / omega_true) / dt)

        init_pose = (radius, 0.0, math.pi / 2.0)
        slam = ReferenceEkfSlam(init_pose)
        dr = np.array(init_pose, dtype=float)

        ekf_sq = 0.0
        dr_sq = 0.0
        for k in range(1, steps + 1):
            ang = omega_true * k * dt
            tx = radius * math.cos(ang)
            ty = radius * math.sin(ang)
            tth = wrap_angle(ang + math.pi / 2.0)

            nv = v_true + float(rng.normal(0.0, 0.15))
            nw = omega_true + 0.006 + float(rng.normal(0.0, 0.03))

            mid = dr[2] + 0.5 * nw * dt
            dr[0] += nv * dt * math.cos(mid)
            dr[1] += nv * dt * math.sin(mid)
            dr[2] = wrap_angle(dr[2] + nw * dt)

            slam.predict(nv, nw, dt)
            obs = []
            for cx, cy, col in true_cones:
                r = math.hypot(cx - tx, cy - ty)
                b = wrap_angle(math.atan2(cy - ty, cx - tx) - tth)
                if 1.0 <= r <= 15.0 and abs(b) <= 1.1:
                    obs.append((r + float(rng.normal(0.0, 0.10)), wrap_angle(b + float(rng.normal(0.0, 0.02))), col))
            slam.update(obs)

            ekf_sq += (slam.x[0] - tx) ** 2 + (slam.x[1] - ty) ** 2
            dr_sq += (dr[0] - tx) ** 2 + (dr[1] - ty) ** 2

        ekf_rmse = math.sqrt(ekf_sq / steps)
        dr_rmse = math.sqrt(dr_sq / steps)
        eigvals = np.linalg.eigvalsh(slam.P)

        self.assertLess(ekf_rmse, 0.4 * dr_rmse)
        self.assertLess(ekf_rmse, 1.0)
        self.assertGreaterEqual(float(np.min(eigvals)), -1e-9)
        self.assertGreater(slam.num_landmarks, 35)


if __name__ == "__main__":
    unittest.main()
