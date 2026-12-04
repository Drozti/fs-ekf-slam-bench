"""Minimal NumPy reference implementation of 2D EKF-SLAM with Mahalanobis gating.

Used for cross-language verification and rapid algorithmic prototyping alongside the C++17 core.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class ReferenceEkfConfig:
    sigma_v: float = 0.22
    sigma_omega: float = 0.045
    sigma_range: float = 0.14
    sigma_bearing: float = 0.030
    gate_match_chi2: float = 5.991
    gate_new_chi2: float = 16.0
    min_new_dist: float = 1.6


class ReferenceEkfSlam:
    """Clean NumPy reference EKF-SLAM using exact Joseph-form covariance updates."""

    def __init__(self, init_pose: tuple[float, float, float], cfg: ReferenceEkfConfig | None = None) -> None:
        self.cfg = cfg or ReferenceEkfConfig()
        self.x = np.array([init_pose[0], init_pose[1], wrap_angle(init_pose[2])], dtype=float)
        self.P = np.diag([1e-4, 1e-4, 1e-5])
        self.colors: list[int] = []

    @property
    def num_landmarks(self) -> int:
        return len(self.colors)

    def predict(self, v: float, omega: float, dt: float) -> None:
        th = self.x[2]
        mid = th + 0.5 * omega * dt
        c, s = math.cos(mid), math.sin(mid)
        self.x[0] += v * dt * c
        self.x[1] += v * dt * s
        self.x[2] = wrap_angle(th + omega * dt)

        Gx = np.eye(3)
        Gx[0, 2] = -v * dt * s
        Gx[1, 2] = v * dt * c

        Gu = np.array([
            [dt * c, -0.5 * v * dt * dt * s],
            [dt * s,  0.5 * v * dt * dt * c],
            [0.0,     dt],
        ])
        Qu = Gu @ np.diag([self.cfg.sigma_v**2, self.cfg.sigma_omega**2]) @ Gu.T

        self.P[:3, :3] = Gx @ self.P[:3, :3] @ Gx.T + Qu
        if self.P.shape[0] > 3:
            self.P[:3, 3:] = Gx @ self.P[:3, 3:]
            self.P[3:, :3] = self.P[:3, 3:].T

    def update(self, observations: list[tuple[float, float, int]]) -> None:
        R = np.diag([self.cfg.sigma_range**2, self.cfg.sigma_bearing**2])
        for rng, brg, col in observations:
            best_idx = -1
            best_m2 = float("inf")
            min_euclid = float("inf")
            gx = self.x[0] + rng * math.cos(self.x[2] + brg)
            gy = self.x[1] + rng * math.sin(self.x[2] + brg)

            for i, lm_col in enumerate(self.colors):
                idx = 3 + 2 * i
                mx, my = self.x[idx], self.x[idx + 1]
                min_euclid = min(min_euclid, math.hypot(mx - gx, my - gy))
                if col != 2 and lm_col != 2 and col != lm_col:
                    continue
                dx, dy = mx - self.x[0], my - self.x[1]
                q = dx * dx + dy * dy
                if q < 1e-8:
                    continue
                sq = math.sqrt(q)
                nu = np.array([rng - sq, wrap_angle(brg - wrap_angle(math.atan2(dy, dx) - self.x[2]))])
                H = np.zeros((2, self.x.size))
                H[0, 0], H[0, 1] = -dx / sq, -dy / sq
                H[1, 0], H[1, 1], H[1, 2] = dy / q, -dx / q, -1.0
                H[0, idx], H[0, idx + 1] = dx / sq, dy / sq
                H[1, idx], H[1, idx + 1] = -dy / q, dx / q
                S = H @ self.P @ H.T + R
                m2 = float(nu @ np.linalg.solve(S, nu))
                if m2 < best_m2:
                    best_m2 = m2
                    best_idx = i

            if best_idx >= 0 and best_m2 <= self.cfg.gate_match_chi2:
                idx = 3 + 2 * best_idx
                dx, dy = self.x[idx] - self.x[0], self.x[idx + 1] - self.x[1]
                q = dx * dx + dy * dy
                sq = math.sqrt(q)
                nu = np.array([rng - sq, wrap_angle(brg - wrap_angle(math.atan2(dy, dx) - self.x[2]))])
                H = np.zeros((2, self.x.size))
                H[0, 0], H[0, 1] = -dx / sq, -dy / sq
                H[1, 0], H[1, 1], H[1, 2] = dy / q, -dx / q, -1.0
                H[0, idx], H[0, idx + 1] = dx / sq, dy / sq
                H[1, idx], H[1, idx + 1] = -dy / q, dx / q
                S = H @ self.P @ H.T + R
                K = self.P @ H.T @ np.linalg.inv(S)
                self.x = self.x + K @ nu
                self.x[2] = wrap_angle(self.x[2])
                I_KH = np.eye(self.x.size) - K @ H
                self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
                self.P = 0.5 * (self.P + self.P.T)
            elif best_m2 > self.cfg.gate_new_chi2 and min_euclid > self.cfg.min_new_dist:
                phi = self.x[2] + brg
                c, s = math.cos(phi), math.sin(phi)
                mx = self.x[0] + rng * c
                my = self.x[1] + rng * s
                Gx = np.array([[1.0, 0.0, -rng * s], [0.0, 1.0, rng * c]])
                Gz = np.array([[c, -rng * s], [s, rng * c]])
                P_mm = Gx @ self.P[:3, :3] @ Gx.T + Gz @ R @ Gz.T
                P_mall = Gx @ self.P[:3, :]
                old_n = self.x.size
                P_new = np.zeros((old_n + 2, old_n + 2))
                P_new[:old_n, :old_n] = self.P
                P_new[old_n:, old_n:] = P_mm
                P_new[old_n:, :old_n] = P_mall
                P_new[:old_n, old_n:] = P_mall.T
                self.P = P_new
                self.x = np.concatenate([self.x, np.array([mx, my])])
                self.colors.append(col)
