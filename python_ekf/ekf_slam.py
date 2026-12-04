"""Standalone NumPy 4+2N EKF-SLAM matching the rear-axle kinematic, GNSS lever-arm, and sparse Joseph update architecture."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np

from .jcbb import (
    BLUE,
    ORANGE,
    YELLOW,
    AssocConfig,
    normalize_angle,
    solve_data_association,
)


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def gravity_x_from_quaternion(qx: float, qy: float, qz: float, qw: float, g: float = 9.81) -> float:
    return float(2.0 * (qx * qz + qw * qy) * g)


@dataclass
class EkfConfig:
    init_cov_diag: float = 1e-5
    q_x: float = 0.1
    q_y: float = 0.1
    q_v: float = 0.1
    q_yaw: float = 0.01

    r_yaw: float = 0.05
    r_gps_x: float = 3.27
    r_gps_y: float = 3.27
    r_lm_range: float = 0.30 ** 2
    r_lm_bearing: float = 0.30 ** 2

    mahalanobis_gate_gps: float = 4.605
    use_gps_gate: bool = True

    lr: float = 0.79
    wheelbase: float = 1.5
    d_cam: float = 0.71
    gravity: float = 9.81
    r_earth: float = 6378137.0

    stationary_v_thresh: float = 0.004
    stationary_yaw_rate_thresh: float = 0.04

    min_cone_separation_any: float = 0.8
    min_cone_separation_same_color: float = 1.3
    use_proximity_redirect: bool = True
    use_covariance_pruning: bool = True

    assoc: AssocConfig = field(default_factory=AssocConfig)


def propagate_dead_reckoning(
    state: Tuple[float, float, float, float],
    accel_x: float,
    yaw_rate: float,
    dt: float,
    grav_x: float = 0.0,
    stationary_v_thresh: float = 0.004,
    stationary_yaw_rate_thresh: float = 0.04,
) -> Tuple[float, float, float, float]:
    x, y, v, yaw = state
    dt = dt if dt > 0.0 else 0.001
    a = accel_x - grav_x
    if abs(v) < stationary_v_thresh and abs(yaw_rate) < stationary_yaw_rate_thresh:
        yaw_rate = 0.0
        v = 0.0
        if a < 0.0:
            a = 0.0
    yaw_pred = normalize_angle(yaw + yaw_rate * dt)
    yaw_mid = normalize_angle(yaw + 0.5 * yaw_rate * dt)
    x_pred = x + v * np.cos(yaw_mid) * dt
    y_pred = y + v * np.sin(yaw_mid) * dt
    v_pred = max(0.0, v + a * dt)
    return (float(x_pred), float(y_pred), float(v_pred), float(yaw_pred))


class EkfSlam:
    """4 + 2N EKF-SLAM with O(N) block covariance predict, sparse 5-col Joseph updates, Hybrid JCBB, and trace pruning."""

    robot_dim = 4

    def __init__(self, cfg: EkfConfig = None):
        self.cfg = cfg if cfg is not None else EkfConfig()
        self.Q_robot = np.diag([self.cfg.q_x, self.cfg.q_y, self.cfg.q_v, self.cfg.q_yaw]).astype(np.float64)
        self.R_gps = np.diag([self.cfg.r_gps_x, self.cfg.r_gps_y]).astype(np.float64)
        self.R_landmark = np.diag([self.cfg.r_lm_range, self.cfg.r_lm_bearing]).astype(np.float64)
        self.x_est = np.zeros((self.robot_dim, 1), dtype=np.float64)
        self.P_est = np.eye(self.robot_dim, dtype=np.float64) * self.cfg.init_cov_diag
        self.id_to_type: Dict[int, int] = {}
        self.lat0_rad = float(np.radians(45.0))
        self.lon0_rad = float(np.radians(5.0))

    def reset(
        self,
        initial_state: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        lat0_deg: float = 45.0,
        lon0_deg: float = 5.0,
    ) -> None:
        self.lat0_rad = float(np.radians(lat0_deg))
        self.lon0_rad = float(np.radians(lon0_deg))
        self.x_est = np.array(
            [[initial_state[0]], [initial_state[1]], [initial_state[2]], [normalize_angle(initial_state[3])]],
            dtype=np.float64,
        )
        self.P_est = np.eye(self.robot_dim, dtype=np.float64) * self.cfg.init_cov_diag
        self.id_to_type = {}

    def _symmetrize_covariance(self) -> None:
        self.P_est = 0.5 * (self.P_est + self.P_est.T)

    def landmark_count(self) -> int:
        return (self.x_est.shape[0] - self.robot_dim) // 2

    def landmark_state_index(self, slot: int) -> int:
        return self.robot_dim + 2 * slot

    def robot_state(self) -> Tuple[float, float, float, float]:
        return (
            float(self.x_est[0, 0]),
            float(self.x_est[1, 0]),
            float(self.x_est[2, 0]),
            float(self.x_est[3, 0]),
        )

    def landmarks(self) -> List[Tuple[float, float, int, int]]:
        out = []
        for i in range(self.landmark_count()):
            idx = self.landmark_state_index(i)
            out.append((float(self.x_est[idx, 0]), float(self.x_est[idx + 1, 0]), i, self.id_to_type[i]))
        return out

    def is_psd(self, tol: float = 1e-10) -> bool:
        eigs = np.linalg.eigvalsh(0.5 * (self.P_est + self.P_est.T))
        return bool(np.min(eigs) >= -tol)

    def predict(self, dt: float, accel_x: float, yaw_rate: float, grav_x: float = 0.0) -> None:
        n = self.x_est.shape[0]
        dt = dt if dt > 0.0 else 0.001

        x = float(self.x_est[0, 0])
        y = float(self.x_est[1, 0])
        v = float(self.x_est[2, 0])
        yaw = float(self.x_est[3, 0])

        a = accel_x - grav_x
        if abs(v) < self.cfg.stationary_v_thresh and abs(yaw_rate) < self.cfg.stationary_yaw_rate_thresh:
            yaw_rate = 0.0
            v = 0.0
            if a < 0.0:
                a = 0.0

        yaw_pred = normalize_angle(yaw + yaw_rate * dt)
        yaw_mid = normalize_angle(yaw + 0.5 * yaw_rate * dt)
        c = float(np.cos(yaw_mid))
        s = float(np.sin(yaw_mid))

        self.x_est[0, 0] = x + v * c * dt
        self.x_est[1, 0] = y + v * s * dt
        self.x_est[2, 0] = max(0.0, v + a * dt)
        self.x_est[3, 0] = yaw_pred

        F_robot = np.eye(self.robot_dim, dtype=np.float64)
        F_robot[0, 2] = c * dt
        F_robot[0, 3] = -v * s * dt
        F_robot[1, 2] = s * dt
        F_robot[1, 3] = v * c * dt

        r = self.robot_dim
        P_rr = F_robot @ self.P_est[:r, :r] @ F_robot.T + self.Q_robot * max(dt, 1e-3)
        self.P_est[:r, :r] = 0.5 * (P_rr + P_rr.T)
        if n > r:
            P_rl = F_robot @ self.P_est[:r, r:]
            self.P_est[:r, r:] = P_rl
            self.P_est[r:, :r] = P_rl.T

    def update_yaw_only(self, z_yaw: float) -> None:
        innovation = normalize_angle(z_yaw - float(self.x_est[3, 0]))
        p3 = self.P_est[:, 3].copy()
        S = float(p3[3] + self.cfg.r_yaw)
        if S <= 1e-12:
            return
        K = p3 / S
        self.x_est[:, 0] += K * innovation
        self.x_est[3, 0] = normalize_angle(float(self.x_est[3, 0]))
        self.P_est -= np.outer(p3, p3) / S
        self._symmetrize_covariance()

    def update_gps_latlon(self, lat_deg: float, lon_deg: float) -> bool:
        lat_rad = float(np.radians(lat_deg))
        lon_rad = float(np.radians(lon_deg))
        x_gps_raw = (lon_rad - self.lon0_rad) * np.cos(self.lat0_rad) * self.cfg.r_earth
        y_gps_raw = (lat_rad - self.lat0_rad) * self.cfg.r_earth

        yaw = float(self.x_est[3, 0])
        x_rear_gps = float(x_gps_raw - self.cfg.lr * (np.cos(yaw) - 1.0))
        y_rear_gps = float(y_gps_raw - self.cfg.lr * np.sin(yaw))
        return self.update_gps_rear_axle(x_rear_gps, y_rear_gps)

    def update_gps_rear_axle(self, x_rear_gps: float, y_rear_gps: float) -> bool:
        z_gps = np.array([[x_rear_gps], [y_rear_gps]], dtype=np.float64)
        innovation = z_gps - self.x_est[0:2, :]
        PHt = self.P_est[:, 0:2].copy()
        S = PHt[0:2, :] + self.R_gps

        det = float(S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0])
        if abs(det) < 1e-12:
            return False

        S_inv = np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]], dtype=np.float64) / det
        if self.cfg.use_gps_gate:
            d2 = float((innovation.T @ S_inv @ innovation)[0, 0])
            if d2 >= self.cfg.mahalanobis_gate_gps:
                return False

        K = PHt @ S_inv
        self.x_est = self.x_est + K @ innovation
        self.x_est[3, 0] = normalize_angle(float(self.x_est[3, 0]))

        # Expanded O(N^2) Joseph form: P - K (HP) - (PH^T) K^T + K S K^T
        self.P_est -= K @ PHt.T
        self.P_est -= PHt @ K.T
        self.P_est += K @ S @ K.T
        self._symmetrize_covariance()
        return True

    def measurement_model_landmark_opt(self, slot: int) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        idx = self.landmark_state_index(slot)
        xr = float(self.x_est[0, 0])
        yr = float(self.x_est[1, 0])
        yaw = float(self.x_est[3, 0])
        lx = float(self.x_est[idx, 0])
        ly = float(self.x_est[idx + 1, 0])

        d_cam = self.cfg.d_cam
        xc = xr + d_cam * np.cos(yaw)
        yc = yr + d_cam * np.sin(yaw)
        dx = lx - xc
        dy = ly - yc
        q = max(dx * dx + dy * dy, 1e-12)
        r = float(np.sqrt(q))

        z_hat = np.array([r, normalize_angle(float(np.arctan2(dy, dx)) - yaw)], dtype=np.float64)
        idx_cols = [0, 1, 3, idx, idx + 1]

        d_dx_dyaw = d_cam * np.sin(yaw)
        d_dy_dyaw = -d_cam * np.cos(yaw)
        dr_dyaw = (dx * d_dx_dyaw + dy * d_dy_dyaw) / r
        db_dyaw = (dx * d_dy_dyaw - dy * d_dx_dyaw) / q - 1.0

        H_sparse = np.array(
            [
                [-dx / r, -dy / r, dr_dyaw, dx / r, dy / r],
                [dy / q, -dx / q, db_dyaw, -dy / q, dx / q],
            ],
            dtype=np.float64,
        )
        return z_hat, H_sparse, idx_cols

    def update_landmark(self, slot: int, z_range: float, z_bearing: float) -> bool:
        if slot >= self.landmark_count():
            return False
        z_hat, H_sparse, idx_cols = self.measurement_model_landmark_opt(slot)
        innovation = np.array(
            [[z_range - z_hat[0]], [normalize_angle(z_bearing - z_hat[1])]],
            dtype=np.float64,
        )
        P_sub = self.P_est[np.ix_(idx_cols, idx_cols)]
        S = H_sparse @ P_sub @ H_sparse.T + self.R_landmark
        S_reg = S + np.eye(2, dtype=np.float64) * 1e-6

        det = float(S_reg[0, 0] * S_reg[1, 1] - S_reg[0, 1] * S_reg[1, 0])
        if abs(det) < 1e-12:
            return False
        S_reg_inv = np.array([[S_reg[1, 1], -S_reg[0, 1]], [-S_reg[1, 0], S_reg[0, 0]]], dtype=np.float64) / det

        PHt = self.P_est[:, idx_cols] @ H_sparse.T
        HP = H_sparse @ self.P_est[idx_cols, :]
        K = PHt @ S_reg_inv

        self.x_est += K @ innovation
        self.x_est[3, 0] = normalize_angle(float(self.x_est[3, 0]))

        self.P_est -= K @ HP
        self.P_est -= PHt @ K.T
        self.P_est += K @ S @ K.T
        self._symmetrize_covariance()
        return True

    def add_new_landmark(self, z_range: float, z_bearing: float, color: int) -> None:
        xr = float(self.x_est[0, 0])
        yr = float(self.x_est[1, 0])
        yaw = float(self.x_est[3, 0])

        d_cam = self.cfg.d_cam
        phi = normalize_angle(yaw + z_bearing)
        xc = xr + d_cam * np.cos(yaw)
        yc = yr + d_cam * np.sin(yaw)
        lx = xc + z_range * np.cos(phi)
        ly = yc + z_range * np.sin(phi)

        nb_landmarks = self.landmark_count()
        if self.cfg.use_proximity_redirect and color != ORANGE and nb_landmarks > 0:
            existing = self.x_est[self.robot_dim :].reshape(-1, 2)
            dists = np.hypot(existing[:, 0] - lx, existing[:, 1] - ly)
            sc_indices = [idx for idx in range(nb_landmarks) if self.id_to_type[idx] == color]
            if sc_indices:
                sc_dists = dists[sc_indices]
                min_rel = int(np.argmin(sc_dists))
                if float(sc_dists[min_rel]) < self.cfg.min_cone_separation_same_color:
                    self.update_landmark(sc_indices[min_rel], z_range, z_bearing)
                    return

        old_n = self.x_est.shape[0]
        new_id = nb_landmarks

        x_new = np.zeros((old_n + 2, 1), dtype=np.float64)
        x_new[:old_n, 0] = self.x_est[:, 0]
        x_new[old_n, 0] = lx
        x_new[old_n + 1, 0] = ly

        Gx = np.array(
            [
                [1.0, 0.0, 0.0, -d_cam * np.sin(yaw) - z_range * np.sin(phi)],
                [0.0, 1.0, 0.0, d_cam * np.cos(yaw) + z_range * np.cos(phi)],
            ],
            dtype=np.float64,
        )
        Gz = np.array(
            [
                [np.cos(phi), -z_range * np.sin(phi)],
                [np.sin(phi), z_range * np.cos(phi)],
            ],
            dtype=np.float64,
        )

        P_rr = self.P_est[: self.robot_dim, : self.robot_dim]
        P_xr = self.P_est[:, : self.robot_dim]
        P_xl = P_xr @ Gx.T
        P_ll = Gx @ P_rr @ Gx.T + Gz @ self.R_landmark @ Gz.T

        P_new = np.zeros((old_n + 2, old_n + 2), dtype=np.float64)
        P_new[:old_n, :old_n] = self.P_est
        P_new[:old_n, old_n:] = P_xl
        P_new[old_n:, :old_n] = P_xl.T
        P_new[old_n:, old_n:] = P_ll

        self.x_est = x_new
        self.P_est = P_new
        self._symmetrize_covariance()
        self.id_to_type[new_id] = color

    def prune_close_landmarks(self) -> int:
        nb_landmarks = self.landmark_count()
        if nb_landmarks <= 1:
            return 0

        lms = self.x_est[self.robot_dim :].reshape(-1, 2)
        to_remove = set()

        for i in range(nb_landmarks):
            if i in to_remove or self.id_to_type[i] == ORANGE:
                continue
            for j in range(i + 1, nb_landmarks):
                if j in to_remove or self.id_to_type[j] == ORANGE:
                    continue
                dist = float(np.hypot(lms[i, 0] - lms[j, 0], lms[i, 1] - lms[j, 1]))
                same_color = self.id_to_type[i] == self.id_to_type[j]
                is_dup = (dist < self.cfg.min_cone_separation_any) or (
                    same_color and dist < self.cfg.min_cone_separation_same_color
                )
                if is_dup:
                    idx_i = self.landmark_state_index(i)
                    idx_j = self.landmark_state_index(j)
                    var_i = float(self.P_est[idx_i, idx_i] + self.P_est[idx_i + 1, idx_i + 1])
                    var_j = float(self.P_est[idx_j, idx_j] + self.P_est[idx_j + 1, idx_j + 1])
                    if var_i <= var_j:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
                        break

        if not to_remove:
            return 0

        keep_slots = [k for k in range(nb_landmarks) if k not in to_remove]
        keep_indices = list(range(self.robot_dim))
        for k in keep_slots:
            idx = self.landmark_state_index(k)
            keep_indices.extend([idx, idx + 1])

        self.x_est = self.x_est[keep_indices, :]
        self.P_est = self.P_est[np.ix_(keep_indices, keep_indices)]
        self._symmetrize_covariance()
        self.id_to_type = {new_idx: self.id_to_type[old_k] for new_idx, old_k in enumerate(keep_slots)}
        return len(to_remove)

    def process_observations(self, observations: List[Tuple[float, float, int]]) -> Dict[str, int]:
        stats = {"num_obs": len(observations), "associated": 0, "new": 0, "pruned": 0}
        if not observations:
            return stats

        assoc = solve_data_association(self.robot_state(), self.P_est, observations, self.landmarks(), self.cfg.assoc)
        for obs_i, lm_slot in assoc.pairs:
            r_c, b_c, color = observations[obs_i]
            if lm_slot == -1:
                n_prev = self.landmark_count()
                self.add_new_landmark(r_c, b_c, color)
                if self.landmark_count() > n_prev:
                    stats["new"] += 1
                else:
                    stats["associated"] += 1
            else:
                if self.update_landmark(lm_slot, r_c, b_c):
                    stats["associated"] += 1

        if self.cfg.use_covariance_pruning:
            stats["pruned"] = self.prune_close_landmarks()
        return stats
