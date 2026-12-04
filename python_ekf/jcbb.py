"""Color-gated ICM (chi2 = 9.21) and Hybrid Trivial 1-to-1 + Bounded Recursive JCBB (depth 8) + Greedy overflow."""

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


BLUE = 0
YELLOW = 1
ORANGE = 2


def normalize_angle(angle: float) -> float:
    """Wrap angle into [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass
class AssocConfig:
    chi_sq_threshold: float = 9.21  # 99% chi-square gate for 2 DOF
    sigma_range: float = 0.20
    sigma_bearing: float = float(np.deg2rad(5.0))
    d_cam: float = 0.71  # Forward camera lever-arm from rear axle (m)
    max_jcbb_depth: int = 8
    mode: str = "hybrid_jcbb"  # "hybrid_jcbb" or "nearest_neighbor"


@dataclass
class AssociationResult:
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    trivial_matches: int = 0
    jcbb_matches: int = 0
    greedy_overflow_matches: int = 0
    unmatched: int = 0
    total_maha_cost: float = 0.0


def compute_compatibility_matrix(
    robot_state: Tuple[float, float, float, float],
    P: np.ndarray,
    observations: List[Tuple[float, float, int]],
    landmarks: List[Tuple[float, float, int, int]],
    cfg: AssocConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the Individual Compatibility Matrix (ICM) and Mahalanobis^2 cost table.

    Propagates full cross-covariance:
        S = H_r P_rr H_r^T + H_m P_mm H_m^T + H_r P_rm H_m^T + H_m P_mr H_r^T + R_assoc
    """
    n_obs = len(observations)
    n_lm = len(landmarks)
    icm = np.zeros((n_obs, n_lm), dtype=bool)
    maha2 = np.full((n_obs, n_lm), np.inf, dtype=np.float64)

    if n_obs == 0 or n_lm == 0 or P.shape[0] < 4:
        return icm, maha2

    rx, ry, _, ryaw = robot_state
    d_cam = cfg.d_cam
    xc = rx + d_cam * np.cos(ryaw)
    yc = ry + d_cam * np.sin(ryaw)

    d_dx_dyaw = d_cam * np.sin(ryaw)
    d_dy_dyaw = -d_cam * np.cos(ryaw)

    P_rr = P[0:4, 0:4]
    R_noise = np.diag([cfg.sigma_range ** 2, cfg.sigma_bearing ** 2])

    for j in range(n_lm):
        lm_x, lm_y, lm_slot, lm_color = landmarks[j]
        M_idx = 4 + 2 * lm_slot
        if M_idx + 2 > P.shape[0]:
            continue

        dx = lm_x - xc
        dy = lm_y - yc
        q_sq = max(dx * dx + dy * dy, 1e-12)
        q = float(np.sqrt(q_sq))
        pred_range = q
        pred_bearing = normalize_angle(float(np.arctan2(dy, dx)) - ryaw)

        H_m = np.array(
            [
                [dx / q, dy / q],
                [-dy / q_sq, dx / q_sq],
            ],
            dtype=np.float64,
        )

        dr_dyaw = (dx * d_dx_dyaw + dy * d_dy_dyaw) / q
        db_dyaw = (dx * d_dy_dyaw - dy * d_dx_dyaw) / q_sq - 1.0
        H_r = np.array(
            [
                [-dx / q, -dy / q, 0.0, dr_dyaw],
                [dy / q_sq, -dx / q_sq, 0.0, db_dyaw],
            ],
            dtype=np.float64,
        )

        P_mm = P[M_idx : M_idx + 2, M_idx : M_idx + 2]
        P_rm = P[0:4, M_idx : M_idx + 2]

        term1 = H_r @ P_rr @ H_r.T
        term2 = H_m @ P_mm @ H_m.T
        term3 = H_r @ P_rm @ H_m.T
        S = term1 + term2 + term3 + term3.T + R_noise

        det = float(S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0])
        if abs(det) < 1e-12:
            continue
        inv_det = 1.0 / det
        s_inv00 = S[1, 1] * inv_det
        s_inv01 = -S[0, 1] * inv_det
        s_inv10 = -S[1, 0] * inv_det
        s_inv11 = S[0, 0] * inv_det

        for i in range(n_obs):
            z_range, z_bearing, z_color = observations[i]
            if z_color != lm_color:
                continue

            y_r = z_range - pred_range
            y_b = normalize_angle(z_bearing - pred_bearing)
            d2 = y_r * (s_inv00 * y_r + s_inv01 * y_b) + y_b * (s_inv10 * y_r + s_inv11 * y_b)
            if d2 < cfg.chi_sq_threshold:
                icm[i, j] = True
                maha2[i, j] = d2

    return icm, maha2


def solve_data_association(
    robot_state: Tuple[float, float, float, float],
    P: np.ndarray,
    observations: List[Tuple[float, float, int]],
    landmarks: List[Tuple[float, float, int, int]],
    cfg: AssocConfig,
) -> AssociationResult:
    """Solve cone data association via Hybrid JCBB (depth 8 + greedy overflow) or Nearest-Neighbor."""
    res = AssociationResult()
    n_obs = len(observations)
    n_lm = len(landmarks)

    if n_obs == 0:
        return res
    if n_lm == 0:
        res.pairs = [(i, -1) for i in range(n_obs)]
        res.unmatched = n_obs
        return res

    icm, maha2 = compute_compatibility_matrix(robot_state, P, observations, landmarks, cfg)

    if cfg.mode == "nearest_neighbor":
        unmatched = []
        for i in range(n_obs):
            compat_lms = np.where(icm[i, :])[0]
            if len(compat_lms) > 0:
                best_j = int(compat_lms[int(np.argmin(maha2[i, compat_lms]))])
                res.pairs.append((i, best_j))
                res.total_maha_cost += float(maha2[i, best_j])
            else:
                unmatched.append(i)
        for i in unmatched:
            res.pairs.append((i, -1))
        res.unmatched = len(unmatched)
        return res

    # Hybrid Trivial 1-to-1 + Bounded Recursive JCBB (depth 8) + Greedy overflow
    obs_counts = np.sum(icm, axis=1)
    lm_counts = np.sum(icm, axis=0)

    landmarks_matched = np.zeros(n_lm, dtype=bool)
    current_H: List[Tuple[int, int]] = []
    initial_cost = 0.0
    remaining_obs: List[int] = []

    for i in range(n_obs):
        if obs_counts[i] == 1:
            target_lm = int(np.where(icm[i, :])[0][0])
            if lm_counts[target_lm] == 1:
                landmarks_matched[target_lm] = True
                current_H.append((i, target_lm))
                initial_cost += float(maha2[i, target_lm])
                res.trivial_matches += 1
                continue
        if obs_counts[i] == 0:
            continue
        remaining_obs.append(i)

    matchable_remaining = []
    for i in remaining_obs:
        compat_lms = [int(j) for j in np.where(icm[i, :])[0] if not landmarks_matched[j]]
        if compat_lms:
            best_dist = min(float(maha2[i, j]) for j in compat_lms)
            matchable_remaining.append((best_dist, i))

    matchable_remaining.sort()
    sorted_obs = [item[1] for item in matchable_remaining]

    max_depth = max(0, int(cfg.max_jcbb_depth))
    n_jcbb = min(len(sorted_obs), max_depth)
    jcbb_obs = sorted_obs[:n_jcbb]
    greedy_obs = sorted_obs[n_jcbb:]

    best_H = list(current_H)
    best_H_count = len(current_H)
    best_H_cost = initial_cost

    def _jcbb_recursive(sorted_idx: int, cur_H: List[Tuple[int, int]], cur_cost: float) -> None:
        nonlocal best_H, best_H_count, best_H_cost
        if sorted_idx == n_jcbb:
            count = len(cur_H)
            if count > best_H_count:
                best_H = list(cur_H)
                best_H_count = count
                best_H_cost = cur_cost
            elif count == best_H_count and cur_cost < best_H_cost:
                best_H = list(cur_H)
                best_H_cost = cur_cost
            return

        remaining = n_jcbb - sorted_idx
        potential = len(cur_H) + remaining
        if potential < best_H_count:
            return
        if potential == best_H_count and cur_cost >= best_H_cost:
            return

        real_obs_idx = jcbb_obs[sorted_idx]
        for lm_idx in np.where(icm[real_obs_idx, :])[0]:
            lm_j = int(lm_idx)
            if landmarks_matched[lm_j]:
                continue
            cost = float(maha2[real_obs_idx, lm_j])
            landmarks_matched[lm_j] = True
            cur_H.append((real_obs_idx, lm_j))
            _jcbb_recursive(sorted_idx + 1, cur_H, cur_cost + cost)
            cur_H.pop()
            landmarks_matched[lm_j] = False

        # Option: leave unmatched
        _jcbb_recursive(sorted_idx + 1, cur_H, cur_cost)

    if n_jcbb > 0:
        _jcbb_recursive(0, current_H, initial_cost)

    res.jcbb_matches = len(best_H) - res.trivial_matches
    total_cost = best_H_cost

    if greedy_obs:
        landmarks_matched[:] = False
        for _, lm_j in best_H:
            if lm_j != -1:
                landmarks_matched[lm_j] = True
        for obs_i in greedy_obs:
            compat_lms = [int(j) for j in np.where(icm[obs_i, :])[0] if not landmarks_matched[j]]
            if compat_lms:
                best_j = min(compat_lms, key=lambda j: float(maha2[obs_i, j]))
                landmarks_matched[best_j] = True
                best_H.append((obs_i, best_j))
                total_cost += float(maha2[obs_i, best_j])
                res.greedy_overflow_matches += 1

    assigned_obs = {pair[0] for pair in best_H}
    for i in range(n_obs):
        if i not in assigned_obs:
            best_H.append((i, -1))
            res.unmatched += 1

    res.pairs = best_H
    res.total_maha_cost = total_cost
    return res
