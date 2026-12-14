from __future__ import annotations

import numpy as np


def local_service_cap(
    q_u: np.ndarray,
    e_rem_j: np.ndarray,
    p_tx_w: np.ndarray,
    *,
    slot_duration_s: float,
    f_u_hz: float,
    nu_cycles_per_bit: np.ndarray,
    kappa_u: float,
) -> np.ndarray:
    """Return per-target local service caps for each batch item.

    q_u, e_rem_j and p_tx_w are batch vectors/arrays. The returned array has
    shape (batch, K). It follows the TeX energy-after-RF and CPU caps exactly.
    """
    q_u = np.asarray(q_u, dtype=float)
    e_rem_j = np.asarray(e_rem_j, dtype=float).reshape(-1)
    p_tx_w = np.asarray(p_tx_w, dtype=float).reshape(-1)
    nu = np.asarray(nu_cycles_per_bit, dtype=float).reshape(-1)
    dt = float(slot_duration_s)
    e_u_per_bit = float(kappa_u) * float(f_u_hz) ** 2 * nu
    cpu_cap = float(f_u_hz) * dt / nu
    after_rf = np.maximum(e_rem_j - p_tx_w * dt, 0.0)
    energy_cap = after_rf[:, None] / e_u_per_bit[None, :]
    return np.minimum(np.minimum(q_u, cpu_cap[None, :]), energy_cap)


def map_local_service(
    q_u: np.ndarray,
    local_target: np.ndarray,
    z_u: np.ndarray,
    local_cap: np.ndarray,
) -> np.ndarray:
    """Map the selected UAV CPU target and Beta ratio to local bits."""
    q_u = np.asarray(q_u, dtype=float)
    target = np.asarray(local_target, dtype=int).reshape(-1)
    z = np.asarray(z_u, dtype=float).reshape(-1)
    cap = np.asarray(local_cap, dtype=float)
    batch, k = q_u.shape
    out = np.zeros((batch, k), dtype=float)
    rows = np.flatnonzero(target > 0)
    if rows.size:
        cols = target[rows] - 1
        out[rows, cols] = z[rows] * cap[rows, cols]
    return out


def map_shared_offload(
    q_u: np.ndarray,
    local_bits: np.ndarray,
    z_o: np.ndarray,
    capacity_bits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate candidate offloads and project by one shared capacity ratio."""
    q_avail = np.maximum(np.asarray(q_u, dtype=float) - np.asarray(local_bits, dtype=float), 0.0)
    z_o = np.asarray(z_o, dtype=float)
    cap = np.asarray(capacity_bits, dtype=float).reshape(-1)
    candidate = np.clip(z_o, 0.0, 1.0) * q_avail
    total = candidate.sum(axis=1)
    scale = np.ones_like(total)
    positive = total > 0.0
    scale[positive] = np.minimum(1.0, cap[positive] / total[positive])
    scale[~positive] = 0.0
    return candidate * scale[:, None], scale


def map_bs_service(
    q_b: np.ndarray,
    bs_target: np.ndarray,
    z_b: np.ndarray,
    *,
    slot_duration_s: float,
    f_b_hz: float,
    nu_cycles_per_bit: np.ndarray,
) -> np.ndarray:
    """Map the selected BS CPU target and Beta ratio using slot-start Q_B only."""
    q_b = np.asarray(q_b, dtype=float)
    target = np.asarray(bs_target, dtype=int).reshape(-1)
    z = np.asarray(z_b, dtype=float).reshape(-1)
    nu = np.asarray(nu_cycles_per_bit, dtype=float).reshape(-1)
    cap = np.minimum(q_b, (float(f_b_hz) * float(slot_duration_s) / nu)[None, :])
    out = np.zeros_like(q_b)
    rows = np.flatnonzero(target > 0)
    if rows.size:
        cols = target[rows] - 1
        out[rows, cols] = z[rows] * cap[rows, cols]
    return out
