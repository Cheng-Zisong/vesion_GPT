from __future__ import annotations

import numpy as np

from .config import ISACConfig


def comm_sinr(h_b: np.ndarray, w_c: np.ndarray | None,
              w_s: np.ndarray | None, sigma_b2: float) -> float:
    if w_c is None:
        return 0.0
    desired = abs(np.vdot(h_b, w_c)) ** 2
    interference = 0.0 if w_s is None else abs(np.vdot(h_b, w_s)) ** 2
    return float(desired / (interference + sigma_b2))


def sensing_sinr(g_k: np.ndarray, w_s: np.ndarray | None,
                 w_c: np.ndarray | None, sigma_s2: float,
                 communication_active: bool) -> float:
    if w_s is None:
        return 0.0
    desired = abs(np.vdot(g_k, w_s)) ** 2
    interference = abs(np.vdot(g_k, w_c)) ** 2 if communication_active and w_c is not None else 0.0
    return float(desired / (interference + sigma_s2))


def communication_rate_bps(sinr: float, cfg: ISACConfig) -> float:
    return float(cfg.bc_hz * np.log2(1.0 + max(0.0, sinr)))


def radar_information_rate_bps(sinr: float, cfg: ISACConfig) -> float:
    return float(
        cfg.radar_duty / (2.0 * cfg.radar_pulse_s)
        * np.log2(1.0 + cfg.zeta_r * max(0.0, sinr))
    )


def action_services_bits(
    communication_active: bool,
    sensing_target_one_based: int,
    gamma_c: float,
    gamma_s: float,
    cfg: ISACConfig,
    slot_duration_s: float,
    n_targets: int,
) -> tuple[float, np.ndarray]:
    capacity = communication_rate_bps(gamma_c, cfg) * slot_duration_s if communication_active else 0.0
    sensing = np.zeros(n_targets, dtype=float)
    if sensing_target_one_based > 0:
        sensing[sensing_target_one_based - 1] = (
            radar_information_rate_bps(gamma_s, cfg) * slot_duration_s
        )
    return float(capacity), sensing
