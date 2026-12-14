from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .array import upa_steering_vector
from .config import ISACConfig
from .geometry import earth_direction_to_body_angles


@dataclass(frozen=True)
class LinkGeometry:
    distance_m: float
    azimuth_rad: float
    elevation_rad: float
    direction_body: np.ndarray


@dataclass(frozen=True)
class ISACChannels:
    h_b: np.ndarray
    g_targets: np.ndarray
    beta_b: float
    eta_targets: np.ndarray
    bs_geometry: LinkGeometry
    target_geometry: tuple[LinkGeometry, ...]


def build_isac_channels(
    q_uav_m: np.ndarray,
    euler_rad: np.ndarray,
    q_bs_m: np.ndarray,
    targets_m: np.ndarray,
    cfg: ISACConfig,
) -> ISACChannels:
    """Build h_b and matched-receiver effective sensing channels g_k.

    Implements the TeX LoS pathloss, body-frame LOS rotation, non-normalized
    UPA steering vectors, monostatic two-way radar pathloss d^-4,
    and fixed unit-norm matched receive vector.
    """
    q = np.asarray(q_uav_m, dtype=float).reshape(3)
    phi = np.asarray(euler_rad, dtype=float).reshape(3)
    q_bs = np.asarray(q_bs_m, dtype=float).reshape(3)
    targets = np.asarray(targets_m, dtype=float).reshape(-1, 3)
    if len(targets) != len(cfg.rcs_m2):
        raise ValueError("The number of target positions must match the RCS vector")

    _, u_b_body, d_b, az_b, el_b = earth_direction_to_body_angles(q, q_bs, phi)
    a_b = upa_steering_vector(el_b, az_b, cfg.mt_x, cfg.mt_y,
                              cfg.dx_m, cfg.dy_m, cfg.wavelength_m)
    beta0 = cfg.gt_element_linear * cfg.gb_linear * (
        cfg.wavelength_m / (4.0 * np.pi * cfg.d0_m)
    ) ** 2
    beta_b = beta0 * (cfg.d0_m / d_b) ** cfg.pathloss_exp_comm
    h_b = np.sqrt(beta_b) * a_b

    eta = np.zeros(len(targets), dtype=float)
    g = np.zeros((len(targets), cfg.mt), dtype=np.complex128)
    geometries: list[LinkGeometry] = []
    for k, qk in enumerate(targets):
        _, u_body, d_k, az_k, el_k = earth_direction_to_body_angles(q, qk, phi)
        at = upa_steering_vector(el_k, az_k, cfg.mt_x, cfg.mt_y,
                                 cfg.dx_m, cfg.dy_m, cfg.wavelength_m)
        eta_k = (
            cfg.gt_element_linear * cfg.gr_element_linear
            * cfg.wavelength_m**2 * cfg.rcs_m2[k]
            / ((4.0 * np.pi) ** 3 * d_k**4)
        )
        eta[k] = eta_k
        # H_k^H v_k = sqrt(eta_k * Mr) * a_t,k, exactly as in the TeX.
        g[k, :] = np.sqrt(eta_k * cfg.mr) * at
        geometries.append(LinkGeometry(d_k, az_k, el_k, u_body.copy()))

    return ISACChannels(
        h_b=h_b,
        g_targets=g,
        beta_b=float(beta_b),
        eta_targets=eta,
        bs_geometry=LinkGeometry(d_b, az_b, el_b, u_b_body.copy()),
        target_geometry=tuple(geometries),
    )
