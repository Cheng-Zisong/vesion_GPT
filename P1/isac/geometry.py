from __future__ import annotations

import numpy as np


def euler_rotation_body_to_earth(phi: float, theta: float, psi: float) -> np.ndarray:
    """Exact TeX rotation matrix R(phi,theta,psi), mapping body vectors to earth."""
    sp, cp = np.sin(phi), np.cos(phi)
    st, ct = np.sin(theta), np.cos(theta)
    sy, cy = np.sin(psi), np.cos(psi)
    return np.array(
        [
            [cy * ct, cy * st * sp - sy * cp, cy * st * cp + sy * sp],
            [sy * ct, sy * st * sp + cy * cp, sy * st * cp - cy * sp],
            [-st, ct * sp, ct * cp],
        ],
        dtype=float,
    )


def earth_direction_to_body_angles(
    q_uav_m: np.ndarray,
    q_point_m: np.ndarray,
    euler_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Return earth LOS, body LOS, range, azimuth and elevation.

    Azimuth/elevation follow the TeX convention: elevation is measured from
    the UPA x_B-y_B plane, not from the positive z_B axis.
    """
    q_uav = np.asarray(q_uav_m, dtype=float).reshape(3)
    q_point = np.asarray(q_point_m, dtype=float).reshape(3)
    phi, theta, psi = np.asarray(euler_rad, dtype=float).reshape(3)
    delta = q_point - q_uav
    distance = float(np.linalg.norm(delta))
    if distance <= 0.0:
        raise ValueError("UAV and remote point must not occupy the same position")
    u_earth = delta / distance
    R = euler_rotation_body_to_earth(phi, theta, psi)
    u_body = R.T @ u_earth
    azimuth = float(np.arctan2(u_body[1], u_body[0]))
    elevation = float(np.arctan2(u_body[2], np.hypot(u_body[0], u_body[1])))
    return u_earth, u_body, distance, azimuth, elevation
