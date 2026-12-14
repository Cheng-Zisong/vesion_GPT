from __future__ import annotations

import numpy as np


def upa_steering_vector(
    elevation_rad: float,
    azimuth_rad: float,
    nx: int,
    ny: int,
    dx_m: float,
    dy_m: float,
    wavelength_m: float,
) -> np.ndarray:
    """Non-normalized UPA steering vector a_y kron a_x from the TeX model.

    The x_B index changes fastest, hence the Kronecker order is a_y ⊗ a_x.
    """
    if min(nx, ny) < 1:
        raise ValueError("UPA dimensions must be positive")
    if wavelength_m <= 0.0:
        raise ValueError("wavelength must be positive")
    mx = np.arange(nx, dtype=float)
    my = np.arange(ny, dtype=float)
    ux = np.cos(elevation_rad) * np.cos(azimuth_rad)
    uy = np.cos(elevation_rad) * np.sin(azimuth_rad)
    ax = np.exp(-1j * 2.0 * np.pi * (dx_m / wavelength_m) * mx * ux)
    ay = np.exp(-1j * 2.0 * np.pi * (dy_m / wavelength_m) * my * uy)
    return np.kron(ay, ax).astype(np.complex128)
