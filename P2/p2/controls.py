import numpy as np
from .flight import MIX

MIX_INV = np.linalg.inv(MIX)

def u_to_r(U: np.ndarray, omega_max: float) -> np.ndarray:
    """Map virtual controls U (M x 4) to normalized rotor speed squared R (M x 4)."""
    U = np.asarray(U, dtype=float)
    return (U @ MIX.T) / (float(omega_max) ** 2)


def r_to_u(R: np.ndarray, omega_max: float) -> np.ndarray:
    """Map normalized rotor speed squared R (M x 4) to virtual controls U (M x 4)."""
    R = np.asarray(R, dtype=float)
    return (R @ MIX_INV.T) * (float(omega_max) ** 2)


def grad_u_to_grad_r(grad_U: np.ndarray, omega_max: float) -> np.ndarray:
    """Transform segment-major gradient grad_U (M x 4) into row-major R (4M,).

    Since u_m = omega_max^2 * MIX_INV @ r_m,
      d f / d r_m = omega_max^2 * MIX_INV.T @ (d f / d u_m).
    """
    grad_U = np.asarray(grad_U, dtype=float)
    grad_R = (grad_U @ MIX_INV) * (float(omega_max) ** 2)  # (M, 4)
    return grad_R.ravel()

