from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .bemt import AxialBEMT, motor_electrical_power


@dataclass(frozen=True)
class FlightParams:
    mass: float
    gravity: float
    arm: float
    Jx: float
    Jy: float
    Jz: float
    Jm: float
    Crx: float
    Cry: float
    Crz: float
    Ctx: float
    Cty: float
    Ctz: float
    omega_max: float
    Hmin: float
    phi_max: float
    theta_max: float
    terminal_speed_max: float
    I0: float
    Rm: float
    KV: float
    Ktau: float


STATE_DIM = 13
STATE_NAMES = (
    "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps",
    "phi_rad", "theta_rad", "psi_rad", "phi_dot_radps", "theta_dot_radps",
    "psi_dot_radps", "Eprop_J",
)


def body_thrust_axis(phi: float, theta: float, psi: float) -> np.ndarray:
    """Third body axis in Earth coordinates, exactly as Eq. (b3_axis)."""
    return np.array([
        np.sin(phi) * np.sin(psi) + np.sin(theta) * np.cos(phi) * np.cos(psi),
        np.sin(theta) * np.sin(psi) * np.cos(phi) - np.sin(phi) * np.cos(psi),
        np.cos(phi) * np.cos(theta),
    ], dtype=float)


def control_to_rotor_squared(u: np.ndarray) -> np.ndarray:
    u1, u2, u3, u4 = np.asarray(u, dtype=float).reshape(4)
    return 0.25 * np.array([
        u1 + u4 - 2.0 * u3,
        u1 - u4 + 2.0 * u2,
        u1 + u4 + 2.0 * u3,
        u1 - u4 - 2.0 * u2,
    ])


def control_to_rotor_speeds(u: np.ndarray, omega_max: float, tol: float = 1e-7) -> np.ndarray:
    omega_sq = control_to_rotor_squared(u)
    if np.min(omega_sq) < -tol or np.max(omega_sq) > omega_max**2 + tol:
        raise ValueError(f"Control is outside the TeX rotor-speed polytope: omega^2={omega_sq}")
    return np.sqrt(np.maximum(omega_sq, 0.0))


def rotor_speeds_to_control(omega: np.ndarray) -> np.ndarray:
    w2 = np.asarray(omega, dtype=float).reshape(4)**2
    return np.array([
        np.sum(w2),
        w2[1] - w2[3],
        w2[2] - w2[0],
        w2[0] - w2[1] + w2[2] - w2[3],
    ])


def hover_initial_state(q0: np.ndarray, velocity: np.ndarray | None = None,
                        euler_attitude: np.ndarray | None = None,
                        euler_rates: np.ndarray | None = None) -> np.ndarray:
    """User-approved stationary hover; neutral level attitude/yaw is the default."""
    q0 = np.asarray(q0, dtype=float).reshape(3)
    x0 = np.zeros(STATE_DIM, dtype=float)
    x0[:3] = q0
    if velocity is not None:
        x0[3:6] = np.asarray(velocity, dtype=float).reshape(3)
    if euler_attitude is not None:
        x0[6:9] = np.asarray(euler_attitude, dtype=float).reshape(3)
    if euler_rates is not None:
        x0[9:12] = np.asarray(euler_rates, dtype=float).reshape(3)
    return x0


def hover_control(omega_hover: float) -> np.ndarray:
    return np.array([4.0 * omega_hover**2, 0.0, 0.0, 0.0], dtype=float)


class FlightDynamics:
    def __init__(self, params: FlightParams, bemt: AxialBEMT):
        self.p = params
        self.bemt = bemt

    def rotor_loads_and_power(self, omega: np.ndarray, v_axial: float):
        thrust = np.zeros(4)
        torque = np.zeros(4)
        power = np.zeros(4)
        for j in range(4):
            _, thrust[j], torque[j] = self.bemt.calibrated_loads(float(omega[j]), v_axial)
            power[j], _ = motor_electrical_power(
                float(omega[j]), float(torque[j]), self.p.I0, self.p.Rm, self.p.KV, self.p.Ktau
            )
        return thrust, torque, power

    def rhs(self, _t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """13-state ODE, following the new TeX Eq. (4.2), (4.3), and propulsion energy."""
        p = self.p
        x = np.asarray(x, dtype=float).reshape(STATE_DIM)
        omega = control_to_rotor_speeds(u, p.omega_max)
        vx, vy, vz = x[3:6]
        phi, theta, psi = x[6:9]
        phi_dot, theta_dot, psi_dot = x[9:12]
        b3 = body_thrust_axis(phi, theta, psi)
        v_axial = float(np.dot(x[3:6], b3))
        F, Q, P = self.rotor_loads_and_power(omega, v_axial)
        F_sum = float(np.sum(F))
        omega_bar = omega[0] - omega[1] + omega[2] - omega[3]

        dx = np.zeros(STATE_DIM, dtype=float)
        dx[0:3] = x[3:6]
        dx[3] = (F_sum * b3[0] - np.sign(vx) * p.Crx * vx**2) / p.mass
        dx[4] = (F_sum * b3[1] - np.sign(vy) * p.Cry * vy**2) / p.mass
        dx[5] = (F_sum * b3[2] - p.mass * p.gravity - np.sign(vz) * p.Crz * vz**2) / p.mass
        dx[6:9] = x[9:12]
        dx[9] = (
            p.arm * (F[1] - F[3])
            + (p.Jy - p.Jz) * theta_dot * psi_dot
            - p.Jm * omega_bar * theta_dot
            - np.sign(phi_dot) * p.Ctx * phi_dot**2
        ) / p.Jx
        dx[10] = (
            p.arm * (F[2] - F[0])
            + (p.Jz - p.Jx) * phi_dot * psi_dot
            + p.Jm * omega_bar * phi_dot
            - np.sign(theta_dot) * p.Cty * theta_dot**2
        ) / p.Jy
        dx[11] = (
            Q[0] - Q[1] + Q[2] - Q[3]
            + (p.Jx - p.Jy) * theta_dot * phi_dot
            - np.sign(psi_dot) * p.Ctz * psi_dot**2
        ) / p.Jz
        dx[12] = float(np.sum(P))
        return dx

    def axial_speed(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return float(np.dot(x[3:6], body_thrust_axis(*x[6:9])))
