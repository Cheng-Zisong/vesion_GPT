from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq


@dataclass(frozen=True)
class BEMTParams:
    rho: float
    rotor_radius: float
    pitch: float
    blades: int
    kappa_root: float
    kappa_eff: float
    kappa_chord: float
    lift_slope: float
    cd0: float
    quadrature_order: int = 64  # numerical integration setting, not a physical parameter


@dataclass(frozen=True)
class HoverCalibration:
    omega_hover: float
    vi_hover: float
    raw_thrust_hover: float
    raw_torque_hover: float
    thrust_reference: float
    torque_reference: float
    kF: float
    kQ: float


class AxialBEMT:
    """Equivalent axial BEMT exactly following the new TeX equations."""

    def __init__(self, params: BEMTParams):
        self.p = params
        p = params
        self.area = math.pi * p.rotor_radius**2
        self.r_root = p.kappa_root * p.rotor_radius
        self.r_eff = p.kappa_eff * p.rotor_radius
        nodes, weights = leggauss(p.quadrature_order)
        self.r = 0.5 * (self.r_eff - self.r_root) * nodes + 0.5 * (self.r_eff + self.r_root)
        self.dr_weights = 0.5 * (self.r_eff - self.r_root) * weights
        self.chord = np.full_like(self.r, p.kappa_chord * p.rotor_radius)
        self.theta_geom = np.arctan(p.pitch / (2.0 * math.pi * self.r))
        self.calibration: HoverCalibration | None = None

    def raw_loads(self, omega: float, v_axial: float, v_induced: float) -> tuple[float, float]:
        p = self.p
        u_tan = np.maximum(float(omega) * self.r, 1e-12)
        u_ax = float(v_induced) + float(v_axial)
        speed_sq = u_tan**2 + u_ax**2
        speed = np.sqrt(speed_sq)
        inflow = np.arctan2(u_ax, u_tan)
        alpha = self.theta_geom - inflow
        cl = p.lift_slope * alpha
        dL_dr = 0.5 * p.rho * speed_sq * self.chord * cl
        dD_dr = 0.5 * p.rho * speed_sq * self.chord * p.cd0
        dF_dr = p.blades * (dL_dr * np.cos(inflow) - dD_dr * np.sin(inflow))
        dQ_dr = p.blades * self.r * (dL_dr * np.sin(inflow) + dD_dr * np.cos(inflow))
        thrust = float(np.dot(self.dr_weights, dF_dr))
        torque = float(np.dot(self.dr_weights, dQ_dr))
        return thrust, torque

    def closure_residual(self, v_induced: float, omega: float, v_axial: float) -> float:
        thrust_be, _ = self.raw_loads(omega, v_axial, v_induced)
        return thrust_be - 2.0 * self.p.rho * self.area * v_induced * abs(v_axial + v_induced)

    def solve_induced_velocity(self, omega: float, v_axial: float) -> tuple[float, float, float]:
        """Solve the unique positive root in the TeX-defined normal axial domain."""
        omega = float(omega)
        v_axial = float(v_axial)
        if omega <= 1e-8:
            return 0.0, 0.0, 0.0
        lo = 1e-8
        f_lo = self.closure_residual(lo, omega, v_axial)
        hi = max(5.0, 0.25 * omega * self.p.rotor_radius + abs(v_axial) + 2.0)
        f_hi = self.closure_residual(hi, omega, v_axial)
        while f_lo * f_hi > 0.0 and hi < 300.0:
            hi *= 1.7
            f_hi = self.closure_residual(hi, omega, v_axial)
        if f_lo * f_hi > 0.0:
            raise RuntimeError(
                "BEMT closure has no bracketed positive root in the normal axial domain: "
                f"omega={omega:.6g}, v_a={v_axial:.6g}, R(lo)={f_lo:.6g}, R(hi)={f_hi:.6g}"
            )
        vi = float(brentq(lambda v: self.closure_residual(v, omega, v_axial), lo, hi,
                          xtol=1e-10, rtol=1e-10, maxiter=100))
        thrust, torque = self.raw_loads(omega, v_axial, vi)
        if not (vi > 0.0 and thrust > 0.0 and torque > 0.0 and np.isfinite(thrust + torque)):
            raise RuntimeError(
                f"BEMT root is outside the accepted normal work domain: vi={vi}, F={thrust}, Q={torque}"
            )
        return vi, thrust, torque

    def calibrate_hover(self, mass: float, gravity: float, Ct: float, Ctau: float) -> HoverCalibration:
        omega_h = 0.5 * math.sqrt(mass * gravity / Ct)
        vi_h, F_be_h, Q_be_h = self.solve_induced_velocity(omega_h, 0.0)
        F_ref = Ct * omega_h**2  # equals mg/4 by the TeX definition
        Q_ref = Ctau * omega_h**2
        cal = HoverCalibration(
            omega_hover=omega_h,
            vi_hover=vi_h,
            raw_thrust_hover=F_be_h,
            raw_torque_hover=Q_be_h,
            thrust_reference=F_ref,
            torque_reference=Q_ref,
            kF=F_ref / F_be_h,
            kQ=Q_ref / Q_be_h,
        )
        self.calibration = cal
        return cal

    def calibrated_loads(self, omega: float, v_axial: float) -> tuple[float, float, float]:
        if self.calibration is None:
            raise RuntimeError("Call calibrate_hover before using calibrated BEMT loads")
        if omega <= 1e-8:
            return 0.0, 0.0, 0.0
        vi, F_be, Q_be = self.solve_induced_velocity(omega, v_axial)
        return vi, self.calibration.kF * F_be, self.calibration.kQ * Q_be

    def count_positive_roots(self, omega: float, v_axial: float, vi_max: float = 80.0,
                             scan_points: int = 500) -> list[float]:
        """Slow diagnostic used by tests/audits to check the TeX unique-root assumption."""
        grid = np.linspace(1e-7, vi_max, scan_points)
        vals = np.array([self.closure_residual(v, omega, v_axial) for v in grid])
        roots: list[float] = []
        for i in range(len(grid) - 1):
            if vals[i] == 0.0:
                roots.append(float(grid[i]))
            elif vals[i] * vals[i + 1] < 0.0:
                roots.append(float(brentq(lambda v: self.closure_residual(v, omega, v_axial),
                                          grid[i], grid[i + 1])))
        return roots


def motor_electrical_power(omega: float, aerodynamic_torque: float,
                           I0: float, Rm: float, KV: float, Ktau: float) -> tuple[float, dict[str, float]]:
    """TeX motor model: I=Q/Ktau+I0, N=30/pi*omega, U=N/KV+I*Rm, P=U*I."""
    current = aerodynamic_torque / Ktau + I0
    rpm = (30.0 / math.pi) * omega
    voltage = rpm / KV + current * Rm
    power = voltage * current
    return power, {"current_A": current, "rpm": rpm, "voltage_V": voltage}
