"""Control-parameterized Exact Penalty + Continuous-Time Adjoint + SQP solver for P2.

Combines Li et al. (IEEE TWC 2026) control parameterization & exact penalty
framework with continuous-time adjoint ODE integration & SINR node jumps
(inspired by Li et al., IEEE TWC 2022 & Teo et al., 2021):
  1. Invertible linear bijection between virtual controls u = [u1, u2, u3, u4]
     and normalized rotor speed squared r = omega^2 / omega_max^2 in [r_min, 1]^4,
     converting all 8M rotor polyhedral inequalities into pure box bounds.
  2. Hybrid constraint transcription:
       - Discrete active-slot communication & sensing SINR squared hinge sum Gamma_d
       - Continuous fine-grid flight-safety squared hinge integral Gamma_f
       - Terminal position/velocity & total-energy violation Omega
  3. Exact-penalty augmented NLP Q_{mu_p}(rho, zeta) solved on the positive branch
     zeta in [zeta_min, zeta_max] via SciPy SLSQP with continuous-time adjoint
     backpropagation (-d(lam)/dt = A_f^T lam + grad_x L), SINR node jumps
     (lam(t_m^-) = lam(t_m^+) + b_m), and control gradient integrals
     g_m = int_{t_{m-1}}^{t_m} B_f^T lam dt (eliminating the global 13 x 4M
     sensitivity matrix S and N x 6 x 4M geometry Jacobian G; discrete-adjoint
     and forward-sensitivity modes are retained as verification baselines).
  4. Independent original-constraint verification (`validate_original`) with
     best-feasible solution retention and refined-grid final audit.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

try:
    import clarabel as _clarabel
except Exception:
    _clarabel = None

if __package__:
    from .fixed_beam import FixedBeamEval, FixedBeamISAC, FixedP1WithBeams
    from .flight import CandidateRejected, Integrator, MIX, Replay, SegmentAdjointCache
else:
    import sys as _sys
    _p2_root = str(Path(__file__).resolve().parents[1])
    if _p2_root not in _sys.path:
        _sys.path.insert(0, _p2_root)
    from p2.fixed_beam import FixedBeamEval, FixedBeamISAC, FixedP1WithBeams
    from p2.flight import CandidateRejected, Integrator, MIX, Replay, SegmentAdjointCache


MIX_INV = np.linalg.inv(MIX)
GEOM_STATE_IDX = np.array([0, 1, 2, 6, 7, 8], dtype=int)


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


def grad_rho_to_grad_r(grad_rho: np.ndarray, M: int, omega_max: float) -> np.ndarray:
    """Transform gradient w.r.t. channel-major rho (4M,) into row-major R (4M,).

    rho layout matches Integrator's legacy forward sensitivity matrix S:
      rho = [u1_0..u1_{M-1}, u2_0..u2_{M-1}, u3_0..u3_{M-1}, u4_0..u4_{M-1}].
    """
    grad_U = np.asarray(grad_rho, dtype=float).reshape(4, M).T  # (M, 4)
    return grad_u_to_grad_r(grad_U, omega_max)


def sample_node_indices(cfg: dict) -> np.ndarray:
    """Return 0-based boundary node indices corresponding to the N scheduler slots."""
    N = int(cfg["scenario"]["N"])
    delta = float(cfg["scenario"]["delta"])
    dt_ctrl = float(cfg["p2"]["dt_control"])
    return np.rint(np.arange(N, dtype=float) * delta / dt_ctrl).astype(int)


def extract_geometry(rep: Replay, cfg: dict) -> np.ndarray:
    """Extract N x 6 scheduler-node geometry [x, y, z, phi, theta, psi]."""
    sample_idx = sample_node_indices(cfg)
    return rep.boundary[sample_idx][:, GEOM_STATE_IDX]


def discrete_adjoint_sweep(
    seg: SegmentAdjointCache,
    grad_xM_Phi_T: np.ndarray,
    b_nodes: np.ndarray,
    a_weight: float,
) -> np.ndarray:
    """Single-pass segment-level discrete adjoint backpropagation.

    Computes the exact gradient of the discrete augmented objective Q_h w.r.t.
    piecewise-constant controls U (M x 4):
      lam_M = grad_{x_M} Phi_T + b_M
      For m = M-1, ..., 0:
        grad_{u_m} Q_h = Upsilon_m^T lam_{m+1} + a * cu_m
        lam_m          = Psi_m^T lam_{m+1}     + a * cx_m + b_m
    """
    M = seg.Psi.shape[0]
    lam = np.asarray(grad_xM_Phi_T, dtype=float) + b_nodes[M]
    grad_U = np.zeros((M, 4), dtype=float)
    for m in range(M - 1, -1, -1):
        grad_U[m] = seg.Upsilon[m].T @ lam + a_weight * seg.cu[m]
        lam = seg.Psi[m].T @ lam + a_weight * seg.cx[m] + b_nodes[m]
    return grad_U


def build_terminal_adjoint_matrix(L_ref: float, vT: np.ndarray, v_T_max: float) -> np.ndarray:
    """Construct 13 x 4 terminal state gradient matrix for explicit constraints [h_q, g_v]."""
    Lam = np.zeros((13, 4), dtype=float)
    inv_L = 1.0 / float(L_ref)
    Lam[0, 0] = inv_L
    Lam[1, 1] = inv_L
    Lam[2, 2] = inv_L
    Lam[3:6, 3] = (-2.0 / max(float(v_T_max) ** 2, 1.0e-8)) * np.asarray(vT, dtype=float)
    return Lam


def terminal_adjoint_sweep(
    seg: SegmentAdjointCache,
    L_ref: float,
    vT: np.ndarray,
    v_T_max: float,
) -> np.ndarray:
    """4-column backward adjoint sweep for explicit terminal constraints (h_q, g_v).

    Returns grad_U_term of shape (M, 4, 4), where the last axis indexes
    [h_{q,x}, h_{q,y}, h_{q,z}, g_v].
    """
    M = seg.Psi.shape[0]
    Lam = build_terminal_adjoint_matrix(L_ref, vT, v_T_max)
    grad_U_term = np.zeros((M, 4, 4), dtype=float)
    for m in range(M - 1, -1, -1):
        grad_U_term[m] = seg.Upsilon[m].T @ Lam
        Lam = seg.Psi[m].T @ Lam
    return grad_U_term


VALID_GRAD_MODES = {"continuous_adjoint", "adjoint", "forward"}


@dataclass
class PenaltyParams:
    inner_solver: str = "AUTO"
    grad_mode: str = "continuous_adjoint"
    control_groups: int = 30
    explicit_terminal_constraints: bool = True
    channel_scales: tuple[float, float, float, float] = (10000.0, 2.0, 2.0, 50.0)
    lbfgs_maxcor: int = 50
    kappa: float = 1.0
    theta_p: float = 3.0
    eps_p: float = 1.0
    O_p: float = 0.1
    mu0: float = 10.0
    mu_factor: float = 10.0
    mu_max: float = 1.0e4
    zeta0: float = 0.05
    zeta_min: float = 1.0e-5
    zeta_max: float = 1.0
    r_min: float = 1.0e-6
    O_max: int = 3
    sqp_max_iter: int = 45
    sqp_ftol: float = 1.0e-8
    sqp_gtol: float = 1.0e-8
    L_ref: float = 10.0
    H_ref: float | None = None
    v_ref: float | None = None
    endpoint_tol_m: float = 0.05
    speed_tol_mps: float = 1.0e-4
    safety_tol: float = 1.0e-6
    energy_tol_J: float = 1.0e-4
    sinr_rtol: float = 1.0e-6
    improve_tol_J: float = 1.0e-4
    refine_check_factor: int = 2
    w_curv_xy: float = 0.035
    w_curv_z: float = 0.25
    w_chord_xy: float = 0.0
    w_chord_z: float = 5.0e-4
    w_vel_xy: float = 0.020
    w_spd_excess: float = 1.2e-4
    w_u_reg: float = 4.0e-4
    clarabel_max_iters: int = 25

    @classmethod
    def from_cfg(cls, cfg: dict) -> "PenaltyParams":
        p2 = cfg.get("p2", {})
        sqp = p2.get("exact_penalty_sqp", {})
        fcfg = cfg.get("flight", {})
        H_ref = sqp.get("H_ref", None)
        if H_ref is None:
            H_ref = max(float(fcfg.get("Hmin", 60.0)), 1.0)
        v_ref = sqp.get("v_ref", None)
        if v_ref is None:
            v_ref = max(float(fcfg.get("terminal_speed_max", 0.1)), 1.0e-3)
        raw_scales = sqp.get("channel_scales", [10000.0, 2.0, 2.0, 50.0])
        ch_scales = tuple(float(v) for v in raw_scales)
        if len(ch_scales) != 4:
            raise ValueError(f"channel_scales must have 4 entries, got {ch_scales}")
        M = int(p2.get("M", 180))
        cg = int(sqp.get("control_groups", 30))
        if cg <= 0 or cg > M or (M % cg != 0):
            cg = M
        grad_mode = str(sqp.get("grad_mode", "continuous_adjoint")).strip().lower()
        if grad_mode not in VALID_GRAD_MODES:
            raise ValueError(f"Unsupported grad_mode={grad_mode!r}; expected one of {sorted(VALID_GRAD_MODES)}")
        return cls(
            inner_solver=str(sqp.get("inner_solver", "AUTO")),
            grad_mode=grad_mode,
            control_groups=cg,
            explicit_terminal_constraints=bool(sqp.get("explicit_terminal_constraints", True)),
            channel_scales=ch_scales,
            lbfgs_maxcor=int(sqp.get("lbfgs_maxcor", 50)),
            kappa=float(sqp.get("kappa", 1.0)),
            theta_p=float(sqp.get("theta_p", 3.0)),
            eps_p=float(sqp.get("eps_p", 1.0)),
            O_p=float(sqp.get("O_p", 0.1)),
            mu0=float(sqp.get("mu0", 10.0)),
            mu_factor=float(sqp.get("mu_factor", 10.0)),
            mu_max=float(sqp.get("mu_max", 1.0e4)),
            zeta0=float(sqp.get("zeta0", 0.05)),
            zeta_min=float(sqp.get("zeta_min", 1.0e-5)),
            zeta_max=float(sqp.get("zeta_max", 1.0)),
            r_min=float(sqp.get("r_min", 1.0e-6)),
            O_max=int(sqp.get("O_max", 3)),
            sqp_max_iter=int(sqp.get("sqp_max_iter", 45)),
            sqp_ftol=float(sqp.get("sqp_ftol", 1.0e-8)),
            sqp_gtol=float(sqp.get("sqp_gtol", 1.0e-8)),
            L_ref=float(sqp.get("L_ref", 10.0)),
            H_ref=float(H_ref),
            v_ref=float(v_ref),
            endpoint_tol_m=float(p2.get("endpoint_tol_m", 0.05)),
            speed_tol_mps=float(sqp.get("speed_tol_mps", 1.0e-4)),
            safety_tol=float(sqp.get("safety_tol", 1.0e-6)),
            energy_tol_J=float(sqp.get("energy_tol_J", 1.0e-4)),
            sinr_rtol=float(sqp.get("sinr_rtol", 1.0e-6)),
            improve_tol_J=float(sqp.get("improve_tol_J", p2.get("epsilon_prop_J", 0.005))),
            refine_check_factor=int(sqp.get("refine_check_factor", 2)),
            w_curv_xy=float(sqp.get("w_curv_xy", 0.035)),
            w_curv_z=float(sqp.get("w_curv_z", 0.25)),
            w_chord_xy=float(sqp.get("w_chord_xy", 0.0)),
            w_chord_z=float(sqp.get("w_chord_z", 5.0e-4)),
            w_vel_xy=float(sqp.get("w_vel_xy", 0.020)),
            w_spd_excess=float(sqp.get("w_spd_excess", 1.2e-4)),
            w_u_reg=float(sqp.get("w_u_reg", 4.0e-4)),
            clarabel_max_iters=int(sqp.get("clarabel_max_iters", 25)),
        )


def validate_original(
    U: np.ndarray,
    integ: Integrator,
    isac: FixedBeamISAC,
    cfg: dict,
    params: PenaltyParams,
    *,
    rep: Replay | None = None,
    fb_eval: FixedBeamEval | None = None,
) -> tuple[dict[str, Any], Replay | None, FixedBeamEval | None]:
    """Independent verification of ALL original P2 constraints (zero slack, no penalty)."""
    fcfg = cfg["flight"]
    sc = cfg["scenario"]
    plan = isac.plan
    if rep is None:
        try:
            rep = integ.run(U, with_jac=False, guard_paths=False)
        except (CandidateRejected, ValueError, RuntimeError) as exc:
            return (
                {
                    "feasible": False,
                    "physical_feasible": False,
                    "sinr_ok": False,
                    "error": str(exc),
                    "E_prop_J": float("inf"),
                    "E_RF_J": float(plan.E_RF_J),
                    "E_cpu_J": float(plan.Ecpu),
                    "E_total_J": float("inf"),
                },
                None,
                None,
            )

    if fb_eval is None:
        fb_eval = isac.evaluate(extract_geometry(rep, cfg), need_grad=False)

    st = rep.stats
    Hmin = float(fcfg["Hmin"])
    phi_max = float(fcfg["phi_max"])
    theta_max = float(fcfg["theta_max"])
    v_max = float(fcfg["terminal_speed_max"])
    omega_max = float(fcfg["omega_max"])
    Emax = float(sc["Emax"])

    E_prop = float(rep.Eprop)
    E_RF = float(plan.E_RF_J)
    E_cpu = float(plan.Ecpu)
    E_total = E_prop + E_RF + E_cpu

    rotor_ok = bool(st["rotor_min"] > 1.0e-5 and st["rotor_max"] <= omega_max + 1.0e-5)
    alt_ok = bool(st["alt_min"] >= Hmin - params.safety_tol)
    att_ok = bool(
        st["roll_abs_max"] <= phi_max + params.safety_tol
        and st["pitch_abs_max"] <= theta_max + params.safety_tol
    )
    pos_ok = bool(st["terminal_pos_error"] <= params.endpoint_tol_m)
    vel_ok = bool(st["terminal_speed"] <= v_max + params.speed_tol_mps)
    energy_ok = bool(E_total <= Emax + params.energy_tol_J)

    # Active-slot linear SINR checks with explicit tolerance
    comm_active = fb_eval.comm_active
    sense_active = fb_eval.sense_active
    if np.any(comm_active):
        g_c = (fb_eval.gamma_c_req[comm_active] - fb_eval.gamma_c[comm_active]) / np.maximum(
            fb_eval.gamma_c_req[comm_active], 1.0e-12
        )
        max_comm_viol = float(np.max(np.maximum(0.0, g_c)))
        comm_viol_count = int(np.sum(g_c > params.sinr_rtol))
        comm_ok = bool(np.all(np.isfinite(g_c)) and comm_viol_count == 0)
    else:
        max_comm_viol = 0.0
        comm_viol_count = 0
        comm_ok = True

    if np.any(sense_active):
        g_s = (fb_eval.gamma_s_req[sense_active] - fb_eval.gamma_s[sense_active]) / np.maximum(
            fb_eval.gamma_s_req[sense_active], 1.0e-12
        )
        max_sense_viol = float(np.max(np.maximum(0.0, g_s)))
        sense_viol_count = int(np.sum(g_s > params.sinr_rtol))
        sense_ok = bool(np.all(np.isfinite(g_s)) and sense_viol_count == 0)
    else:
        max_sense_viol = 0.0
        sense_viol_count = 0
        sense_ok = True

    sinr_ok = bool(comm_ok and sense_ok)
    physical_feasible = bool(rotor_ok and alt_ok and att_ok and pos_ok and vel_ok and energy_ok)
    feasible = bool(physical_feasible and sinr_ok)

    audit = {
        "feasible": feasible,
        "physical_feasible": physical_feasible,
        "sinr_ok": sinr_ok,
        "comm_ok": comm_ok,
        "sense_ok": sense_ok,
        "rotor_ok": rotor_ok,
        "alt_ok": alt_ok,
        "att_ok": att_ok,
        "pos_ok": pos_ok,
        "vel_ok": vel_ok,
        "energy_ok": energy_ok,
        "E_prop_J": E_prop,
        "E_RF_J": E_RF,
        "E_cpu_J": E_cpu,
        "E_total_J": E_total,
        "E_margin_J": float(Emax - E_total),
        "terminal_pos_error_m": float(st["terminal_pos_error"]),
        "terminal_speed_m_s": float(st["terminal_speed"]),
        "alt_min_m": float(st["alt_min"]),
        "roll_abs_max_rad": float(st["roll_abs_max"]),
        "pitch_abs_max_rad": float(st["pitch_abs_max"]),
        "rotor_min_rad_s": float(st["rotor_min"]),
        "rotor_max_rad_s": float(st["rotor_max"]),
        "min_comm_margin": float(fb_eval.min_comm_margin),
        "min_sense_margin": float(fb_eval.min_sense_margin),
        "min_comm_rel_margin": float(fb_eval.min_comm_rel_margin),
        "min_sense_rel_margin": float(fb_eval.min_sense_rel_margin),
        "min_sinr_rel_margin": float(fb_eval.min_sinr_rel_margin),
        "max_comm_rel_violation": max_comm_viol,
        "max_sense_rel_violation": max_sense_viol,
        "max_sinr_rel_violation": max(max_comm_viol, max_sense_viol),
        "comm_violation_slots": comm_viol_count,
        "sense_violation_slots": sense_viol_count,
        "checks": {
            "rotor": rotor_ok,
            "alt": alt_ok,
            "att": att_ok,
            "pos": pos_ok,
            "vel": vel_ok,
            "energy": energy_ok,
            "sinr_comm": comm_ok,
            "sinr_sense": sense_ok,
        },
    }
    return audit, rep, fb_eval


class ExactPenaltyEvaluator:
    """Evaluates Q_{mu_p}(r, zeta) and its analytical gradient with caching.

    Supports:
      - ``grad_mode="continuous_adjoint"`` (default): continuous-time adjoint ODE
        with SINR node jumps and control gradient integral (Li 2022 + mixed jumps).
      - ``grad_mode="adjoint"``: segment-level discrete adjoint backpropagation.
      - ``grad_mode="forward"``: legacy global 13 x 4M forward sensitivity baseline.
    """

    def __init__(
        self,
        cfg: dict,
        integ: Integrator,
        isac: FixedBeamISAC,
        params: PenaltyParams,
        *,
        grad_mode: str | None = None,
    ):
        self.cfg = cfg
        self.integ = integ
        self.isac = isac
        self.params = params
        mode = str(grad_mode if grad_mode is not None else params.grad_mode).strip().lower()
        if mode not in VALID_GRAD_MODES:
            raise ValueError(f"Unsupported grad_mode={mode!r}; expected one of {sorted(VALID_GRAD_MODES)}")
        self.grad_mode = mode
        self.M = int(cfg["p2"]["M"])
        self.omega_max = float(cfg["flight"]["omega_max"])
        self.Emax = float(cfg["scenario"]["Emax"])
        self.qe = np.asarray(cfg["scenario"]["qe"], dtype=float)
        self.v_T_max = float(cfg["flight"]["terminal_speed_max"])
        self.H_ref = float(params.H_ref if params.H_ref is not None else max(float(cfg["flight"]["Hmin"]), 1.0))
        self.L_ref = float(params.L_ref)
        self.v_ref = float(params.v_ref if params.v_ref is not None else max(self.v_T_max, 1.0e-3))
        self._sample_idx = sample_node_indices(cfg)

        self.eval_count = 0
        self.bemt_fail_count = 0
        self._cache_y: np.ndarray | None = None
        self._cache_mu: float | None = None
        self._cache_result: tuple[float, np.ndarray, dict[str, Any]] | None = None

    def clear_cache(self) -> None:
        self._cache_y = None
        self._cache_mu = None
        self._cache_result = None

    def evaluate(
        self,
        y: np.ndarray,
        mu_p: float,
        *,
        need_grad: bool = True,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Evaluate augmented exact penalty objective and gradient at y = [r_flat, zeta]."""
        y = np.asarray(y, dtype=float)
        if (
            self._cache_y is not None
            and self._cache_mu == mu_p
            and self._cache_result is not None
            and np.array_equal(y, self._cache_y)
            and (not need_grad or self._cache_result[2].get("has_gradient", False))
        ):
            return self._cache_result

        self.eval_count += 1
        M = self.M
        p = self.params
        R_mat = y[: 4 * M].reshape(M, 4)
        zeta = float(y[4 * M])
        zeta_safe = max(zeta, 1.0e-12)
        eta_p = float(p.O_p * (zeta_safe ** p.eps_p))
        zeta_neg_k = zeta_safe ** (-p.kappa)
        U = r_to_u(R_mat, self.omega_max)

        use_cont_adjoint = (self.grad_mode == "continuous_adjoint")
        use_disc_adjoint = (self.grad_mode == "adjoint")
        use_any_adjoint = use_cont_adjoint or use_disc_adjoint
        try:
            if use_cont_adjoint:
                rep, gamma_f, ar_f = self.integ.run_forward_cont(
                    U, eta_p=eta_p, H_ref=self.H_ref
                )
                seg_cache = None
                grad_rho_gamma_f = None
            elif use_disc_adjoint:
                rep, gamma_f, ar_f, seg_cache = self.integ.run_with_safety_penalty_adjoint(
                    U, eta_p=eta_p, with_jac=need_grad, H_ref=self.H_ref
                )
                grad_rho_gamma_f = None
            else:
                rep, gamma_f, ar_f, grad_rho_gamma_f = self.integ.run_with_safety_penalty(
                    U, eta_p=eta_p, with_jac=need_grad, H_ref=self.H_ref
                )
                seg_cache = None
        except (CandidateRejected, ValueError, RuntimeError) as exc:
            self.bemt_fail_count += 1
            # Return finite large guard penalty so SLSQP line search backtracks cleanly.
            guard_val = 1.0e8 + 1.0e4 * float(mu_p)
            guard_grad = np.zeros_like(y)
            info = {"bemt_failed": True, "error": str(exc), "rep": None, "fb": None}
            return guard_val, guard_grad, info

        geom = extract_geometry(rep, self.cfg)
        fb = self.isac.evaluate(geom, need_grad=need_grad)

        # 1. Normalized propulsion energy objective F(rho) = E_prop / E_max
        E_prop = float(rep.Eprop)
        F_val = E_prop / self.Emax

        # 2. Discrete SINR violation Gamma_d, A_r_d, and local node gradients b_m (or forward grad)
        gamma_d = 0.0
        ar_d = 0.0
        nvar = 4 * M
        b_nodes = np.zeros((M + 1, 13), dtype=float) if (need_grad and use_any_adjoint) else None
        grad_rho_gamma_d = np.zeros(nvar, dtype=float) if (need_grad and not use_any_adjoint) else None
        geoJ = rep.G if not use_any_adjoint else None

        comm_active = fb.comm_active
        sense_active = fb.sense_active
        sample_idx = self._sample_idx
        for n in range(len(geom)):
            node_m = int(sample_idx[n])
            if comm_active[n]:
                req = float(fb.gamma_c_req[n])
                g_cn = (req - float(fb.gamma_c[n])) / req
                r_cn = g_cn - eta_p
                if r_cn > 0.0:
                    gamma_d += r_cn * r_cn
                    ar_d += r_cn
                    if need_grad:
                        assert fb.grad_z_c is not None
                        if use_any_adjoint:
                            assert b_nodes is not None
                            b_nodes[node_m, GEOM_STATE_IDX] += (
                                -2.0 * zeta_neg_k * r_cn / req
                            ) * fb.grad_z_c[n]
                        else:
                            assert grad_rho_gamma_d is not None and geoJ is not None
                            grad_rho_gamma_d += (2.0 * r_cn * (-1.0 / req)) * (geoJ[n].T @ fb.grad_z_c[n])
            if sense_active[n]:
                req = float(fb.gamma_s_req[n])
                g_sn = (req - float(fb.gamma_s[n])) / req
                r_sn = g_sn - eta_p
                if r_sn > 0.0:
                    gamma_d += r_sn * r_sn
                    ar_d += r_sn
                    if need_grad:
                        assert fb.grad_z_s is not None
                        if use_any_adjoint:
                            assert b_nodes is not None
                            b_nodes[node_m, GEOM_STATE_IDX] += (
                                -2.0 * zeta_neg_k * r_sn / req
                            ) * fb.grad_z_s[n]
                        else:
                            assert grad_rho_gamma_d is not None and geoJ is not None
                            grad_rho_gamma_d += (2.0 * r_sn * (-1.0 / req)) * (geoJ[n].T @ fb.grad_z_s[n])

        # 3. Terminal position, speed, and total-energy violation Omega(rho)
        xT = rep.boundary[-1]
        q_diff = xT[:3] - self.qe
        vT = xT[3:6]
        h_q = q_diff / self.L_ref
        g_v = (float(np.dot(vT, vT)) - self.v_T_max ** 2) / (self.v_ref ** 2)
        r_v = max(0.0, g_v)
        E_total = E_prop + float(self.isac.plan.Ecpu) + float(self.isac.plan.E_RF_J)
        g_E = (E_total - self.Emax) / self.Emax
        r_E = max(0.0, g_E)

        omega_val = float(np.dot(h_q, h_q)) + r_v * r_v + r_E * r_E

        # 4. Total violation V and exact penalty Q_{mu_p}
        V_val = gamma_d + gamma_f + omega_val
        A_r = ar_d + ar_f
        Q_val = F_val + zeta_neg_k * V_val + float(mu_p) * (zeta_safe ** p.theta_p)

        grad_y = np.zeros_like(y)
        if need_grad:
            if use_cont_adjoint:
                assert b_nodes is not None
                grad_xM_Phi_T = np.zeros(13, dtype=float)
                grad_xM_Phi_T[12] = 1.0 / self.Emax
                grad_xM_Phi_T[0:3] += zeta_neg_k * (2.0 / (self.L_ref ** 2)) * q_diff
                if r_v > 0.0:
                    grad_xM_Phi_T[3:6] += zeta_neg_k * (4.0 * r_v / (self.v_ref ** 2)) * vT
                if r_E > 0.0:
                    grad_xM_Phi_T[12] += zeta_neg_k * (2.0 * r_E / self.Emax)
                try:
                    grad_U_Q, _ = self.integ.run_backward_cont_adjoint(
                        U, rep.fine, grad_xM_Phi_T, b_nodes,
                        eta_p=eta_p, H_ref=self.H_ref, a_weight=zeta_neg_k,
                    )
                except (CandidateRejected, ValueError, RuntimeError) as exc:
                    self.bemt_fail_count += 1
                    guard_val = 1.0e8 + 1.0e4 * float(mu_p)
                    return guard_val, np.zeros_like(y), {"bemt_failed": True, "error": str(exc), "rep": None, "fb": None}
                grad_r_Q = grad_u_to_grad_r(grad_U_Q, self.omega_max)
            elif use_disc_adjoint:
                assert seg_cache is not None and b_nodes is not None
                grad_xM_Phi_T = np.zeros(13, dtype=float)
                grad_xM_Phi_T[12] = 1.0 / self.Emax
                grad_xM_Phi_T[0:3] += zeta_neg_k * (2.0 / (self.L_ref ** 2)) * q_diff
                if r_v > 0.0:
                    grad_xM_Phi_T[3:6] += zeta_neg_k * (4.0 * r_v / (self.v_ref ** 2)) * vT
                if r_E > 0.0:
                    grad_xM_Phi_T[12] += zeta_neg_k * (2.0 * r_E / self.Emax)
                grad_U_Q = discrete_adjoint_sweep(seg_cache, grad_xM_Phi_T, b_nodes, zeta_neg_k)
                grad_r_Q = grad_u_to_grad_r(grad_U_Q, self.omega_max)
            else:
                S = rep.terminal_J
                assert S is not None and grad_rho_gamma_f is not None and grad_rho_gamma_d is not None
                grad_rho_F = S[12, :] / self.Emax
                grad_rho_omega = (2.0 / (self.L_ref ** 2)) * (S[0:3, :].T @ q_diff)
                if r_v > 0.0:
                    grad_rho_omega += (4.0 * r_v / (self.v_ref ** 2)) * (S[3:6, :].T @ vT)
                if r_E > 0.0:
                    grad_rho_omega += (2.0 * r_E) * grad_rho_F

                grad_rho_V = grad_rho_gamma_d + grad_rho_gamma_f + grad_rho_omega
                grad_rho_Q = grad_rho_F + zeta_neg_k * grad_rho_V
                grad_r_Q = grad_rho_to_grad_r(grad_rho_Q, M, self.omega_max)

            dV_dzeta = -2.0 * p.O_p * p.eps_p * (zeta_safe ** (p.eps_p - 1.0)) * A_r
            dQ_dzeta = (
                (-p.kappa) * (zeta_safe ** (-p.kappa - 1.0)) * V_val
                + zeta_neg_k * dV_dzeta
                + float(mu_p) * p.theta_p * (zeta_safe ** (p.theta_p - 1.0))
            )
            grad_y[: 4 * M] = grad_r_Q
            grad_y[4 * M] = dQ_dzeta

        info = {
            "bemt_failed": False,
            "has_gradient": need_grad,
            "grad_mode": self.grad_mode,
            "Q": float(Q_val),
            "F": float(F_val),
            "E_prop_J": E_prop,
            "V": float(V_val),
            "Gamma_d": float(gamma_d),
            "Gamma_f": float(gamma_f),
            "Omega": float(omega_val),
            "A_r": float(A_r),
            "zeta": zeta,
            "rep": rep,
            "fb": fb,
            "U": U,
        }
        res = (float(Q_val), grad_y, info)
        self._cache_y = y.copy()
        self._cache_mu = mu_p
        self._cache_result = res
        return res


class P2ExactPenaltySQP:
    """Exact Penalty + Continuous-Time Adjoint + SQP trajectory optimizer for P2."""

    objective_mode = "E_PROP_ONLY_EXACT_PENALTY_SQP"

    def __init__(
        self,
        cfg: dict,
        plan_csv: str | Path,
        *,
        progress_log: str | Path | None = None,
        beams_npz: str | Path | None = None,
        grad_mode: str | None = None,
    ):
        self.cfg = cfg
        self.params = PenaltyParams.from_cfg(cfg)
        if grad_mode is not None:
            mode = str(grad_mode).strip().lower()
            if mode not in VALID_GRAD_MODES:
                raise ValueError(f"Unsupported grad_mode={mode!r}; expected one of {sorted(VALID_GRAD_MODES)}")
            self.params.grad_mode = mode
        self.integ = Integrator(cfg)
        self.plan = FixedP1WithBeams(plan_csv, cfg, beams_npz=beams_npz)
        self.isac = FixedBeamISAC(cfg, self.plan)
        self.progress_log = Path(progress_log) if progress_log is not None else None

    def geometry(self, rep: Replay) -> np.ndarray:
        return extract_geometry(rep, self.cfg)

    def audit(self, rep: Replay, fb_eval: FixedBeamEval | None = None) -> dict[str, Any]:
        aud, _, _ = validate_original(
            rep.controls, self.integ, self.isac, self.cfg, self.params, rep=rep, fb_eval=fb_eval
        )
        return aud

    def _log_event(self, event: dict[str, Any]) -> None:
        if self.progress_log is None:
            return
        self.progress_log.parent.mkdir(parents=True, exist_ok=True)
        with self.progress_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def run(
        self,
        U_init: np.ndarray,
        max_outer_iters: int | None = None,
        *,
        sqp_max_iter: int | None = None,
        baseline_rep: Replay | None = None,
        baseline_eval: FixedBeamEval | None = None,
    ) -> tuple[np.ndarray, dict[str, Any], Replay]:
        """Run penalty-continuation SQP with independent original-constraint verification."""
        t0 = time.perf_counter()
        p = self.params
        O_max = int(max_outer_iters) if max_outer_iters is not None else p.O_max
        inner_max_iter = int(sqp_max_iter) if sqp_max_iter is not None else p.sqp_max_iter
        U0 = np.asarray(U_init, dtype=float).copy()
        M = int(self.cfg["p2"]["M"])
        omega_max = float(self.cfg["flight"]["omega_max"])

        # Step 1: Independent verification of initial trajectory
        base_audit, base_rep, base_fb = validate_original(
            U0, self.integ, self.isac, self.cfg, p, rep=baseline_rep, fb_eval=baseline_eval
        )
        if base_rep is None:
            raise RuntimeError(f"Initial trajectory failed BEMT integration: {base_audit.get('error')}")

        best_U = U0.copy()
        best_rep = base_rep
        best_fb = base_fb
        best_audit = dict(base_audit)
        best_E = float(best_audit["E_prop_J"]) if best_audit["feasible"] else float("inf")
        accepted_updates = 0
        feasible_archive: list[tuple[float, np.ndarray, Replay, FixedBeamEval | None, dict[str, Any]]] = []
        if base_audit["feasible"]:
            feasible_archive.append((best_E, U0.copy(), base_rep, base_fb, dict(base_audit)))

        # Step 2: Physics-aware staged Z-corridor (aligns with V33's staged z-trust so early rounds
        # prioritize 2D XY straightening & horizontal deceleration before gentle 3D altitude descent)
        # plus safe per-round incremental control bounds to eliminate BEMT-failure Hessian corruption.
        state_trust_max_m = float(self.cfg.get("p2", {}).get("state_trust_max_m", 2.0))
        early_z_locked = bool(M >= 20 and state_trust_max_m <= 0.5)
        z_corridor_enabled = bool(M >= 20)
        q0_z = float(self.cfg["scenario"]["q0"][2])
        qe_z = float(self.cfg["scenario"]["qe"][2])
        z_ceil = max(q0_z, qe_z) + 0.5
        dz_cap = max(2.5, 20.0 * state_trust_max_m) if early_z_locked else max(6.0, 3.0 * state_trust_max_m)

        w2_max = omega_max ** 2
        u_lo_glob = np.array(
            [0.12 * 4.0 * w2_max, -0.05 * 4.0 * w2_max, -0.05 * 4.0 * w2_max, -0.03 * 4.0 * w2_max],
            dtype=float,
        )
        u_hi_glob = np.array(
            [0.88 * 4.0 * w2_max, 0.05 * 4.0 * w2_max, 0.05 * 4.0 * w2_max, 0.03 * 4.0 * w2_max],
            dtype=float,
        )
        if M >= 20:
            # Balanced channel scales matching physical dF/du magnitudes (~1e-4 per unit z across u1, u2, u3)
            # and safe per-round incremental control box eliminating BEMT-failure Hessian corruption.
            s_u_base = np.array([10000.0, 1.5, 1.5, 10.0], dtype=float)
            if early_z_locked:
                du_box_base = np.array([25000.0, 15.0, 15.0, 100.0], dtype=float)
            else:
                du_box_base = np.array([35000.0, 18.0, 18.0, 120.0], dtype=float)
        else:
            s_u_base = np.asarray(p.channel_scales, dtype=float)
            du_box_base = np.array([0.35 * 4.0 * w2_max, 0.04 * 4.0 * w2_max, 0.04 * 4.0 * w2_max, 0.02 * 4.0 * w2_max], dtype=float)

        Emax = float(self.cfg["scenario"]["Emax"])
        qe = np.asarray(self.cfg["scenario"]["qe"], dtype=float)
        v_T_max = float(self.cfg["flight"]["terminal_speed_max"])
        H_ref = float(p.H_ref if p.H_ref is not None else max(float(self.cfg["flight"]["Hmin"]), 1.0))
        L_ref = float(p.L_ref)
        v_ref = float(p.v_ref if p.v_ref is not None else max(v_T_max, 1.0e-3))

        inner_raw = str(p.inner_solver).strip().upper()
        use_cont_adjoint = (p.grad_mode == "continuous_adjoint")
        if inner_raw in ("AUTO", "CLARABEL_TR"):
            resolved_inner = (
                "CLARABEL_TR"
                if (M >= 20 and use_cont_adjoint and _clarabel is not None)
                else "SLSQP"
            )
        else:
            resolved_inner = inner_raw
        inner_method = resolved_inner
        use_explicit_term = bool(p.explicit_terminal_constraints and resolved_inner == "SLSQP")
        use_disc_adjoint = (p.grad_mode == "adjoint")
        use_any_adjoint = use_cont_adjoint or use_disc_adjoint
        vh_init_mean = float(np.mean(np.hypot(base_rep.boundary[:, 3], base_rep.boundary[:, 4])))
        smooth_decay = float(np.clip((vh_init_mean - 4.4) / 1.8, 0.0, 1.0)) if M >= 20 else 0.0
        q0_xy = np.asarray(self.cfg["scenario"]["q0"][:2], dtype=float)
        qe_xy = np.asarray(self.cfg["scenario"]["qe"][:2], dtype=float)
        T_horizon = float(M) * float(self.cfg["p2"]["dt_control"])
        v_cruise_ref = max(4.2, 1.25 * float(np.linalg.norm(qe_xy - q0_xy)) / max(T_horizon, 1.0))
        z_round_ref = base_rep.boundary[:, 2].copy()
        z_round_step_band = max(0.8, 1.5 * state_trust_max_m) if early_z_locked else max(2.5, 1.5 * state_trust_max_m)
        z_round_lo = np.maximum(float(self.cfg["flight"]["Hmin"]), np.minimum(z_round_ref, z_ceil) - z_round_step_band)
        z_round_hi = np.full(M + 1, z_ceil, dtype=float)
        sample_idx = sample_node_indices(self.cfg)
        history: list[dict[str, Any]] = []
        eval_stats = {"eval_count": 0, "bemt_fail_count": 0}

        def _compute_smooth_reg(
            U_cur: np.ndarray,
            boundary: np.ndarray,
            curv_scale: float,
            b_target: np.ndarray | None,
        ) -> tuple[float, np.ndarray | None]:
            """K-agnostic 3D curvature, horizontal velocity leveling, and control diff smoothing."""
            if M < 20 or curv_scale <= 0.0:
                return 0.0, None
            reg_tot = 0.0
            q_nodes = boundary[:, 0:3]
            for stride, w_xy_base, w_z_base in (
                (1, float(p.w_curv_xy), float(p.w_curv_z)),
                (4, float(p.w_chord_xy), float(p.w_chord_z)),
                (12, 0.0, 2.0e-5),
                (24, 0.0, 1.0e-5),
            ):
                if M <= 2 * stride:
                    continue
                w_xy_eff = w_xy_base * float(curv_scale)
                w_z_eff = w_z_base * float(curv_scale)
                if w_xy_eff <= 0.0 and w_z_eff <= 0.0:
                    continue
                d2_q = q_nodes[2 * stride :] - 2.0 * q_nodes[stride:-stride] + q_nodes[: -2 * stride]
                reg_tot += (
                    w_xy_eff * float(np.sum(d2_q[:, 0:2] * d2_q[:, 0:2]))
                    + w_z_eff * float(np.sum(d2_q[:, 2] * d2_q[:, 2]))
                ) / float(M)
                if b_target is not None:
                    g_d2 = np.empty_like(d2_q)
                    g_d2[:, 0:2] = (2.0 * w_xy_eff / float(M)) * d2_q[:, 0:2]
                    g_d2[:, 2] = (2.0 * w_z_eff / float(M)) * d2_q[:, 2]
                    b_target[2 * stride :, 0:3] += g_d2
                    b_target[stride:-stride, 0:3] -= 2.0 * g_d2
                    b_target[: -2 * stride, 0:3] += g_d2

            # Multi-scale 3rd-difference altitude jerk penalty: zero on flat or parabolic U-bowls,
            # suppresses W-shaped middle humps across K >= 3 multi-target missions.
            z_nodes = q_nodes[:, 2]
            for stride3, w_z3_base in ((8, 1.2e-4), (16, 8.0e-5)):
                if M <= 3 * stride3:
                    continue
                w_z3 = w_z3_base * float(curv_scale)
                d3_z = (
                    z_nodes[3 * stride3 :]
                    - 3.0 * z_nodes[2 * stride3 : -stride3]
                    + 3.0 * z_nodes[stride3 : -2 * stride3]
                    - z_nodes[: -3 * stride3]
                )
                reg_tot += (w_z3 / float(M)) * float(np.sum(d3_z * d3_z))
                if b_target is not None:
                    g_d3 = (2.0 * w_z3 / float(M)) * d3_z
                    b_target[3 * stride3 :, 2] += g_d3
                    b_target[2 * stride3 : -stride3, 2] -= 3.0 * g_d3
                    b_target[stride3 : -2 * stride3, 2] += 3.0 * g_d3
                    b_target[: -3 * stride3, 2] -= g_d3

            # Horizontal velocity temporal smoothness (flattens acceleration/deceleration surges)
            w_vel = float(p.w_vel_xy) * float(curv_scale)
            if w_vel > 0.0:
                v_xy = boundary[:, 3:5]
                dv_xy = v_xy[1:] - v_xy[:-1]
                reg_tot += (w_vel / float(M)) * float(np.sum(dv_xy * dv_xy))
                if b_target is not None:
                    g_dv = (2.0 * w_vel / float(M)) * dv_xy
                    b_target[1:, 3:5] += g_dv
                    b_target[:-1, 3:5] -= g_dv

            # K-agnostic soft cruise-speed leveling above v_cruise_ref
            w_spd = float(p.w_spd_excess) * float(curv_scale)
            if w_spd > 0.0:
                v_xy_n = boundary[1:, 3:5]
                vh = np.hypot(v_xy_n[:, 0], v_xy_n[:, 1])
                excess = np.maximum(0.0, vh - v_cruise_ref)
                if np.any(excess > 0.0):
                    reg_tot += (w_spd / float(M)) * float(np.sum(excess * excess))
                    if b_target is not None:
                        ratio = np.where(vh > 1.0e-8, excess / np.maximum(vh, 1.0e-8), 0.0)
                        g_sp = (2.0 * w_spd / float(M)) * ratio[:, None] * v_xy_n
                        b_target[1:, 3:5] += g_sp

            grad_u_reg = None
            w_u_reg = float(p.w_u_reg) * float(curv_scale)
            if w_u_reg > 0.0:
                s_reg = np.array([15000.0, 20.0, 20.0, 100.0], dtype=float)
                diff_u = (U_cur[1:] - U_cur[:-1]) / s_reg[None, :]
                reg_tot += (w_u_reg / float(M)) * float(np.sum(diff_u * diff_u))
                grad_u_reg = np.zeros_like(U_cur)
                g_step = (2.0 * w_u_reg / float(M)) * (diff_u / s_reg[None, :])
                grad_u_reg[1:] += g_step
                grad_u_reg[:-1] -= g_step

            # Smooth per-round z-corridor guard (honors early_z_locked & z_ceil consistently in merit + adjoint)
            if z_corridor_enabled:
                dz_ceil_ref = max(z_ceil - float(self.cfg["flight"]["Hmin"]), 1.0)
                vcz_hi = np.maximum(0.0, (boundary[:, 2] - z_round_hi) / dz_ceil_ref)
                vcz_lo = np.maximum(0.0, (z_round_lo - boundary[:, 2]) / dz_ceil_ref)
                if np.any(vcz_hi > 0.0) or np.any(vcz_lo > 0.0):
                    w_zc = 0.15 * float(curv_scale)
                    reg_tot += (w_zc / float(M)) * float(np.sum(vcz_hi * vcz_hi) + np.sum(vcz_lo * vcz_lo))
                    if b_target is not None:
                        b_target[:, 2] += (2.0 * w_zc / (float(M) * dz_ceil_ref)) * (vcz_hi - vcz_lo)
            return float(reg_tot), grad_u_reg

        # Track feasible candidates encountered along outer continuation
        def _check_and_update_best(U_cand: np.ndarray, rep_cand: Replay | None, fb_cand: FixedBeamEval | None) -> dict[str, Any]:
            nonlocal best_U, best_rep, best_fb, best_audit, best_E, accepted_updates
            aud, rep_v, fb_v = validate_original(
                U_cand, self.integ, self.isac, self.cfg, p, rep=rep_cand, fb_eval=fb_cand
            )
            if aud["feasible"]:
                assert rep_v is not None
                e_cand = float(aud["E_prop_J"])
                feasible_archive.append((e_cand, U_cand.copy(), rep_v, fb_v, dict(aud)))
                if not best_audit["feasible"] or e_cand < best_E - p.improve_tol_J:
                    best_U = U_cand.copy()
                    best_rep = rep_v
                    best_fb = fb_v
                    best_audit = dict(aud)
                    best_E = e_cand
                    accepted_updates += 1
            return aud

        def _run_stage(
            U_ref: np.ndarray,
            rep_ref: Replay,
            G_stage: int,
            O_stage: int,
            iter_stage: int,
            s_u: np.ndarray,
            du_box: np.ndarray,
            stage_tag: str,
            stage_integ: Integrator | None = None,
            curv_scale: float = 1.0,
        ) -> None:
            work_integ = stage_integ if stage_integ is not None else self.integ
            exact_grid_stage = (work_integ is self.integ)
            W = M // G_stage
            z_base = rep_ref.boundary[:, 2].copy()
            z_lo_floor = max(float(self.cfg["flight"]["Hmin"]), min(q0_z, qe_z, float(np.min(z_base))) - dz_cap)
            dz_ref = max(dz_cap, 1.0)
            w_z = 1.0 / float(M)

            u_lo = np.minimum(u_lo_glob, np.min(U_ref, axis=0) - s_u)
            u_hi = np.maximum(u_hi_glob, np.max(U_ref, axis=0) + s_u)
            U0_grp_min = U_ref.reshape(G_stage, W, 4).min(axis=1)
            U0_grp_max = U_ref.reshape(G_stage, W, 4).max(axis=1)
            du_lo_grp = np.maximum(u_lo[None, :] - U0_grp_min, -du_box[None, :])
            du_hi_grp = np.minimum(u_hi[None, :] - U0_grp_max, du_box[None, :])
            du_lo_grp = np.minimum(du_lo_grp, -1.0e-3 * s_u[None, :])
            du_hi_grp = np.maximum(du_hi_grp, 1.0e-3 * s_u[None, :])
            lo_z = np.concatenate([(du_lo_grp / s_u[None, :]).ravel(), [p.zeta_min]])
            hi_z = np.concatenate([(du_hi_grp / s_u[None, :]).ravel(), [p.zeta_max]])
            bounds = list(zip(lo_z.tolist(), hi_z.tolist()))

            z_trial = np.zeros(4 * G_stage + 1, dtype=float)
            z_trial[-1] = float(np.clip(p.zeta0, p.zeta_min, p.zeta_max))
            mu_p = float(p.mu0)
            cache: dict[str, Any] = {"z": None, "mu": None, "mode": None, "data": None}

            def _rho_to_z_u(vec_rho: np.ndarray) -> np.ndarray:
                arr = vec_rho.reshape(4, M).T.reshape(G_stage, W, 4).sum(axis=1) * s_u[None, :]
                return arr.ravel()

            def _u_to_z_u(grad_U: np.ndarray) -> np.ndarray:
                arr = grad_U.reshape(G_stage, W, 4).sum(axis=1) * s_u[None, :]
                return arr.ravel()

            def _eval_grouped(z_vec: np.ndarray, mu_val: float, *, include_terminal_in_penalty: bool) -> dict[str, Any]:
                nonlocal stage_low_E, stage_low_U
                z_vec = np.asarray(z_vec, dtype=float)
                mode_key = (mu_val, include_terminal_in_penalty)
                if cache["z"] is not None and cache["mode"] == mode_key and np.array_equal(z_vec, cache["z"]):
                    return cache["data"]

                eval_stats["eval_count"] += 1
                dU_grp = z_vec[:-1].reshape(G_stage, 4) * s_u[None, :]
                U_cur = U_ref + np.repeat(dU_grp, W, axis=0)
                zeta = float(max(z_vec[-1], 1.0e-12))
                eta_p = float(p.O_p * (zeta ** p.eps_p))
                z_nk = zeta ** (-p.kappa)

                try:
                    if use_cont_adjoint:
                        rep, gamma_f, ar_f = work_integ.run_forward_cont(
                            U_cur, eta_p=eta_p, H_ref=H_ref
                        )
                        seg_cache = None
                        grad_rho_gamma_f = None
                    elif use_disc_adjoint:
                        rep, gamma_f, ar_f, seg_cache = work_integ.run_with_safety_penalty_adjoint(
                            U_cur, eta_p=eta_p, with_jac=True, H_ref=H_ref
                        )
                        grad_rho_gamma_f = None
                    else:
                        rep, gamma_f, ar_f, grad_rho_gamma_f = work_integ.run_with_safety_penalty(
                            U_cur, eta_p=eta_p, with_jac=True, H_ref=H_ref
                        )
                        seg_cache = None
                except (CandidateRejected, ValueError, RuntimeError) as exc:
                    eval_stats["bemt_fail_count"] += 1
                    data = {
                        "bemt_failed": True,
                        "error": str(exc),
                        "Q": 1.0e8 + 1.0e4 * float(mu_val),
                        "gQ": np.zeros_like(z_vec),
                        "hq": np.full(3, 1.0e3, dtype=float),
                        "Jhq": np.zeros((3, len(z_vec)), dtype=float),
                        "gv": -1.0e3,
                        "Jgv": np.zeros(len(z_vec), dtype=float),
                        "V": 1.0e8,
                        "Gamma_d": 1.0e8,
                        "Gamma_f": 1.0e8,
                        "Omega": 1.0e8,
                        "U": U_cur,
                        "rep": None,
                        "fb": None,
                    }
                    cache.update({"z": z_vec.copy(), "mode": mode_key, "data": data})
                    return data

                geom = extract_geometry(rep, self.cfg)
                fb = self.isac.evaluate(geom, need_grad=True)
                E_prop = float(rep.Eprop)
                F_val = E_prop / Emax

                # Discrete active-slot SINR violation Gamma_d and local node gradients
                # Small interior safety buffer (1e-4 for full-horizon runs) prevents solutions
                # from sitting right on the dt=0.05s boundary and failing dt=0.025s refined audit.
                sinr_buf = 1.0e-4 if M >= 20 else 0.0
                gamma_d = 0.0
                ar_d = 0.0
                b_nodes = np.zeros((M + 1, 13), dtype=float) if use_any_adjoint else None
                grad_rho_gd = np.zeros(4 * M, dtype=float) if not use_any_adjoint else None
                geoJ = rep.G if not use_any_adjoint else None
                for n in range(len(geom)):
                    node_m = int(sample_idx[n])
                    if fb.comm_active[n]:
                        req = float(fb.gamma_c_req[n])
                        r_cn = (req - float(fb.gamma_c[n])) / req + sinr_buf - eta_p
                        if r_cn > 0.0:
                            gamma_d += r_cn * r_cn
                            ar_d += r_cn
                            assert fb.grad_z_c is not None
                            if use_any_adjoint:
                                assert b_nodes is not None
                                b_nodes[node_m, GEOM_STATE_IDX] += (
                                    -2.0 * z_nk * r_cn / req
                                ) * fb.grad_z_c[n]
                            else:
                                assert grad_rho_gd is not None and geoJ is not None
                                grad_rho_gd += (2.0 * r_cn * (-1.0 / req)) * (geoJ[n].T @ fb.grad_z_c[n])
                    if fb.sense_active[n]:
                        req = float(fb.gamma_s_req[n])
                        r_sn = (req - float(fb.gamma_s[n])) / req + sinr_buf - eta_p
                        if r_sn > 0.0:
                            gamma_d += r_sn * r_sn
                            ar_d += r_sn
                            assert fb.grad_z_s is not None
                            if use_any_adjoint:
                                assert b_nodes is not None
                                b_nodes[node_m, GEOM_STATE_IDX] += (
                                    -2.0 * z_nk * r_sn / req
                                ) * fb.grad_z_s[n]
                            else:
                                assert grad_rho_gd is not None and geoJ is not None
                                grad_rho_gd += (2.0 * r_sn * (-1.0 / req)) * (geoJ[n].T @ fb.grad_z_s[n])

                # Smooth per-round vertical corridor (flat lower floor avoids cloning upward peaks) + ceiling
                gamma_z = 0.0
                reg_curv = 0.0
                if z_corridor_enabled:
                    z_traj = rep.boundary[:, 2]
                    for m_node in range(1, M):
                        z_hi_m = min(float(z_base[m_node]) + dz_cap, z_ceil)
                        z_lo_m = z_lo_floor
                        zm = float(z_traj[m_node])
                        if zm > z_hi_m:
                            rz = (zm - z_hi_m) / dz_ref
                            gamma_z += w_z * rz * rz
                            if use_any_adjoint:
                                assert b_nodes is not None
                                b_nodes[m_node, 2] += 2.0 * z_nk * w_z * rz / dz_ref
                            elif geoJ is not None and m_node < len(geoJ):
                                assert grad_rho_gd is not None
                                grad_rho_gd += (2.0 * w_z * rz / dz_ref) * geoJ[m_node, 2, :]
                        elif zm < z_lo_m:
                            rz = (z_lo_m - zm) / dz_ref
                            gamma_z += w_z * rz * rz
                            if use_any_adjoint:
                                assert b_nodes is not None
                                b_nodes[m_node, 2] -= 2.0 * z_nk * w_z * rz / dz_ref
                            elif geoJ is not None and m_node < len(geoJ):
                                assert grad_rho_gd is not None
                                grad_rho_gd -= (2.0 * w_z * rz / dz_ref) * geoJ[m_node, 2, :]

                # K-agnostic multi-scale 3D curvature, horizontal velocity leveling, and control diff smoothness
                reg_smooth = 0.0
                grad_U_reg = None
                if M >= 20 and curv_scale > 0.0 and use_any_adjoint:
                    assert b_nodes is not None
                    reg_smooth, grad_U_reg = _compute_smooth_reg(U_cur, rep.boundary, curv_scale, b_nodes)
                reg_curv = reg_smooth
                reg_u = 0.0

                # Energy violation
                E_tot = E_prop + float(self.plan.Ecpu) + float(self.plan.E_RF_J)
                r_E = max(0.0, (E_tot - Emax) / Emax)

                # Terminal position & velocity residuals
                xT = rep.boundary[-1]
                q_diff = xT[:3] - qe
                vT = xT[3:6]
                h_q = q_diff / L_ref
                g_v_pen = (float(np.dot(vT, vT)) - v_T_max ** 2) / (v_ref ** 2)
                r_v = max(0.0, g_v_pen)
                omega_val = float(np.dot(h_q, h_q)) + r_v * r_v + r_E * r_E

                if include_terminal_in_penalty:
                    V_val = gamma_d + gamma_f + gamma_z + omega_val
                else:
                    V_val = gamma_d + gamma_f + gamma_z + r_E * r_E

                A_r = ar_d + ar_f
                Q_val = F_val + reg_curv + reg_u + z_nk * V_val + float(mu_val) * (zeta ** p.theta_p)

                gQ = np.zeros_like(z_vec)
                Jhq = np.zeros((3, len(z_vec)), dtype=float)
                gv_ineq = (v_T_max ** 2 - float(np.dot(vT, vT))) / max(v_T_max ** 2, 1.0e-8)
                Jgv = np.zeros(len(z_vec), dtype=float)

                if use_cont_adjoint:
                    assert b_nodes is not None
                    grad_xM_Phi_T = np.zeros(13, dtype=float)
                    grad_xM_Phi_T[12] = 1.0 / Emax
                    if include_terminal_in_penalty:
                        grad_xM_Phi_T[0:3] += z_nk * (2.0 / (L_ref ** 2)) * q_diff
                        if r_v > 0.0:
                            grad_xM_Phi_T[3:6] += z_nk * (4.0 * r_v / (v_ref ** 2)) * vT
                    if r_E > 0.0:
                        grad_xM_Phi_T[12] += z_nk * (2.0 * r_E / Emax)
                    Lam_T = build_terminal_adjoint_matrix(L_ref, vT, v_T_max) if not include_terminal_in_penalty else None
                    try:
                        grad_U_Q, grad_U_term = work_integ.run_backward_cont_adjoint(
                            U_cur, rep.fine, grad_xM_Phi_T, b_nodes,
                            eta_p=eta_p, H_ref=H_ref, a_weight=z_nk, term_Lam_T=Lam_T,
                        )
                    except (CandidateRejected, ValueError, RuntimeError) as exc:
                        eval_stats["bemt_fail_count"] += 1
                        data = {
                            "bemt_failed": True, "error": str(exc),
                            "Q": 1.0e8 + 1.0e4 * float(mu_val), "gQ": np.zeros_like(z_vec),
                            "hq": np.full(3, 1.0e3, dtype=float), "Jhq": np.zeros((3, len(z_vec)), dtype=float),
                            "gv": -1.0e3, "Jgv": np.zeros(len(z_vec), dtype=float),
                            "V": 1.0e8, "Gamma_d": 1.0e8, "Gamma_f": 1.0e8, "Omega": 1.0e8,
                            "U": U_cur, "rep": None, "fb": None,
                        }
                        cache.update({"z": z_vec.copy(), "mode": mode_key, "data": data})
                        return data
                    if grad_U_reg is not None:
                        grad_U_Q = grad_U_Q + grad_U_reg
                    gQ[:-1] = _u_to_z_u(grad_U_Q)
                    if not include_terminal_in_penalty:
                        assert grad_U_term is not None
                        for ax in range(3):
                            Jhq[ax, :-1] = _u_to_z_u(grad_U_term[:, :, ax])
                        Jgv[:-1] = _u_to_z_u(grad_U_term[:, :, 3])
                elif use_disc_adjoint:
                    assert seg_cache is not None and b_nodes is not None
                    grad_xM_Phi_T = np.zeros(13, dtype=float)
                    grad_xM_Phi_T[12] = 1.0 / Emax
                    if include_terminal_in_penalty:
                        grad_xM_Phi_T[0:3] += z_nk * (2.0 / (L_ref ** 2)) * q_diff
                        if r_v > 0.0:
                            grad_xM_Phi_T[3:6] += z_nk * (4.0 * r_v / (v_ref ** 2)) * vT
                    if r_E > 0.0:
                        grad_xM_Phi_T[12] += z_nk * (2.0 * r_E / Emax)
                    grad_U_Q = discrete_adjoint_sweep(seg_cache, grad_xM_Phi_T, b_nodes, z_nk)
                    if grad_U_reg is not None:
                        grad_U_Q = grad_U_Q + grad_U_reg
                    gQ[:-1] = _u_to_z_u(grad_U_Q)

                    if not include_terminal_in_penalty:
                        grad_U_term = terminal_adjoint_sweep(seg_cache, L_ref, vT, v_T_max)
                        for ax in range(3):
                            Jhq[ax, :-1] = _u_to_z_u(grad_U_term[:, :, ax])
                        Jgv[:-1] = _u_to_z_u(grad_U_term[:, :, 3])
                else:
                    S = rep.terminal_J
                    assert S is not None and grad_rho_gamma_f is not None and grad_rho_gd is not None
                    grad_rho_F = S[12, :] / Emax
                    if include_terminal_in_penalty:
                        grad_rho_omega = (2.0 / (L_ref ** 2)) * (S[0:3, :].T @ q_diff)
                        if r_v > 0.0:
                            grad_rho_omega += (4.0 * r_v / (v_ref ** 2)) * (S[3:6, :].T @ vT)
                        if r_E > 0.0:
                            grad_rho_omega += (2.0 * r_E) * grad_rho_F
                        grad_rho_V = grad_rho_gd + grad_rho_gamma_f + grad_rho_omega
                    else:
                        grad_rho_V = grad_rho_gd + grad_rho_gamma_f
                        if r_E > 0.0:
                            grad_rho_V = grad_rho_V + (2.0 * r_E) * grad_rho_F
                    grad_rho_Q = grad_rho_F + z_nk * grad_rho_V
                    gQ[:-1] = _rho_to_z_u(grad_rho_Q)

                    for ax in range(3):
                        Jhq[ax, :-1] = _rho_to_z_u(S[ax, :]) / L_ref
                    Jgv[:-1] = _rho_to_z_u(-2.0 * (S[3:6, :].T @ vT)) / max(v_T_max ** 2, 1.0e-8)

                dV_dz = -2.0 * p.O_p * p.eps_p * (zeta ** (p.eps_p - 1.0)) * A_r
                gQ[-1] = (
                    (-p.kappa) * (zeta ** (-p.kappa - 1.0)) * V_val
                    + z_nk * dV_dz
                    + float(mu_val) * p.theta_p * (zeta ** (p.theta_p - 1.0))
                )

                data = {
                    "bemt_failed": False,
                    "Q": float(Q_val),
                    "gQ": gQ,
                    "hq": h_q,
                    "Jhq": Jhq,
                    "gv": float(gv_ineq),
                    "Jgv": Jgv,
                    "V": float(V_val),
                    "Gamma_d": float(gamma_d),
                    "Gamma_f": float(gamma_f),
                    "Gamma_z": float(gamma_z),
                    "Omega": float(omega_val),
                    "U": U_cur,
                    "rep": rep,
                    "fb": fb,
                }
                cache.update({"z": z_vec.copy(), "mode": mode_key, "data": data})
                # Zero-cost tracking of strictly feasible iterates encountered during search
                if (
                    E_prop < best_E - p.improve_tol_J
                    and float(np.linalg.norm(q_diff)) <= p.endpoint_tol_m
                    and float(np.linalg.norm(vT)) <= v_T_max + p.speed_tol_mps
                    and fb.sinr_ok
                ):
                    if exact_grid_stage:
                        _check_and_update_best(U_cur, rep, fb)
                    elif E_prop < stage_low_E - 1.0:
                        stage_low_E = E_prop
                        stage_low_U = U_cur.copy()
                return data

            stage_low_E = float(best_E)
            stage_low_U: np.ndarray | None = None
            # Outer penalty continuation loop for this stage
            for o in range(O_stage):
                o_t0 = time.perf_counter()
                evals_before = eval_stats["eval_count"]
                inc_term = not use_explicit_term

                def _obj_and_grad(z_vec: np.ndarray) -> tuple[float, np.ndarray]:
                    d = _eval_grouped(z_vec, mu_p, include_terminal_in_penalty=inc_term)
                    return d["Q"], d["gQ"]

                if use_explicit_term:
                    cons = [
                        {
                            "type": "eq",
                            "fun": lambda z: _eval_grouped(z, mu_p, include_terminal_in_penalty=False)["hq"],
                            "jac": lambda z: _eval_grouped(z, mu_p, include_terminal_in_penalty=False)["Jhq"],
                        },
                        {
                            "type": "ineq",
                            "fun": lambda z: _eval_grouped(z, mu_p, include_terminal_in_penalty=False)["gv"],
                            "jac": lambda z: _eval_grouped(z, mu_p, include_terminal_in_penalty=False)["Jgv"],
                        },
                    ]
                    opt_kwargs = {"maxiter": iter_stage, "ftol": p.sqp_ftol, "disp": False}
                elif inner_method.upper() == "L-BFGS-B":
                    cons = ()
                    opt_kwargs = {
                        "maxiter": iter_stage,
                        "maxcor": int(p.lbfgs_maxcor),
                        "ftol": p.sqp_ftol,
                        "gtol": p.sqp_gtol,
                    }
                else:
                    cons = ()
                    opt_kwargs = {"maxiter": iter_stage, "ftol": p.sqp_ftol, "disp": False}

                res = minimize(
                    _obj_and_grad,
                    z_trial,
                    method=inner_method,
                    jac=True,
                    bounds=bounds,
                    constraints=cons,
                    options=opt_kwargs,
                )

                z_star = np.clip(np.asarray(res.x, dtype=float), lo_z, hi_z)
                d_star = _eval_grouped(z_star, mu_p, include_terminal_in_penalty=inc_term)

                # Fast zero-slack SLSQP feasibility polish (zeta = zeta_min)
                if use_explicit_term and not d_star["bemt_failed"]:
                    aud_pre, _, _ = validate_original(
                        d_star["U"], work_integ, self.isac, self.cfg, p, rep=d_star["rep"], fb_eval=d_star["fb"]
                    )
                    if not aud_pre["feasible"] and (
                        aud_pre.get("max_sinr_rel_violation", 1.0) < 0.05
                        and aud_pre.get("terminal_pos_error_m", 99.0) < 5.0
                    ):
                        z_pol_init = z_star.copy()
                        z_pol_init[-1] = p.zeta_min
                        lo_pol = lo_z.copy(); lo_pol[-1] = p.zeta_min
                        hi_pol = hi_z.copy(); hi_pol[-1] = p.zeta_min
                        bounds_pol = list(zip(lo_pol.tolist(), hi_pol.tolist()))
                        mu_pol = max(mu_p * 10.0, 1.0e4)
                        cons_pol = [
                            {
                                "type": "eq",
                                "fun": lambda z: _eval_grouped(z, mu_pol, include_terminal_in_penalty=False)["hq"],
                                "jac": lambda z: _eval_grouped(z, mu_pol, include_terminal_in_penalty=False)["Jhq"],
                            },
                            {
                                "type": "ineq",
                                "fun": lambda z: _eval_grouped(z, mu_pol, include_terminal_in_penalty=False)["gv"],
                                "jac": lambda z: _eval_grouped(z, mu_pol, include_terminal_in_penalty=False)["Jgv"],
                            },
                        ]
                        res_pol = minimize(
                            lambda z: (
                                _eval_grouped(z, mu_pol, include_terminal_in_penalty=False)["Q"],
                                _eval_grouped(z, mu_pol, include_terminal_in_penalty=False)["gQ"],
                            ),
                            z_pol_init,
                            method="SLSQP",
                            jac=True,
                            bounds=bounds_pol,
                            constraints=cons_pol,
                            options={"maxiter": 20, "ftol": 1.0e-9, "disp": False},
                        )
                        z_pol = np.clip(np.asarray(res_pol.x, dtype=float), lo_pol, hi_pol)
                        d_pol = _eval_grouped(z_pol, mu_pol, include_terminal_in_penalty=False)
                        if not d_pol["bemt_failed"]:
                            aud_pol = _check_and_update_best(
                                d_pol["U"],
                                d_pol["rep"] if exact_grid_stage else None,
                                d_pol["fb"] if exact_grid_stage else None,
                            )
                            if aud_pol["feasible"]:
                                z_star = z_pol
                                d_star = d_pol

                if not d_star["bemt_failed"]:
                    cand_audit = _check_and_update_best(
                        d_star["U"],
                        d_star["rep"] if exact_grid_stage else None,
                        d_star["fb"] if exact_grid_stage else None,
                    )
                else:
                    cand_audit = {
                        "feasible": False,
                        "E_prop_J": float("inf"),
                        "max_sinr_rel_violation": float("inf"),
                        "terminal_pos_error_m": float("inf"),
                    }

                rec = {
                    "stage": stage_tag,
                    "control_groups": G_stage,
                    "outer_iter": o,
                    "mu_p": mu_p,
                    "zeta_star": float(z_star[-1]),
                    "Q_star": float(d_star["Q"]),
                    "V_star": float(d_star["V"]),
                    "Gamma_d": float(d_star["Gamma_d"]),
                    "Gamma_f": float(d_star["Gamma_f"]),
                    "Omega": float(d_star["Omega"]),
                    "cand_E_prop_J": float(cand_audit.get("E_prop_J", float("inf"))),
                    "cand_feasible": bool(cand_audit.get("feasible", False)),
                    "cand_sinr_ok": bool(cand_audit.get("sinr_ok", False)),
                    "cand_max_sinr_viol": float(cand_audit.get("max_sinr_rel_violation", float("inf"))),
                    "cand_terminal_pos_err_m": float(cand_audit.get("terminal_pos_error_m", float("inf"))),
                    "best_feasible": bool(best_audit["feasible"]),
                    "best_E_prop_J": float(best_audit["E_prop_J"]),
                    "sqp_success": bool(res.success),
                    "sqp_nit": int(getattr(res, "nit", 0)),
                    "sqp_message": str(getattr(res, "message", "")),
                    "evals_used": int(eval_stats["eval_count"] - evals_before),
                    "elapsed_s": round(time.perf_counter() - o_t0, 3),
                }
                history.append(rec)
                self._log_event({"stage": "exact_penalty_sqp_outer", **rec})
                print(
                    f"[P2-{inner_method}({stage_tag},G={G_stage},dz<={dz_cap:.1f}m)] o={o} mu={mu_p:.1e} zeta={rec['zeta_star']:.2e} "
                    f"Q={rec['Q_star']:.6f} V={rec['V_star']:.2e} "
                    f"cand_E={rec['cand_E_prop_J']:.2f}J feas={rec['cand_feasible']} "
                    f"pos={rec['cand_terminal_pos_err_m']:.4f}m sinr={rec['cand_sinr_ok']} "
                    f"best_E={rec['best_E_prop_J']:.2f}J nit={rec['sqp_nit']} ({rec['elapsed_s']}s)",
                    flush=True,
                )

                if rec["sqp_success"] and rec["zeta_star"] <= p.zeta_min * (1.0 + 1.0e-6) and rec["cand_feasible"]:
                    break
                if mu_p >= p.mu_max:
                    break

                mu_p = min(mu_p * p.mu_factor, p.mu_max)
                if not d_star["bemt_failed"] and np.all(np.isfinite(z_star)):
                    z_trial = z_star.copy()
                    z_trial[-1] = max(float(z_star[-1]), p.zeta_min)
                else:
                    dU_best = (best_U - U_ref).reshape(G_stage, W, 4).mean(axis=1) / s_u[None, :]
                    z_trial = np.concatenate([dU_best.ravel(), [max(p.zeta0 * 0.5, p.zeta_min)]])

            if not exact_grid_stage and stage_low_U is not None:
                _check_and_update_best(stage_low_U, None, None)

        def _run_clarabel_tr() -> None:
            """D-normalized Continuous-Adjoint Exact-Penalty Trust-Region SQP via CLARABEL."""
            assert _clarabel is not None
            Hmin = float(self.cfg["flight"]["Hmin"])
            phi_max = float(self.cfg["flight"]["phi_max"])
            theta_max = float(self.cfg["flight"]["theta_max"])
            dt_int = float(self.cfg["p2"]["dt_integrate"])
            n_z = 4 * M

            # D \Delta \rho normalization aligned to physical linear trust step scales across channels
            scales_ch = np.array(
                [0.60 * 4.0 * w2_max, 1.2e-4 * 4.0 * w2_max, 1.2e-4 * 4.0 * w2_max, 0.01],
                dtype=float,
            )
            invD = np.repeat(scales_ch, M)

            R_blocks = []
            for r in range(4):
                rb = []
                for j in range(4):
                    c = float(MIX[r, j])
                    rb.append(sp.diags(c * invD[j * M : (j + 1) * M], format="csc") if c != 0.0 else None)
                R_blocks.append(rb)
            R_sp = sp.bmat(R_blocks, format="csc")

            D1 = np.zeros((M - 1, M), dtype=float)
            for m in range(M - 1):
                D1[m, m] = -1.0
                D1[m, m + 1] = 1.0
            D1_block = sp.block_diag([sp.csc_matrix(D1)] * 4, format="csc")
            DtD_block = (D1_block.T @ D1_block).tocsc()
            I_z = sp.eye(n_z, format="csc")

            def _eval_fwd_isac(U_cand: np.ndarray) -> tuple[Replay, FixedBeamEval]:
                eval_stats["eval_count"] += 1
                rep_c = self.integ.run(U_cand, with_jac=False, guard_paths=False)
                fb_c = self.isac.evaluate(extract_geometry(rep_c, self.cfg), need_grad=True)
                return rep_c, fb_c

            def _cont_adjoint_repair(
                U_in: np.ndarray,
                rep_in: Replay,
                fb_in: FixedBeamEval | None,
                *,
                max_passes: int = 2,
                preserve_sinr: bool = True,
            ) -> tuple[np.ndarray, Replay, FixedBeamEval]:
                U_w = U_in.copy()
                rep_w = rep_in
                fb_w = fb_in if fb_in is not None else self.isac.evaluate(extract_geometry(rep_w, self.cfg), need_grad=True)
                for _ in range(max_passes):
                    q_err = rep_w.boundary[-1, :3] - qe
                    vT_w = rep_w.boundary[-1, 3:6]
                    if float(np.linalg.norm(q_err)) <= 0.025 and float(np.linalg.norm(vT_w)) <= v_T_max:
                        break
                    tight_sinr = []
                    if preserve_sinr:
                        for n in range(len(sample_idx)):
                            if fb_w.comm_active[n]:
                                req = max(float(fb_w.gamma_c_req[n]), 1.0e-12)
                                rm = float((fb_w.gamma_c[n] - req) / req)
                                if rm < 0.04:
                                    tight_sinr.append((rm, "c", n))
                            if fb_w.sense_active[n]:
                                req = max(float(fb_w.gamma_s_req[n]), 1.0e-12)
                                rm = float((fb_w.gamma_s[n] - req) / req)
                                if rm < 0.04:
                                    tight_sinr.append((rm, "s", n))
                        tight_sinr.sort(key=lambda it_: it_[0])
                        tight_sinr = tight_sinr[:16]

                    n_c = 6 + len(tight_sinr)
                    Lam_T_m = np.zeros((13, n_c), dtype=float)
                    for i in range(6):
                        Lam_T_m[i, i] = 1.0
                    bn_m = np.zeros((M + 1, 13, n_c), dtype=float)
                    for k_i, (_, kind, n_slot) in enumerate(tight_sinr):
                        nd = int(sample_idx[n_slot])
                        col_i = 6 + k_i
                        if kind == "c":
                            assert fb_w.grad_z_c is not None
                            bn_m[nd, GEOM_STATE_IDX, col_i] = -fb_w.grad_z_c[n_slot] / max(float(fb_w.gamma_c_req[n_slot]), 1.0e-12)
                        else:
                            assert fb_w.grad_z_s is not None
                            bn_m[nd, GEOM_STATE_IDX, col_i] = -fb_w.grad_z_s[n_slot] / max(float(fb_w.gamma_s_req[n_slot]), 1.0e-12)

                    _, gcols = self.integ.run_backward_cont_multi(
                        U_w, rep_w.fine, np.zeros(13, dtype=float), np.zeros((M + 1, 13), dtype=float),
                        Lam_T_m, bn_m, eta_p=0.0, H_ref=H_ref, a_weight=0.0,
                    )
                    J_q = np.vstack([gcols[:, :, i].T.reshape(1, -1) for i in range(3)]) * invD[None, :]
                    J_v = np.vstack([gcols[:, :, i].T.reshape(1, -1) for i in range(3, 6)]) * invD[None, :]
                    rn_q = np.maximum(np.linalg.norm(J_q, axis=1), 1.0)
                    A_eq = sp.csc_matrix(J_q / rn_q[:, None])
                    b_eq = -q_err / rn_q

                    n_sl = 1 if tight_sinr else 0
                    n_v = n_z + n_sl
                    P_sp = sp.block_diag(
                        [I_z + 50.0 * DtD_block, sp.csc_matrix((n_sl, n_sl))], format="csc"
                    )
                    q_vec = np.zeros(n_v, dtype=float)
                    if n_sl:
                        q_vec[n_z] = 1.0e3

                    ineq_l, ineq_r = [], []
                    if tight_sinr:
                        s_rows, s_ubs = [], []
                        for k_i, (rm, _, _) in enumerate(tight_sinr):
                            row = gcols[:, :, 6 + k_i].T.reshape(-1) * invD
                            rn = max(1.0, float(np.linalg.norm(row)))
                            s_rows.append(row / rn)
                            s_ubs.append(max(0.0, rm) / rn)
                        ineq_l.append(sp.hstack([sp.csc_matrix(np.vstack(s_rows)), -sp.csc_matrix(np.ones((len(s_rows), 1)))], format="csc"))
                        ineq_r.append(np.asarray(s_ubs, dtype=float))
                        ineq_l.append(sp.csc_matrix(([-1.0], ([0], [n_z])), shape=(1, n_v)))
                        ineq_r.append(np.array([0.0], dtype=float))

                    tr_r = np.full(n_z, 0.01, dtype=float)
                    tr_r[3 * M :] = 0.0
                    pad_sl = sp.csc_matrix((n_z, n_sl))
                    ineq_l.append(sp.hstack([I_z, pad_sl], format="csc")); ineq_r.append(tr_r)
                    ineq_l.append(sp.hstack([-I_z, pad_sl], format="csc")); ineq_r.append(tr_r)
                    om0 = (U_w @ MIX.T).T.reshape(-1)
                    ineq_l.append(sp.hstack([R_sp, sp.csc_matrix((4 * M, n_sl))], format="csc")); ineq_r.append(w2_max - om0)
                    ineq_l.append(sp.hstack([-R_sp, sp.csc_matrix((4 * M, n_sl))], format="csc")); ineq_r.append(om0 - 1.0e-4 * w2_max)

                    A_eq_full = sp.hstack([A_eq, sp.csc_matrix((3, n_sl))], format="csc")
                    A_soc = sp.vstack([
                        sp.csc_matrix((1, n_v)),
                        sp.hstack([-sp.csc_matrix(J_v), sp.csc_matrix((3, n_sl))], format="csc"),
                    ], format="csc")
                    b_soc = np.concatenate([np.array([0.85 * v_T_max]), vT_w])
                    A_all = sp.vstack([A_eq_full] + ineq_l + [A_soc], format="csc")
                    b_all = np.concatenate([b_eq] + ineq_r + [b_soc])
                    cones = [
                        _clarabel.ZeroConeT(3),
                        _clarabel.NonnegativeConeT(A_all.shape[0] - 3 - 4),
                        _clarabel.SecondOrderConeT(4),
                    ]
                    st_set = _clarabel.DefaultSettings()
                    st_set.verbose = False
                    st_set.max_iter = 200
                    sol = _clarabel.DefaultSolver(P_sp, q_vec, A_all, b_all, cones, st_set).solve()
                    if str(sol.status) not in ("Solved", "AlmostSolved") or sol.x is None:
                        break
                    dz = np.asarray(sol.x[:n_z], dtype=float)
                    dU_rep = (dz * invD).reshape(4, M).T
                    rep_acc = False
                    for gam in (1.0, 0.5, 0.25):
                        try:
                            eval_stats["eval_count"] += 1
                            rc_r = self.integ.run(U_w + gam * dU_rep, with_jac=False, guard_paths=False)
                            if float(np.linalg.norm(rc_r.boundary[-1, :3] - qe)) < float(np.linalg.norm(q_err)):
                                U_w = U_w + gam * dU_rep
                                rep_w = rc_r
                                rep_acc = True
                                break
                        except (CandidateRejected, ValueError, RuntimeError):
                            continue
                    if not rep_acc:
                        break
                    fb_w = self.isac.evaluate(extract_geometry(rep_w, self.cfg), need_grad=True)
                return U_w, rep_w, fb_w

            def _merit_stats(U_c: np.ndarray, rp: Replay, fbe: FixedBeamEval, mu_merit: float) -> tuple[float, float, float, float, float, float]:
                reg_s, _ = _compute_smooth_reg(U_c, rp.boundary, 1.0, None)
                gd = 0.0
                if np.any(fbe.comm_active):
                    vc = np.maximum(0.0, (fbe.gamma_c_req[fbe.comm_active] - fbe.gamma_c[fbe.comm_active]) / np.maximum(fbe.gamma_c_req[fbe.comm_active], 1.0e-12))
                    gd += float(np.sum(vc * vc))
                if np.any(fbe.sense_active):
                    vs = np.maximum(0.0, (fbe.gamma_s_req[fbe.sense_active] - fbe.gamma_s[fbe.sense_active]) / np.maximum(fbe.gamma_s_req[fbe.sense_active], 1.0e-12))
                    gd += float(np.sum(vs * vs))
                fine = np.asarray(rp.fine, dtype=float)
                vz = np.maximum(0.0, (Hmin - fine[:, 2]) / H_ref)
                vph = np.maximum(0.0, (np.abs(fine[:, 6]) - phi_max) / phi_max)
                vth = np.maximum(0.0, (np.abs(fine[:, 7]) - theta_max) / theta_max)
                iv = vz * vz + vph * vph + vth * vth
                gf = float((0.5 * iv[0] + np.sum(iv[1:-1]) + 0.5 * iv[-1]) * dt_int)
                qe_m = float(np.linalg.norm(rp.boundary[-1, :3] - qe))
                vv_m = max(0.0, float(np.linalg.norm(rp.boundary[-1, 3:6])) - v_T_max)
                E_tot_c = float(rp.Eprop) + float(self.plan.Ecpu) + float(self.plan.E_RF_J)
                re_c = max(0.0, (E_tot_c - Emax) / Emax)
                V_m = gd + gf + (qe_m / L_ref) ** 2 + (vv_m / max(v_T_max, 0.1)) ** 2 + re_c * re_c
                F_v = float(rp.Eprop) / Emax + reg_s
                return float(F_v + mu_merit * V_m), float(F_v), float(V_m), gd, gf, qe_m

            U_cur = U0.copy()
            rep = base_rep
            if base_fb is not None and base_fb.grad_z_c is not None:
                fb = base_fb
            else:
                fb = self.isac.evaluate(extract_geometry(rep, self.cfg), need_grad=True)
            if rep.stats["terminal_pos_error"] > p.endpoint_tol_m or rep.stats["terminal_speed"] > v_T_max:
                U_cur, rep, fb = _cont_adjoint_repair(U_cur, rep, fb, max_passes=3, preserve_sinr=True)
                _check_and_update_best(U_cur, rep, fb)

            trust = 0.010
            reg_diag_val = 0.1
            reg_diff_val = 10.0
            mu_merit = 1.0e3
            reject_streak = 0
            max_tr_iters = max(1, int(p.clarabel_max_iters))

            for it in range(1, max_tr_iters + 1):
                it_t0 = time.perf_counter()
                evals_before = int(eval_stats["eval_count"])
                b_obj = np.zeros((M + 1, 13), dtype=float)
                _, grad_U_reg = _compute_smooth_reg(U_cur, rep.boundary, 1.0, b_obj)

                # Penalty continuation gradient term in case baseline starts with slight violation
                gd_cur = 0.0
                for n in range(len(sample_idx)):
                    nd = int(sample_idx[n])
                    if fb.comm_active[n]:
                        req = max(float(fb.gamma_c_req[n]), 1.0e-12)
                        viol = (req - float(fb.gamma_c[n])) / req
                        if viol > 0.0:
                            gd_cur += viol * viol
                            assert fb.grad_z_c is not None
                            b_obj[nd, GEOM_STATE_IDX] += (-2.0 * mu_merit * viol / req) * fb.grad_z_c[n]
                    if fb.sense_active[n]:
                        req = max(float(fb.gamma_s_req[n]), 1.0e-12)
                        viol = (req - float(fb.gamma_s[n])) / req
                        if viol > 0.0:
                            gd_cur += viol * viol
                            assert fb.grad_z_s is not None
                            b_obj[nd, GEOM_STATE_IDX] += (-2.0 * mu_merit * viol / req) * fb.grad_z_s[n]

                # Critical constraint selection for single-pass fused multi-column continuous adjoint
                sinr_cands = []
                for n in range(len(sample_idx)):
                    if fb.comm_active[n]:
                        req = max(float(fb.gamma_c_req[n]), 1.0e-12)
                        rm = float((fb.gamma_c[n] - req) / req)
                        if rm < 0.30:
                            sinr_cands.append((rm, "c", n))
                    if fb.sense_active[n]:
                        req = max(float(fb.gamma_s_req[n]), 1.0e-12)
                        rm = float((fb.gamma_s[n] - req) / req)
                        if rm < 0.30:
                            sinr_cands.append((rm, "s", n))
                sinr_cands.sort(key=lambda x: x[0])
                sinr_cands = sinr_cands[:32]

                z_m = rep.boundary[1:, 2]
                z_lo_slack = z_m - z_round_lo[1:]
                z_hi_slack = z_round_hi[1:] - z_m
                z_grid = list(range(4, max(4, M - 1), 6))
                z_lo_idx = [int(i) for i in z_grid if float(z_lo_slack[i]) < 3.0]
                if len(z_lo_slack) > 0:
                    w_lo_min = int(np.argmin(z_lo_slack))
                    if float(z_lo_slack[w_lo_min]) < 3.0 and w_lo_min not in z_lo_idx:
                        z_lo_idx.append(w_lo_min)
                z_hi_idx = [int(i) for i in z_grid if z_corridor_enabled and float(z_hi_slack[i]) < 3.0]
                if z_corridor_enabled and len(z_hi_slack) > 0:
                    w_hi_min = int(np.argmin(z_hi_slack))
                    if float(z_hi_slack[w_hi_min]) < 3.0 and w_hi_min not in z_hi_idx:
                        z_hi_idx.append(w_hi_min)
                att_nodes = list(range(8, M, 8))
                pos_nodes = list(range(15, M, 15))

                n_sinr = len(sinr_cands)
                n_zlo = len(z_lo_idx)
                n_zhi = len(z_hi_idx)
                n_att = 2 * len(att_nodes)
                n_pos = 3 * len(pos_nodes)
                n_cols = 6 + n_sinr + n_zlo + n_zhi + n_att + n_pos

                Lam_T_mat = np.zeros((13, n_cols), dtype=float)
                for i in range(6):
                    Lam_T_mat[i, i] = 1.0
                bn_mat = np.zeros((M + 1, 13, n_cols), dtype=float)
                # Each tuple is (ub_pos, ub_neg_or_None) so asymmetric per-round z corridors are exact
                col_bounds: list[tuple[float, float | None]] = []

                col_ptr = 6
                for rm, kind, n_sl in sinr_cands:
                    nd = int(sample_idx[n_sl])
                    if kind == "c":
                        assert fb.grad_z_c is not None
                        bn_mat[nd, GEOM_STATE_IDX, col_ptr] = -fb.grad_z_c[n_sl] / max(float(fb.gamma_c_req[n_sl]), 1.0e-12)
                    else:
                        assert fb.grad_z_s is not None
                        bn_mat[nd, GEOM_STATE_IDX, col_ptr] = -fb.grad_z_s[n_sl] / max(float(fb.gamma_s_req[n_sl]), 1.0e-12)
                    ub_s = max(rm * 0.90, rm - 1.0e-4) if rm > 0.0 else rm
                    col_bounds.append((ub_s, None))
                    col_ptr += 1

                for m_i in z_lo_idx:
                    bn_mat[m_i + 1, 2, col_ptr] = -1.0
                    col_bounds.append((max(0.0, float(z_m[m_i] - z_round_lo[m_i + 1])), None))
                    col_ptr += 1

                for m_i in z_hi_idx:
                    bn_mat[m_i + 1, 2, col_ptr] = 1.0
                    col_bounds.append((max(0.0, float(z_round_hi[m_i + 1] - z_m[m_i])), None))
                    col_ptr += 1

                for m_nd in att_nodes:
                    for st_i in (6, 7):
                        bn_mat[m_nd, st_i, col_ptr] = 1.0
                        col_bounds.append((0.02, 0.02))
                        col_ptr += 1

                rad_z = min(0.25, max(0.08, state_trust_max_m))
                for m_nd in pos_nodes:
                    for st_i, rad_m in ((0, 2.0), (1, 2.0), (2, rad_z)):
                        bn_mat[m_nd, st_i, col_ptr] = 1.0
                        if st_i == 2:
                            ub_p = min(rad_m, max(0.0, float(z_round_hi[m_nd] - rep.boundary[m_nd, 2])))
                            ub_n = min(rad_m, max(0.0, float(rep.boundary[m_nd, 2] - z_round_lo[m_nd])))
                            col_bounds.append((ub_p, ub_n))
                        else:
                            col_bounds.append((rad_m, rad_m))
                        col_ptr += 1

                g_xM_F = np.zeros(13, dtype=float)
                g_xM_F[12] = 1.0 / Emax
                E_tot_cur = float(rep.Eprop) + float(self.plan.Ecpu) + float(self.plan.E_RF_J)
                re_cur = max(0.0, (E_tot_cur - Emax) / Emax)
                if re_cur > 0.0:
                    g_xM_F[12] += 2.0 * mu_merit * re_cur / Emax

                try:
                    gU_F, gcols = self.integ.run_backward_cont_multi(
                        U_cur, rep.fine, g_xM_F, b_obj, Lam_T_mat, bn_mat,
                        eta_p=0.0, H_ref=H_ref, a_weight=mu_merit,
                    )
                except (CandidateRejected, ValueError, RuntimeError):
                    eval_stats["bemt_fail_count"] += 1
                    trust *= 0.5
                    continue

                if grad_U_reg is not None:
                    gU_F = gU_F + grad_U_reg
                g_scaled = gU_F.T.reshape(-1) * invD
                obj_scale = max(float(np.max(np.abs(g_scaled))), 1.0e-6)

                J_q = np.vstack([gcols[:, :, i].T.reshape(1, -1) for i in range(3)]) * invD[None, :]
                J_v = np.vstack([gcols[:, :, i].T.reshape(1, -1) for i in range(3, 6)]) * invD[None, :]

                ineq_rows = []
                ineq_ubs = []
                ineq_slack_idx = []
                sinr_col_end = 6 + n_sinr
                for idx_c in range(6, n_cols):
                    row = gcols[:, :, idx_c].T.reshape(-1) * invD
                    rn = max(1.0, float(np.linalg.norm(row)))
                    ub_pos, ub_neg = col_bounds[idx_c - 6]
                    s_col = 0 if idx_c < sinr_col_end else 1
                    ineq_rows.append(row / rn)
                    ineq_ubs.append(float(ub_pos) / rn)
                    ineq_slack_idx.append(s_col)
                    if ub_neg is not None:
                        ineq_rows.append(-row / rn)
                        ineq_ubs.append(float(ub_neg) / rn)
                        ineq_slack_idx.append(s_col)

                # Decision vector [dz (n_z), s_sinr (1), s_geo (1), e_pos (3), e_neg (3)]
                n_tot = n_z + 8
                P_zz = reg_diag_val * I_z + reg_diff_val * DtD_block
                P_sp = sp.block_diag([P_zz, sp.csc_matrix((8, 8))], format="csc")
                q_vec = np.zeros(n_tot, dtype=float)
                q_vec[:n_z] = g_scaled / obj_scale
                q_vec[n_z] = 200.0
                q_vec[n_z + 1] = 100.0
                q_vec[n_z + 2 :] = 200.0

                q_err_vec = rep.boundary[-1, :3] - qe
                eq_rn = np.maximum(np.linalg.norm(J_q, axis=1), 1.0)
                E_pos = sp.eye(3, format="csc")
                A_zero = sp.hstack([sp.csc_matrix(J_q / eq_rn[:, None]), sp.csc_matrix((3, 2)), E_pos, -E_pos], format="csc")
                b_zero = -q_err_vec / eq_rn

                ineq_blocks = []
                ineq_rhs = []
                if ineq_rows:
                    n_ir = len(ineq_rows)
                    Cm = sp.csc_matrix(np.vstack(ineq_rows))
                    S_ineq = sp.csc_matrix(
                        (-np.ones(n_ir, dtype=float), (np.arange(n_ir), np.asarray(ineq_slack_idx, dtype=int))),
                        shape=(n_ir, 2),
                    )
                    ineq_blocks.append(sp.hstack([Cm, S_ineq, sp.csc_matrix((n_ir, 6))], format="csc"))
                    ineq_rhs.append(np.asarray(ineq_ubs, dtype=float))
                ineq_blocks.append(sp.hstack([sp.csc_matrix((8, n_z)), -sp.eye(8, format="csc")], format="csc"))
                ineq_rhs.append(np.zeros(8, dtype=float))

                tr_vec = np.full(n_z, trust, dtype=float)
                tr_vec[3 * M :] = 0.0
                pad8 = sp.csc_matrix((n_z, 8))
                ineq_blocks.append(sp.hstack([I_z, pad8], format="csc")); ineq_rhs.append(tr_vec)
                ineq_blocks.append(sp.hstack([-I_z, pad8], format="csc")); ineq_rhs.append(tr_vec)

                om0 = (U_cur @ MIX.T).T.reshape(-1)
                ineq_blocks.append(sp.hstack([R_sp, sp.csc_matrix((4 * M, 8))], format="csc")); ineq_rhs.append(w2_max - om0)
                ineq_blocks.append(sp.hstack([-R_sp, sp.csc_matrix((4 * M, 8))], format="csc")); ineq_rhs.append(om0 - 1.0e-4 * w2_max)

                vT_cur = rep.boundary[-1, 3:6]
                A_soc = sp.vstack([
                    sp.csc_matrix(([-1.0], ([0], [n_z + 1])), shape=(1, n_tot)),
                    sp.hstack([-sp.csc_matrix(J_v), sp.csc_matrix((3, 8))], format="csc"),
                ], format="csc")
                b_soc = np.concatenate([np.array([0.90 * v_T_max]), vT_cur])

                A_all = sp.vstack([A_zero] + ineq_blocks + [A_soc], format="csc")
                b_all = np.concatenate([b_zero] + ineq_rhs + [b_soc])
                cones = [
                    _clarabel.ZeroConeT(3),
                    _clarabel.NonnegativeConeT(A_all.shape[0] - 3 - 4),
                    _clarabel.SecondOrderConeT(4),
                ]
                st_set = _clarabel.DefaultSettings()
                st_set.verbose = False
                st_set.max_iter = 200
                sol = _clarabel.DefaultSolver(P_sp, q_vec, A_all, b_all, cones, st_set).solve()
                sol_ok = str(sol.status) in ("Solved", "AlmostSolved") and sol.x is not None

                M0, _, V0_m, gd0, gf0, qe0 = _merit_stats(U_cur, rep, fb, mu_merit)
                accepted = False
                cand_audit: dict[str, Any] = {
                    "feasible": False, "E_prop_J": float("inf"),
                    "max_sinr_rel_violation": float("inf"), "terminal_pos_error_m": float("inf"),
                }
                if sol_ok:
                    dz = np.asarray(sol.x[:n_z], dtype=float)
                    dU_step = (dz * invD).reshape(4, M).T
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        try:
                            U_cand = U_cur + alpha * dU_step
                            rep_c, fb_c = _eval_fwd_isac(U_cand)
                            if 0.025 < rep_c.stats["terminal_pos_error"] < 5.0:
                                U_cand, rep_c, fb_c = _cont_adjoint_repair(U_cand, rep_c, fb_c, max_passes=2, preserve_sinr=True)
                            if fb.sinr_ok and not fb_c.sinr_ok:
                                continue
                            Mc, Fc, Vc, gdc, gfc, qec = _merit_stats(U_cand, rep_c, fb_c, mu_merit)
                            if Mc < M0 - 1.0e-7:
                                U_cur, rep, fb = U_cand, rep_c, fb_c
                                cand_audit = _check_and_update_best(U_cur, rep, fb)
                                accepted = True
                                reject_streak = 0
                                if alpha == 1.0:
                                    trust = min(0.030, trust * 1.35)
                                break
                        except (CandidateRejected, ValueError, RuntimeError):
                            eval_stats["bemt_fail_count"] += 1
                            continue

                if not accepted:
                    reject_streak += 1
                    trust = max(2.5e-4, trust * 0.5)
                    cand_audit = dict(best_audit)

                _, F_now, V_now, gd_now, gf_now, qe_now = _merit_stats(U_cur, rep, fb, mu_merit)
                rec = {
                    "stage": "clarabel_tr",
                    "control_groups": M,
                    "outer_iter": it,
                    "mu_p": mu_merit,
                    "zeta_star": float(trust),
                    "Q_star": float(F_now + mu_merit * V_now),
                    "V_star": float(V_now),
                    "Gamma_d": float(gd_now),
                    "Gamma_f": float(gf_now),
                    "Omega": float((qe_now / L_ref) ** 2),
                    "cand_E_prop_J": float(rep.Eprop),
                    "cand_feasible": bool(cand_audit.get("feasible", False)),
                    "cand_sinr_ok": bool(fb.sinr_ok),
                    "cand_max_sinr_viol": float(cand_audit.get("max_sinr_rel_violation", 0.0)),
                    "cand_terminal_pos_err_m": float(rep.stats["terminal_pos_error"]),
                    "best_feasible": bool(best_audit["feasible"]),
                    "best_E_prop_J": float(best_audit["E_prop_J"]),
                    "sqp_success": bool(accepted),
                    "sqp_nit": it,
                    "sqp_message": f"CLARABEL:{sol.status}" if sol_ok else f"CLARABEL_FAIL:{sol.status}",
                    "evals_used": int(eval_stats["eval_count"] - evals_before),
                    "elapsed_s": round(time.perf_counter() - it_t0, 3),
                }
                history.append(rec)
                self._log_event({"stage": "exact_penalty_sqp_outer", **rec})
                print(
                    f"[P2-CLARABEL_TR(G={M},tr={trust:.4f})] it={it:2d} acc={accepted} "
                    f"E={rep.Eprop:.2f}J feas={rec['cand_feasible']} pos={rec['cand_terminal_pos_err_m']:.4f}m "
                    f"sinr={rec['cand_sinr_ok']} best_E={rec['best_E_prop_J']:.2f}J ({rec['elapsed_s']}s)",
                    flush=True,
                )
                if not accepted and (reject_streak >= 3 and trust <= 3.0e-4):
                    break

        if resolved_inner == "CLARABEL_TR" and use_cont_adjoint and _clarabel is not None:
            _run_clarabel_tr()
        else:
            # Stage 1: Coarse control groups (fast global XY straightening & Z shaping)
            G = int(p.control_groups)
            if G <= 0 or G > M or (M % G != 0):
                G = M
            G_fine = (3 * G) if (M >= 90 and (3 * G) <= M and (M % (3 * G) == 0)) else (2 * G)
            has_fine = bool(M >= 60 and G_fine <= M and (M % G_fine == 0) and G_fine > G)
            O_coarse = min(2, O_max) if has_fine else O_max
            _run_stage(
                U0, base_rep, G, O_coarse, min(45, inner_max_iter),
                s_u_base, du_box_base, "coarse", stage_integ=None, curv_scale=1.0,
            )

            # Stage 2: Higher-resolution smooth polish (G_fine=90 -> 2s controls for crisp attitude/SINR alignment)
            if has_fine:
                _run_stage(
                    best_U.copy(),
                    best_rep,
                    G_fine,
                    min(2, O_max),
                    min(55, max(inner_max_iter, 55)),
                    s_u_base,
                    du_box_base * 0.75,
                    "fine",
                    stage_integ=None,
                    curv_scale=0.6,
                )

        # Step 4: Final refined-grid verification walking ranked feasible_archive (never discard
        # all improvements if only the top boundary-hugging iterate fails refined-grid tolerance).
        refined_check_ok = True
        if accepted_updates > 0 and p.refine_check_factor > 1:
            ref_cfg = deepcopy(self.cfg)
            ref_cfg["p2"]["dt_integrate"] = float(self.cfg["p2"]["dt_integrate"]) / float(p.refine_check_factor)
            ref_integ = Integrator(ref_cfg)
            ref_audit, _, _ = validate_original(best_U, ref_integ, self.isac, ref_cfg, p)
            refined_check_ok = bool(ref_audit["feasible"])
            if not refined_check_ok:
                # Try other archived feasible candidates in ascending order of E_prop
                ranked = sorted(feasible_archive, key=lambda item: item[0])
                base_E_val = float(base_audit["E_prop_J"]) if base_audit["feasible"] else float("inf")
                recovered = False
                tried = 0
                for e_cand, u_cand, rep_cand, fb_cand, aud_cand in ranked:
                    if np.array_equal(u_cand, best_U):
                        continue
                    if e_cand >= base_E_val - p.improve_tol_J:
                        break
                    tried += 1
                    if tried > 12:
                        break
                    ra, _, _ = validate_original(u_cand, ref_integ, self.isac, ref_cfg, p)
                    if ra["feasible"]:
                        best_U = u_cand.copy()
                        best_rep = rep_cand
                        best_fb = fb_cand
                        best_audit = dict(aud_cand)
                        best_E = e_cand
                        refined_check_ok = True
                        recovered = True
                        print(
                            f"[P2-SQP] Refined-grid check recovered archived feasible iterate E_prop={e_cand:.2f} J.",
                            flush=True,
                        )
                        break
                if not recovered and base_audit["feasible"]:
                    print(
                        "[P2-SQP] Refined-grid check failed on all improved candidates; falling back to initial feasible control.",
                        flush=True,
                    )
                    best_U = U0.copy()
                    best_rep = base_rep
                    best_fb = base_fb
                    best_audit = dict(base_audit)
                    accepted_updates = 0
                    refined_check_ok = validate_original(U0, ref_integ, self.isac, ref_cfg, p)[0]["feasible"]

        if not best_audit["feasible"]:
            status = "INFEASIBLE"
        elif accepted_updates > 0:
            status = "CONVERGED_IMPROVED"
        else:
            status = "NO_IMPROVEMENT_FEASIBLE"

        total_elapsed = round(time.perf_counter() - t0, 3)
        result = {
            "status": status,
            "solver": "EXACT_PENALTY_SQP",
            "accepted": int(accepted_updates),
            "baseline": base_audit,
            "final": best_audit,
            "E_prop_improvement_J": float(base_audit["E_prop_J"] - best_audit["E_prop_J"])
            if (base_audit["feasible"] and best_audit["feasible"])
            else 0.0,
            "refined_grid_verified": refined_check_ok,
            "total_evals": int(eval_stats["eval_count"]),
            "bemt_fail_evals": int(eval_stats["bemt_fail_count"]),
            "elapsed_s": total_elapsed,
            "algorithm": {
                "method": f"Control-Parameterized Exact Penalty + Continuous-Time Adjoint + {inner_method}",
                "grad_mode": p.grad_mode,
                "inner_solver": inner_method,
                "control_groups": M if inner_method == "CLARABEL_TR" else int(p.control_groups),
                "explicit_terminal_constraints": use_explicit_term,
                "variable_mapping": (
                    "D-normalized incremental controls du = D z with rotor polyhedral box bounds"
                    if inner_method == "CLARABEL_TR"
                    else "sensitivity-balanced channel-scaled controls z = (u - u0) / s_u with inscribed rotor box bounds"
                ),
                "channel_scales": list(p.channel_scales),
                "lbfgs_maxcor": int(p.lbfgs_maxcor),
                "kappa": p.kappa,
                "theta_p": p.theta_p,
                "eps_p": p.eps_p,
                "O_p": p.O_p,
                "mu0": p.mu0,
                "mu_factor": p.mu_factor,
                "mu_max": p.mu_max,
                "zeta_min": p.zeta_min,
                "O_max": O_max,
                "sqp_max_iter": inner_max_iter,
            },
            "history": history,
        }
        return best_U, result, best_rep
