"""Fast, smooth trust-region SQP for P2: exact-penalty method (Li 2022/2026) with
continuous-time co-state (adjoint) gradients.

Method:
  * Control parameterization: piecewise-constant u_m on M intervals with
    D-normalized physical channel scaling (dU = D z).
  * Exact-penalty continuation objective:
        Q = F + zeta^(-kappa) * V
        F = E_prop / Emax
        V = Gamma_d (discrete SINR) + Gamma_f (continuous safety) + Omega (terminal)
            + energy-budget violation
    with bounded continuation zeta0 -> 1e-3 (penalty weight 20 -> 1e3) and
    interior relaxation eta_p = O_p * zeta^eps_p.
  * Single-pass fused multi-column continuous-time adjoint ODE with SINR node
    jumps computes objective gradient and constraint Jacobians in one backward
    RK4 sweep (no global 13 x 4M sensitivity matrix).
  * Clarabel QP subproblem with cached sparse DtD control-difference smoothing,
    sparse diagonal per-channel trust box, hard terminal position equality,
    terminal velocity SOC, strided anisotropic state trust, and shared-slack
    near-boundary SINR protection.
  * Conditional minimum-roughness (I + 60 DtD) endpoint repair (only when
    terminal error exceeds tolerance) prevents localized terminal control spikes.
  * Independent 1x and 2x refined-grid original-constraint audit at completion.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

try:
    from .fixed_beam import FixedBeamISAC, FixedP1WithBeams, FixedBeamEval
    from .flight import CandidateRejected, Integrator, MIX, Replay
    from .exact_penalty_sqp import (
        GEOM_STATE_IDX,
        PenaltyParams,
        extract_geometry,
        sample_node_indices,
        validate_original,
    )
    from .clarabel_direct import solve_main_qp_clarabel
except Exception:  # pragma: no cover - standalone import
    import sys as _sys
    _p2_root = str(Path(__file__).resolve().parents[1])
    if _p2_root not in _sys.path:
        _sys.path.insert(0, _p2_root)
    from p2.fixed_beam import FixedBeamISAC, FixedP1WithBeams, FixedBeamEval
    from p2.flight import CandidateRejected, Integrator, MIX, Replay
    from p2.exact_penalty_sqp import (
        GEOM_STATE_IDX,
        PenaltyParams,
        extract_geometry,
        sample_node_indices,
        validate_original,
    )
    from p2.clarabel_direct import solve_main_qp_clarabel


@dataclass
class TRParams:
    """Trust-region exact-penalty hyper-parameters."""
    trust_initial: float = 1.0
    trust_min: float = 0.08
    trust_max: float = 2.0
    trust_shrink: float = 0.7
    trust_expand: float = 1.35
    # exact-penalty continuation (Q = F + zeta^(-kappa) V)
    kappa: float = 1.0
    zeta0: float = 0.05
    zeta_min: float = 1.0e-3
    zeta_factor: float = 0.25
    O_max: int = 8
    O_p: float = 0.1
    eps_p: float = 1.0
    L_ref: float = 10.0
    # anisotropic state trust (physical units)
    state_trust_xy_m: float = 5.0
    state_trust_z_m: float = 0.50
    geom_stride: int = 6
    # iterations / tolerances
    max_iter: int = 12
    improve_tol_J: float = 0.005
    endpoint_tol_m: float = 0.05
    refine_check_factor: int = 2
    # control-step smoothing (pure physical E_prop objective — no artificial velocity/control bias)
    coarse_knots: int = 0
    coarse_u23_mult: float = 1.0
    w_u_smooth: float = 0.0
    w_vel_xy: float = 0.0
    reg_diff_val: float = 10.0

    @classmethod
    def from_cfg(cls, cfg: dict) -> "TRParams":
        p2 = cfg.get("p2", {})
        sqp = p2.get("exact_penalty_sqp", {})
        p = cls()
        p.trust_initial = float(p2.get("tr_trust_initial", p.trust_initial))
        p.trust_min = float(p2.get("tr_trust_min", p.trust_min))
        p.trust_max = float(p2.get("tr_trust_max", p.trust_max))
        p.trust_shrink = float(p2.get("tr_shrink", p.trust_shrink))
        p.trust_expand = float(p2.get("tr_expand", p.trust_expand))
        p.kappa = float(sqp.get("kappa", p.kappa))
        p.O_p = float(sqp.get("O_p", p.O_p))
        p.eps_p = float(sqp.get("eps_p", p.eps_p))
        p.zeta0 = float(sqp.get("zeta0", p.zeta0))
        p.zeta_min = float(p2.get("tr_zeta_min", p.zeta_min))
        p.O_max = int(sqp.get("O_max", p.O_max))
        p.L_ref = float(sqp.get("L_ref", p.L_ref))
        p.state_trust_xy_m = float(p2.get("tr_state_trust_xy_m", p.state_trust_xy_m))
        p.state_trust_z_m = float(p2.get("tr_state_trust_z_m", p.state_trust_z_m))
        p.geom_stride = int(p2.get("tr_geom_stride", p.geom_stride))
        p.max_iter = int(p2.get("max_iter", p.max_iter))
        p.improve_tol_J = float(p2.get("epsilon_prop_J", p.improve_tol_J))
        p.endpoint_tol_m = float(p2.get("endpoint_tol_m", p.endpoint_tol_m))
        p.refine_check_factor = int(sqp.get("refine_check_factor", p.refine_check_factor))
        return p


class EndpointRestoration:
    """Shared smooth endpoint repair, independent of the P1 plan and beams."""
    def __init__(self, cfg, integ=None):
        self.integ = integ if integ is not None else Integrator(cfg)
        self.Hmin = float(cfg['flight']['Hmin'])
        self.params = TRParams.from_cfg(cfg)
        self.M = int(cfg["p2"]["M"])
        self.omega_max = float(cfg["flight"]["omega_max"])
        self.qe = np.asarray(cfg["scenario"]["qe"], dtype=float)
        self.v_T_max = float(cfg["flight"]["terminal_speed_max"])
        # Physical D-normalization across virtual control channels [u1, u2, u3, u4]
        w2_max = self.omega_max * self.omega_max
        self.scales = np.asarray(
            [0.60 * 4.0 * w2_max, 1.2e-4 * 4.0 * w2_max, 1.2e-4 * 4.0 * w2_max, 0.01],
            dtype=float,
        )
        self.invD = np.repeat(self.scales, self.M)  # channel-major (4M,)
        # Pre-factored tridiagonal SPD operator (I + 60 DtD) for smooth minimum-roughness endpoint repair
        D1 = sp.diags([-1.0, 1.0], [0, 1], shape=(self.M - 1, self.M), format="csc")
        H1 = (sp.eye(self.M, format="csc") + 60.0 * (D1.T @ D1)).tocsc()
        self._repair_lu = splu(H1)

    # ------------------------------------------------- smooth endpoint repair
    def _endpoint_repair(
        self,
        U0: np.ndarray,
        max_iters: int = 12,
        tol_m: float | None = None,
        tol_v: float | None = None,
        rep0: Replay | None = None,
    ) -> tuple[np.ndarray, Replay | None]:
        """Smooth minimum-roughness terminal position & speed repair.

        Solves min 0.5 z^T H_reg z  s.t.  J z = target, where H_reg = I + 60 DtD
        (yaw heavily damped), distributing terminal corrections smoothly over
        the horizon instead of concentrating an impulse near t = T.
        """
        if tol_m is None:
            tol_m = self.params.endpoint_tol_m
        if tol_v is None:
            tol_v = self.v_T_max
        U = np.asarray(U0, dtype=float).copy()
        rep = rep0
        M = self.M
        for _ in range(max_iters):
            if rep is None:
                try:
                    rep = self.integ.run(U, with_jac=False, guard_paths=False)
                except (CandidateRejected, ValueError, RuntimeError):
                    break
            qerr = rep.boundary[-1, :3] - self.qe
            vT = rep.boundary[-1, 3:6]
            err_q = float(np.linalg.norm(qerr))
            vn = float(np.linalg.norm(vT))
            err_v = max(0.0, vn - tol_v)
            if err_q <= tol_m and err_v <= 0.0:
                break

            Lam_T = np.zeros((13, 6), dtype=float)
            for i in range(6):
                Lam_T[i, i] = 1.0
            bn = np.zeros((M + 1, 13, 6), dtype=float)
            try:
                _, gcols = self.integ.run_backward_cont_multi(
                    U, rep.fine, np.zeros(13, dtype=float), np.zeros((M + 1, 13), dtype=float),
                    Lam_T, bn, eta_p=0.0, H_ref=self.Hmin, a_weight=0.0,
                )
            except (CandidateRejected, ValueError, RuntimeError):
                break

            J = np.vstack([gcols[:, :, i].T.ravel() * self.invD for i in range(6)])  # (6, 4M)
            target = np.zeros(6, dtype=float)
            target[:3] = -qerr
            if vn > tol_v:
                target[3:] = vT * (0.95 * tol_v / vn) - vT

            # W = H_reg^{-1} J^T via pre-factored tridiagonal LU per channel
            W = np.empty((4 * M, 6), dtype=float)
            for ch, ch_scale in ((0, 1.0), (1, 1.0), (2, 1.0), (3, 0.01)):
                J_ch = J[:, ch * M : (ch + 1) * M].T  # (M, 6)
                W[ch * M : (ch + 1) * M, :] = ch_scale * self._repair_lu.solve(J_ch)
            G_mat = J @ W + 1.0e-10 * np.eye(6)
            lam = np.linalg.solve(G_mat, target)
            zp = W @ lam
            dU = (self.invD * zp).reshape(4, M).T

            progressed = False
            for alpha in (1.0, 0.75, 0.5, 0.25, 0.125):
                try:
                    rep_c = self.integ.run(U + alpha * dU, with_jac=False, guard_paths=False)
                except (CandidateRejected, ValueError, RuntimeError):
                    continue
                qc = float(np.linalg.norm(rep_c.boundary[-1, :3] - self.qe))
                vc = float(np.linalg.norm(rep_c.boundary[-1, 3:6]))
                if qc + max(0.0, vc - tol_v) < err_q + err_v:
                    U = U + alpha * dU
                    rep = rep_c
                    progressed = True
                    break
            if not progressed:
                break
        return U, rep

class TrustRegionSQP(EndpointRestoration):
    """P2 fixed-beam propulsion-energy minimizer via exact-penalty trust-region SQP."""

    objective_mode = "E_PROP_ONLY_TRUST_REGION_SQP"

    def __init__(
        self,
        cfg: dict,
        plan_csv: str | Path,
        *,
        beams_npz: str | Path | None = None,
        progress_log: str | Path | None = None,
    ):
        self.cfg = cfg
        super().__init__(cfg)
        self.plan = FixedP1WithBeams(plan_csv, cfg, beams_npz=beams_npz)
        self.isac = FixedBeamISAC(cfg, self.plan)
        self.audit_params = PenaltyParams.from_cfg(cfg)
        self.progress_log = Path(progress_log) if progress_log is not None else None

        self.Emax = float(cfg["scenario"]["Emax"])
        self.Hmin = float(cfg["flight"]["Hmin"])
        q0_z = float(cfg["scenario"].get("q0", [0.0, 0.0, self.qe[2]])[2])
        self.z_ceil = max(q0_z, float(self.qe[2])) + 0.25
        self.L_ref = self.params.L_ref
        self.v_ref = max(self.v_T_max, 1.0e-3)
        self.sample_idx = sample_node_indices(cfg)

        # Strided node set for anisotropic position state-trust linearization
        stride = max(1, int(self.params.geom_stride))
        self.trust_nodes = np.arange(stride, self.M, stride, dtype=int)

        du_box = self.scales * 0.01
        du_box[3] = 0.0  # freeze yaw in main QP
        self.z_box = du_box / self.scales  # [0.01, 0.01, 0.01, 0.0]

        # Small interior SINR buffer so solutions clear refined-grid audits cleanly
        self.sinr_buf = 1.0e-4 if self.M >= 20 else 0.0

        # C0 piecewise-linear hat-basis coarse projection (4M x 4G) for smooth global reshaping
        G = int(self.params.coarse_knots)
        if self.M >= 36 and 6 <= G < self.M // 2:
            self.G_coarse = G
            self.P_coarse: np.ndarray | None = self._build_coarse_projection(self.M, G)
        else:
            self.G_coarse = 0
            self.P_coarse = None

    @staticmethod
    def _build_coarse_projection(M: int, G: int) -> np.ndarray:
        """Build (4M, 4G) C0 piecewise-linear hat-basis projection (row sums = 1)."""
        knots = np.linspace(0.0, float(M - 1), G)
        P1 = np.zeros((M, G), dtype=float)
        for m in range(M):
            if m <= knots[0]:
                P1[m, 0] = 1.0
            elif m >= knots[-1]:
                P1[m, -1] = 1.0
            else:
                j = int(np.searchsorted(knots, float(m), side="right")) - 1
                j = max(0, min(G - 2, j))
                w = (float(m) - knots[j]) / max(knots[j + 1] - knots[j], 1.0e-12)
                P1[m, j] = 1.0 - w
                P1[m, j + 1] = w
        P = np.zeros((4 * M, 4 * G), dtype=float)
        for ch in range(4):
            P[ch * M : (ch + 1) * M, ch * G : (ch + 1) * G] = P1
        return P

    # ------------------------------------------------------------------ logging
    def _log(self, event: dict[str, Any]) -> None:
        if self.progress_log is None:
            return
        self.progress_log.parent.mkdir(parents=True, exist_ok=True)
        with self.progress_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------------ helpers
    def geometry(self, rep: Replay) -> np.ndarray:
        return extract_geometry(rep, self.cfg)

    def audit(self, rep: Replay, fb_eval: FixedBeamEval | None = None) -> dict[str, Any]:
        aud, _, _ = validate_original(
            rep.controls, self.integ, self.isac, self.cfg, self.audit_params, rep=rep, fb_eval=fb_eval
        )
        return aud

    def _forward(self, U: np.ndarray, eta_p: float = 0.0) -> tuple[Replay, FixedBeamEval, float]:
        rep, gamma_f, _ = self.integ.run_forward_cont(U, eta_p=eta_p, H_ref=self.Hmin)
        fb = self.isac.evaluate(self.geometry(rep), need_grad=True)
        return rep, fb, float(gamma_f)

    def _sinr_violation(self, fb: FixedBeamEval, eta_p: float = 0.0) -> float:
        gd = 0.0
        buf = self.sinr_buf
        if np.any(fb.comm_active):
            vc = np.maximum(
                0.0,
                (fb.gamma_c_req[fb.comm_active] - fb.gamma_c[fb.comm_active])
                / np.maximum(fb.gamma_c_req[fb.comm_active], 1.0e-12) + buf - eta_p,
            )
            gd += float(np.sum(vc * vc))
        if np.any(fb.sense_active):
            vs = np.maximum(
                0.0,
                (fb.gamma_s_req[fb.sense_active] - fb.gamma_s[fb.sense_active])
                / np.maximum(fb.gamma_s_req[fb.sense_active], 1.0e-12) + buf - eta_p,
            )
            gd += float(np.sum(vs * vs))
        return gd

    def _control_smooth_reg(self, U: np.ndarray) -> tuple[float, np.ndarray]:
        """Total thrust-channel first-difference smoothness 0.5 * w * ||D(u1/scale1)||^2.

        Applied strictly to u1 (collective thrust) so terminal/mid-flight thrust ripples
        are smoothed directly without resisting smooth pitch/roll (u2, u3) reshaping.
        """
        w = float(self.params.w_u_smooth)
        if w <= 0.0 or self.M < 3:
            return 0.0, np.zeros(4 * self.M, dtype=float)
        u1_sc = U[:, 0] / self.scales[0]
        du1 = u1_sc[1:] - u1_sc[:-1]
        val = 0.5 * w * float(np.sum(du1 * du1))
        g = np.zeros((4, self.M), dtype=float)
        g[0, 1:] += w * du1
        g[0, :-1] -= w * du1
        return val, g.ravel()

    def _vel_smooth_reg(self, boundary: np.ndarray, b_nodes: np.ndarray | None = None) -> float:
        """Mild horizontal velocity temporal smoothness (w_vel_xy / M) * sum ||dv_xy||^2."""
        w = float(self.params.w_vel_xy)
        if w <= 0.0 or self.M < 3:
            return 0.0
        v_xy = boundary[:, 3:5]
        dv = v_xy[1:] - v_xy[:-1]
        val = (w / float(self.M)) * float(np.sum(dv * dv))
        if b_nodes is not None:
            g_dv = (2.0 * w / float(self.M)) * dv
            b_nodes[1:, 3:5] += g_dv
            b_nodes[:-1, 3:5] -= g_dv
        return val

    def _constraint_violation(self, rep: Replay, fb: FixedBeamEval, gamma_f: float, eta_p: float = 0.0) -> float:
        """Total violation V = Gamma_d + Gamma_f + Omega (terminal) + energy."""
        gd = self._sinr_violation(fb, eta_p)
        q_diff = rep.boundary[-1, :3] - self.qe
        vT = rep.boundary[-1, 3:6]
        omega_pos = float(np.dot(q_diff, q_diff)) / (self.L_ref * self.L_ref)
        r_v = max(0.0, float(np.dot(vT, vT)) - self.v_T_max ** 2)
        E_tot = float(rep.Eprop) + float(self.plan.Ecpu) + float(self.plan.E_RF_J)
        r_E = max(0.0, (E_tot - self.Emax) / self.Emax)
        omega = omega_pos + (r_v / self.v_ref**2) ** 2 + r_E * r_E
        return gd + float(gamma_f) + omega

    # ------------------------------------------------------------ zeta schedule
    def _zeta_schedule(self, max_inner: int) -> list[tuple[float, int, bool]]:
        """Coarse-to-fine continuation schedule: (zeta, inner_iters, use_coarse)."""
        p = self.params
        base_n = max(4, int(max_inner))
        if self.P_coarse is not None:
            return [
                (float(p.zeta0), max(6, int(round(0.7 * base_n))), True),
                (float(p.zeta0), max(8, int(round(0.9 * base_n))), False),
                (float(p.zeta0) * float(p.zeta_factor), max(5, int(round(0.6 * base_n))), False),
                (min(1.0e-3, float(p.zeta_min)), max(4, int(round(0.45 * base_n))), False),
            ]
        return [
            (float(p.zeta0), max(24, int(round(3.4 * base_n))), False),
            (float(p.zeta0) * float(p.zeta_factor), max(12, int(round(1.6 * base_n))), False),
            (min(1.0e-3, float(p.zeta_min)), max(8, int(round(1.0 * base_n))), False),
        ]

    # --------------------------------------------------------------- QP subproblem
    def _qp_step(
        self,
        U: np.ndarray,
        rep: Replay,
        fb: FixedBeamEval,
        z_nk: float,
        eta_p: float,
        trust: float,
        *,
        use_coarse: bool = False,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        M = self.M
        Emax = self.Emax
        invD = self.invD
        p = self.params

        n_term = 6
        geom_meta: list[tuple[int, int, int]] = []
        trust_set = set(int(m) for m in self.trust_nodes)
        for m in self.trust_nodes:
            for s in (0, 1, 2):
                geom_meta.append((int(m), s, -1))
        # Dynamic lowest-altitude guard: when any unmonitored interior node nears Hmin,
        # add up to 6 lowest z-only nodes so the trajectory cannot dip millimeters below Hmin
        # between strided trust nodes.
        z_int = rep.boundary[1:M, 2]
        low_cand = [int(i + 1) for i in np.argsort(z_int) if (int(i + 1) not in trust_set and float(z_int[i]) < self.Hmin + 0.50)][:6]
        for m in low_cand:
            geom_meta.append((m, 2, -1))
        n_geom = len(geom_meta)

        sinr_cands: list[tuple[float, str, int]] = []
        for n in range(len(self.sample_idx)):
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
        n_sinr = len(sinr_cands)

        n_cols = n_term + n_geom + n_sinr
        Lam_T = np.zeros((13, n_cols), dtype=float)
        for i in range(n_term):
            Lam_T[i, i] = 1.0
        bn_mat = np.zeros((M + 1, 13, n_cols), dtype=float)
        for gi, (m, s, _) in enumerate(geom_meta):
            bn_mat[m, s, n_term + gi] = 1.0
            geom_meta[gi] = (m, s, n_term + gi)

        sinr_ubs: list[float] = []
        for k, (rm, kind, n_sl) in enumerate(sinr_cands):
            nd = int(self.sample_idx[n_sl])
            col = n_term + n_geom + k
            if kind == "c":
                req = max(float(fb.gamma_c_req[n_sl]), 1.0e-12)
                bn_mat[nd, GEOM_STATE_IDX, col] = -fb.grad_z_c[n_sl] / req
            else:
                req = max(float(fb.gamma_s_req[n_sl]), 1.0e-12)
                bn_mat[nd, GEOM_STATE_IDX, col] = -fb.grad_z_s[n_sl] / req
            ub_s = max(rm * 0.90, rm - 1.0e-4) if rm > 0.0 else rm
            sinr_ubs.append(ub_s)

        grad_xM = np.zeros(13, dtype=float)
        grad_xM[12] = 1.0 / Emax
        E_tot = float(rep.Eprop) + float(self.plan.Ecpu) + float(self.plan.E_RF_J)
        r_E = max(0.0, (E_tot - Emax) / Emax)
        if r_E > 0.0:
            grad_xM[12] += z_nk * (2.0 * r_E / Emax)

        b_nodes = np.zeros((M + 1, 13), dtype=float)
        self._vel_smooth_reg(rep.boundary, b_nodes)
        buf = self.sinr_buf
        for n in range(len(self.sample_idx)):
            nd = int(self.sample_idx[n])
            if fb.comm_active[n]:
                req = max(float(fb.gamma_c_req[n]), 1.0e-12)
                r = (req - float(fb.gamma_c[n])) / req + buf - eta_p
                if r > 0.0:
                    b_nodes[nd, GEOM_STATE_IDX] += (-2.0 * z_nk * r / req) * fb.grad_z_c[n]
            if fb.sense_active[n]:
                req = max(float(fb.gamma_s_req[n]), 1.0e-12)
                r = (req - float(fb.gamma_s[n])) / req + buf - eta_p
                if r > 0.0:
                    b_nodes[nd, GEOM_STATE_IDX] += (-2.0 * z_nk * r / req) * fb.grad_z_s[n]

        gU, gcols = self.integ.run_backward_cont_multi(
            U, rep.fine, grad_xM, b_nodes,
            Lam_T, bn_mat,
            eta_p=eta_p, H_ref=self.Hmin, a_weight=z_nk,
        )

        _, g_smooth = self._control_smooth_reg(U)
        g_obj = gU.T.ravel() * invD + g_smooth
        obj_scale = max(float(np.max(np.abs(g_obj))), 1.0)
        g_scaled = g_obj / obj_scale

        Jq = np.vstack([gcols[:, :, i].T.ravel() * invD for i in range(3)])
        Jv = np.vstack([gcols[:, :, i].T.ravel() * invD for i in range(3, 6)])
        q_err = rep.boundary[-1, :3] - self.qe
        vT = rep.boundary[-1, 3:6]

        sinr_rows: list[np.ndarray] = []
        sinr_ubs_scaled: list[float] = []
        for k in range(n_sinr):
            row = gcols[:, :, n_term + n_geom + k].T.ravel() * invD
            rn = max(1.0, float(np.linalg.norm(row)))
            sinr_rows.append(row / rn)
            sinr_ubs_scaled.append(sinr_ubs[k] / rn)

        reg_diag = np.full(4 * M, 0.1, dtype=float)
        reg_diff_val = float(p.reg_diff_val)

        # Anisotropic position state-trust rows + zero-cost linearized altitude floor guard
        rows: list[np.ndarray] = []
        ubs: list[float] = []
        st_xy = p.state_trust_xy_m
        st_z = p.state_trust_z_m
        for (m, s, col) in geom_meta:
            J = gcols[:, :, col].T.ravel() * invD
            rn = max(float(np.linalg.norm(J)), 1.0)
            if s == 2:
                z_m = float(rep.boundary[m, 2])
                ub_up = min(st_z, max(0.0, self.z_ceil - z_m))
                ub_down = min(st_z, max(-0.005, z_m - (self.Hmin + 0.015)))
                rows.append(J / rn)
                ubs.append(ub_up / rn)
                rows.append(-J / rn)
                ubs.append(ub_down / rn)
            else:
                rows.append(J / rn)
                ubs.append(st_xy / rn)
                rows.append(-J / rn)
                ubs.append(st_xy / rn)

        # Sparse per-channel control box passed directly as trust_vec (no dense box rows)
        if use_coarse and self.P_coarse is not None:
            G = self.G_coarse
            decision_n = 4 * G
            proj_mat = self.P_coarse
            reg_diag_use = np.full(decision_n, 0.1, dtype=float)
            z_box_use = self.z_box.copy()
            z_box_use[1:3] *= float(p.coarse_u23_mult)
            trust_vec = np.repeat(z_box_use * float(trust), G)
        else:
            decision_n = 4 * M
            proj_mat = None
            reg_diag_use = reg_diag
            trust_vec = np.repeat(self.z_box * float(trust), M)

        eq_rn = np.maximum(np.linalg.norm(Jq, axis=1), 1.0)
        A_eq = Jq / eq_rn[:, None]
        b_eq = -q_err / eq_rn

        step, status = solve_main_qp_clarabel(
            decision_n=decision_n,
            M=M,
            U=U,
            invD=invD,
            MIX=MIX,
            omega_max_sq=self.omega_max ** 2,
            projection=proj_mat,
            g_obj=g_scaled,
            reg_diag=reg_diag_use,
            A_eq=A_eq,
            b_eq=b_eq,
            use_soc_speed=True,
            v0=vT,
            Jv_scaled=Jv,
            speed_qp_target=0.9 * self.v_T_max,
            speed_row_scaled=None,
            speed_ub_scaled=0.0,
            lin_rows=rows,
            lin_ubs=ubs,
            curv_rows=[],
            curv_coeffs=[],
            curv_ubs=[],
            trust=float(trust),
            trust_vec=trust_vec,
            max_iter=int(self.cfg["p2"].get("clarabel_max_iter", 250)),
            time_limit_s=float(self.cfg["p2"].get("clarabel_time_limit_s", 45.0)),
            reg_diff_val=reg_diff_val,
            sinr_rows=sinr_rows,
            sinr_ubs=sinr_ubs_scaled,
            sinr_slack_penalty=200.0,
        )
        info = {"status": status, "n_state_trust_rows": n_geom, "objective_scale": obj_scale, "coarse": bool(proj_mat is not None)}
        if step is None:
            return None, info
        step_full = (proj_mat @ step) if proj_mat is not None else step
        dU = (invD * step_full).reshape(4, M).T
        return dU, info

    # ------------------------------------------------------------ main entry
    def run(
        self,
        U_init: np.ndarray,
        max_outer_iters: int | None = None,
        *,
        sqp_max_iter: int | None = None,
        baseline_rep: Replay | None = None,
        baseline_eval: FixedBeamEval | None = None,
    ) -> tuple[np.ndarray, dict[str, Any], Replay]:
        t0 = time.perf_counter()
        p = self.params
        max_inner = int(sqp_max_iter) if sqp_max_iter is not None else (
            int(max_outer_iters) if max_outer_iters is not None else int(p.max_iter)
        )
        max_inner = max(4, max_inner)

        U0 = np.asarray(U_init, dtype=float).copy()
        U0, rep_init = self._endpoint_repair(U0, max_iters=15, rep0=baseline_rep)
        if rep_init is not None and baseline_rep is not None and not np.array_equal(U0, U_init):
            baseline_eval = None

        base_audit, base_rep, base_fb = validate_original(
            U0, self.integ, self.isac, self.cfg, self.audit_params,
            rep=rep_init if rep_init is not None else baseline_rep,
            fb_eval=baseline_eval,
        )
        if base_rep is None:
            raise RuntimeError(f"Initial trajectory failed BEMT integration: {base_audit.get('error')}")

        best_U = U0.copy()
        best_rep = base_rep
        best_audit = dict(base_audit)
        best_E = float(base_audit["E_prop_J"]) if base_audit["feasible"] else float("inf")
        feasible_archive: list[tuple[float, np.ndarray, Replay, FixedBeamEval | None, dict[str, Any]]] = []
        if base_audit["feasible"]:
            feasible_archive.append((best_E, U0.copy(), base_rep, base_fb, dict(base_audit)))

        def _try_update_best(Uc: np.ndarray, rep_c: Replay, fb_c: FixedBeamEval) -> dict[str, Any]:
            nonlocal best_E, best_U, best_rep, best_audit
            aud = self.audit(rep_c, fb_c)
            if aud["feasible"]:
                ec = float(rep_c.Eprop)
                feasible_archive.append((ec, Uc.copy(), rep_c, fb_c, dict(aud)))
                if ec < best_E - p.improve_tol_J:
                    best_E = ec
                    best_U = Uc.copy()
                    best_rep = rep_c
                    best_audit = dict(aud)
            return aud

        zeta_sched = self._zeta_schedule(max_inner)
        U = U0.copy()
        trust = float(p.trust_initial)
        history: list[dict[str, Any]] = []

        for oi, (zeta, n_iters_oi, use_coarse) in enumerate(zeta_sched):
            z_nk = zeta ** (-p.kappa)
            # Final continuation level uses zero relaxation (eta_p = 0) and stronger penalty
            # so any boundary-grazing SINR or altitude constraint snaps cleanly into feasible interior.
            if oi == len(zeta_sched) - 1:
                eta_p = 0.0
                z_nk = max(z_nk, 3000.0)
            else:
                eta_p = p.O_p * (zeta ** p.eps_p)
            if oi > 0:
                trust = max(trust, 0.5)
            # Evaluate once at the start of each continuation level (reused across inner steps)
            try:
                rep, fb, gamma_f = self._forward(U, eta_p)
            except (CandidateRejected, ValueError, RuntimeError):
                U = best_U.copy()
                rep, fb, gamma_f = self._forward(U, eta_p)

            stall_streak = 0
            last_alpha = 0.5
            for it in range(n_iters_oi):
                it_t0 = time.perf_counter()
                dU, qp_info = self._qp_step(U, rep, fb, z_nk, eta_p, trust, use_coarse=use_coarse)
                if dU is None:
                    trust = max(p.trust_min, trust * p.trust_shrink)
                    history.append({
                        "stage": "tr_sqp", "outer": oi, "zeta": zeta, "iter": it,
                        "accepted": False, "reason": f"qp_fail:{qp_info['status']}",
                    })
                    if trust <= p.trust_min * 1.5:
                        break
                    continue

                E_prev = float(rep.Eprop)
                reg_cur, _ = self._control_smooth_reg(U)
                reg_cur += self._vel_smooth_reg(rep.boundary)
                V_cur = self._constraint_violation(rep, fb, gamma_f, eta_p)
                Q_cur = E_prev / self.Emax + reg_cur + z_nk * V_cur

                accepted = False
                accept_alpha = 0.0
                alpha_start = min(1.0, max(0.25, 2.0 * last_alpha))
                alphas = [a for a in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03, 0.015, 0.008) if a <= alpha_start + 1.0e-9]
                for alpha in alphas:
                    U_cand = U + alpha * dU
                    try:
                        rep_c, fb_c, gf_c = self._forward(U_cand, eta_p)
                    except (CandidateRejected, ValueError, RuntimeError):
                        continue
                    reg_c, _ = self._control_smooth_reg(U_cand)
                    reg_c += self._vel_smooth_reg(rep_c.boundary)
                    V_c = self._constraint_violation(rep_c, fb_c, gf_c, eta_p)
                    Q_c = float(rep_c.Eprop) / self.Emax + reg_c + z_nk * V_c
                    if Q_c < Q_cur - 1.0e-10 * max(1.0, abs(Q_cur)):
                        accepted = True
                        accept_alpha = alpha
                        U_new, rep_new, fb_new, gf_new = U_cand, rep_c, fb_c, gf_c
                        break

                aud_now: dict[str, Any] | None = None
                if accepted:
                    # Conditional smooth endpoint repair: keep terminal error < 5 mm so
                    # omega_pos never pollutes the line search at higher z_nk.
                    q_err_new = float(np.linalg.norm(rep_new.boundary[-1, :3] - self.qe))
                    v_err_new = max(0.0, float(np.linalg.norm(rep_new.boundary[-1, 3:6])) - self.v_T_max)
                    if q_err_new > 0.005 or v_err_new > 0.0:
                        U_rep, _ = self._endpoint_repair(U_new, max_iters=6, tol_m=0.004, rep0=rep_new)
                        try:
                            rep_r, fb_r, gf_r = self._forward(U_rep, eta_p)
                            reg_r, _ = self._control_smooth_reg(U_rep)
                            reg_r += self._vel_smooth_reg(rep_r.boundary)
                            V_r = self._constraint_violation(rep_r, fb_r, gf_r, eta_p)
                            Q_r = float(rep_r.Eprop) / self.Emax + reg_r + z_nk * V_r
                            aud_r = self.audit(rep_r, fb_r)
                            if aud_r["feasible"] or (Q_r <= Q_cur and (not fb_new.sinr_ok or fb_r.sinr_ok)):
                                U, rep, fb, gamma_f = U_rep, rep_r, fb_r, gf_r
                                aud_now = _try_update_best(U, rep, fb)
                            else:
                                U, rep, fb, gamma_f = U_new, rep_new, fb_new, gf_new
                                aud_now = _try_update_best(U, rep, fb)
                        except (CandidateRejected, ValueError, RuntimeError):
                            U, rep, fb, gamma_f = U_new, rep_new, fb_new, gf_new
                            aud_now = _try_update_best(U, rep, fb)
                    else:
                        U, rep, fb, gamma_f = U_new, rep_new, fb_new, gf_new
                        aud_now = _try_update_best(U, rep, fb)

                if accepted:
                    last_alpha = accept_alpha
                    if accept_alpha >= 0.5:
                        trust = min(p.trust_max, trust * p.trust_expand)
                    elif accept_alpha <= 0.0625:
                        trust = max(p.trust_min, trust * p.trust_shrink)
                else:
                    trust = max(p.trust_min, trust * p.trust_shrink)

                reg_now, _ = self._control_smooth_reg(U)
                reg_now += self._vel_smooth_reg(rep.boundary)
                V_now = self._constraint_violation(rep, fb, gamma_f, eta_p)
                Q_now = float(rep.Eprop) / self.Emax + reg_now + z_nk * V_now
                feas_now = bool(aud_now["feasible"]) if aud_now is not None else bool(self.audit(rep, fb)["feasible"])

                rec = {
                    "stage": "tr_sqp", "control_groups": self.M, "outer": oi, "zeta": zeta,
                    "z_nk": z_nk, "iter": it, "accepted": accepted, "alpha": accept_alpha,
                    "trust": trust, "E_prop_J": float(rep.Eprop), "best_E_prop_J": best_E,
                    "violation": V_now, "feasible": feas_now,
                    "elapsed_s": round(time.perf_counter() - it_t0, 3),
                }
                history.append(rec)
                self._log({"stage": "tr_sqp", **rec})
                print(
                    f"[P2-TRSQP(G={self.M})] out={oi} zeta={zeta:.1e} it={it:2d} "
                    f"acc={accepted} a={accept_alpha:.3f} trust={trust:.4f} "
                    f"E={float(rep.Eprop):.2f}J best_E={best_E:.2f}J V={V_now:.3e} "
                    f"({rec['elapsed_s']}s)", flush=True,
                )

                if not accepted and trust <= p.trust_min * 1.5:
                    break
                if accepted and feas_now and abs(E_prev - float(rep.Eprop)) < 2.0 and abs(Q_cur - Q_now) / max(1.0, abs(Q_cur)) < 2.0e-5:
                    stall_streak += 1
                    if stall_streak >= 2:
                        break
                else:
                    stall_streak = 0

        # Independent 2x refined-grid verification walking ranked feasible_archive
        refined_check_ok = None
        if p.refine_check_factor > 1 and feasible_archive:
            cfg_ref = json.loads(json.dumps(self.cfg))
            cfg_ref["p2"]["dt_integrate"] = float(self.cfg["p2"]["dt_integrate"]) / float(p.refine_check_factor)
            integ_ref = Integrator(cfg_ref)
            ranked = sorted(feasible_archive, key=lambda item: item[0])
            verified_candidate = None
            for e_c, u_c, rep_c, fb_c, aud_c in ranked:
                aud_ref, _, _ = validate_original(u_c, integ_ref, self.isac, cfg_ref, self.audit_params)
                if aud_ref["feasible"]:
                    verified_candidate = (e_c, u_c, rep_c, aud_c)
                    break
            if verified_candidate is not None:
                best_E, best_U, best_rep, best_audit = verified_candidate
                refined_check_ok = True
            else:
                refined_check_ok = False
                best_audit = dict(best_audit, feasible=False, refined_grid_failed=True)

        status = "INFEASIBLE" if not best_audit["feasible"] else (
            "CONVERGED_IMPROVED" if float(best_E) < float(base_audit["E_prop_J"]) - p.improve_tol_J
            else "NO_IMPROVEMENT_FEASIBLE"
        )
        accepted_steps = sum(1 for h in history if h.get("accepted"))
        result = {
            "status": status,
            "solver": "TRUST_REGION_SQP",
            "accepted": int(accepted_steps),
            "baseline": base_audit,
            "final": best_audit,
            "E_prop_improvement_J": float(base_audit["E_prop_J"] - best_E) if best_audit["feasible"] else 0.0,
            "refined_grid_verified": refined_check_ok,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "algorithm": {
                "method": "Control-Parameterized Continuous-Adjoint Exact-Penalty Trust-Region SQP (V35_Gemini)",
                "grad_mode": "continuous_adjoint",
                "control_groups": self.M,
                "kappa": p.kappa,
                "zeta0": p.zeta0,
                "zeta_min": p.zeta_min,
                "L_ref": p.L_ref,
                "geom_stride": p.geom_stride,
                "trust_initial": p.trust_initial,
            },
            "history": history,
        }
        return best_U, result, best_rep
