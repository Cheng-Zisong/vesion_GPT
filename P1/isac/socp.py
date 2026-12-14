from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import importlib.util
import numpy as np

from .array import upa_steering_vector
from .channel import ISACChannels
from .config import ISACConfig
from .rates import comm_sinr, sensing_sinr, action_services_bits


@dataclass
class SocpEntry:
    """One (slot, joint ISAC action) physical-layer response."""
    feasible: bool
    P_tx_W: float
    C_bits: float
    sensing_bits: np.ndarray
    w_c: np.ndarray | None
    w_s: np.ndarray | None
    gamma_c: float
    gamma_s: float
    solver_status: str
    communication_active: bool
    sensing_target_one_based: int

    def feature_vector(self) -> np.ndarray:
        """Action feature [chi, Ptx, C, s_1,...,s_K]."""
        return np.r_[
            float(self.feasible), self.P_tx_W, self.C_bits,
            np.asarray(self.sensing_bits, dtype=float)
        ]

    def as_json_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sensing_bits"] = np.asarray(self.sensing_bits, dtype=float).tolist()
        d["w_c"] = None if self.w_c is None else [
            [float(z.real), float(z.imag)] for z in np.asarray(self.w_c).ravel()
        ]
        d["w_s"] = None if self.w_s is None else [
            [float(z.real), float(z.imag)] for z in np.asarray(self.w_s).ravel()
        ]
        return d


@dataclass
class _JointSolution:
    feasible: bool
    normalized_power: float
    w_c: np.ndarray | None
    w_s: np.ndarray | None
    x: np.ndarray | None
    status: str


class _CasadiIpoptJointSolver:
    """Smooth real-valued representation of the TeX SOC constraints.

    The base-QoS joint problem remains a convex SOCP. This backend
    passes its norm inequalities to IPOPT as a smooth convex NLP, and is used
    as a development fallback when a conic solver (MOSEK/Clarabel) is absent.
    Production conic-solver use is supported by the optional CVXPY backend.
    """

    def __init__(self, mt: int, p_res_w: float, verbose: bool = False):
        import casadi as ca

        self.ca = ca
        self.mt = int(mt)
        self.p_res_w = float(p_res_w)
        n = self.mt
        x = ca.MX.sym("x", 4 * n)
        p = ca.MX.sym("p", 4 * n + 2)
        hr, hi = p[0:n], p[n:2*n]
        gr, gi = p[2*n:3*n], p[3*n:4*n]
        gamma_c, gamma_s = p[4*n], p[4*n + 1]
        wc_r, wc_i = x[0:n], x[n:2*n]
        ws_r, ws_i = x[2*n:3*n], x[3*n:4*n]

        def inner_real_imag(ar, ai, br, bi):
            re = ca.dot(ar, br) + ca.dot(ai, bi)
            im = ca.dot(ar, bi) - ca.dot(ai, br)
            return re, im

        hc_wc_r, hc_wc_i = inner_real_imag(hr, hi, wc_r, wc_i)
        hc_ws_r, hc_ws_i = inner_real_imag(hr, hi, ws_r, ws_i)
        gs_wc_r, gs_wc_i = inner_real_imag(gr, gi, wc_r, wc_i)
        gs_ws_r, gs_ws_i = inner_real_imag(gr, gi, ws_r, ws_i)

        comm_soc_margin = hc_wc_r - ca.sqrt(gamma_c) * ca.sqrt(
            hc_ws_r**2 + hc_ws_i**2 + 1.0
        )
        sense_soc_margin = gs_ws_r - ca.sqrt(gamma_s) * ca.sqrt(
            gs_wc_r**2 + gs_wc_i**2 + 1.0
        )
        constraints = ca.vertcat(
            hc_wc_i,
            gs_ws_i,
            hc_wc_r,
            gs_ws_r,
            comm_soc_margin,
            sense_soc_margin,
        )
        nlp = {"x": x, "p": p, "f": ca.dot(x, x), "g": constraints}
        options = {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.tol": 1e-9,
            "ipopt.acceptable_tol": 1e-7,
            "ipopt.acceptable_iter": 5,
            "ipopt.max_iter": 350,
            "ipopt.mu_strategy": "adaptive",
            "ipopt.warm_start_init_point": "yes",
            "ipopt.bound_relax_factor": 1e-10,
            "ipopt.hessian_approximation": "exact",
        }
        if verbose:
            options["ipopt.print_level"] = 4
            options["print_time"] = True
        self.solver = ca.nlpsol("joint_isac_socp_ipopt", "ipopt", nlp, options)
        self.lbg = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.ubg = np.array([0.0, 0.0, np.inf, np.inf, np.inf, np.inf])
        self._last_x: np.ndarray | None = None

    def _make_seed(self, hbar: np.ndarray, gbar: np.ndarray,
                   gamma_c: float, gamma_s: float) -> np.ndarray:
        """Zero-forcing seed when possible, matched-filter fallback otherwise."""
        eps = 1e-14
        # w_c is placed in null(g^H), and w_s in null(h^H), when these
        # projected directions are numerically meaningful.
        proj_h = hbar - gbar * (np.vdot(gbar, hbar) / max(np.vdot(gbar, gbar).real, eps))
        proj_g = gbar - hbar * (np.vdot(hbar, gbar) / max(np.vdot(hbar, hbar).real, eps))
        gain_h = np.vdot(hbar, proj_h)
        gain_g = np.vdot(gbar, proj_g)
        if abs(gain_h) > 1e-10 * max(np.linalg.norm(hbar) * np.linalg.norm(proj_h), 1.0):
            vc = (1.15 * np.sqrt(gamma_c) / gain_h) * proj_h
        else:
            vc = (1.15 * np.sqrt(gamma_c) / max(np.vdot(hbar, hbar).real, eps)) * hbar
        if abs(gain_g) > 1e-10 * max(np.linalg.norm(gbar) * np.linalg.norm(proj_g), 1.0):
            vs = (1.15 * np.sqrt(gamma_s) / gain_g) * proj_g
        else:
            vs = (1.15 * np.sqrt(gamma_s) / max(np.vdot(gbar, gbar).real, eps)) * gbar
        # Remove tiny numerical imaginary parts in the desired inner products
        # through the same phase convention used by the SOCP.
        if np.vdot(hbar, vc).real < 0:
            vc = -vc
        if np.vdot(gbar, vs).real < 0:
            vs = -vs
        return np.r_[vc.real, vc.imag, vs.real, vs.imag].astype(float)

    def solve_min_power(
        self, h_b: np.ndarray, g_k: np.ndarray,
        gamma_c: float, gamma_s: float,
        x0: np.ndarray | None = None,
    ) -> _JointSolution:
        h = np.asarray(h_b, dtype=np.complex128).reshape(self.mt)
        g = np.asarray(g_k, dtype=np.complex128).reshape(self.mt)
        if self.p_res_w <= 0.0:
            raise ValueError("Reserved transmit power must be positive")
        # Scale beam variables by sqrt(P_res) and normalize each SOC by its
        # corresponding thermal-noise standard deviation. This improves NLP
        # conditioning without changing the original physical constraints.
        sigma_b = np.sqrt(self._sigma_b2_w)
        sigma_s = np.sqrt(self._sigma_s2_w)
        scale = np.sqrt(self.p_res_w)
        hbar = scale * h / sigma_b
        gbar = scale * g / sigma_s
        p = np.r_[hbar.real, hbar.imag, gbar.real, gbar.imag,
                  float(gamma_c), float(gamma_s)]
        warm_seed = x0 if x0 is not None else self._last_x
        cold_seed = self._make_seed(hbar, gbar, gamma_c, gamma_s)
        seeds = [warm_seed, cold_seed] if warm_seed is not None else [cold_seed]
        last_status = "IPOPT_NOT_RUN"
        for seed in seeds:
            try:
                sol = self.solver(x0=seed, p=p, lbg=self.lbg, ubg=self.ubg)
                x = np.asarray(sol["x"], dtype=float).reshape(-1)
                stats = self.solver.stats()
                last_status = str(stats.get("return_status", "unknown"))
                # Re-evaluate the original physical SINRs and phase convention.
                wc = scale * (x[:self.mt] + 1j * x[self.mt:2*self.mt])
                ws = scale * (x[2*self.mt:3*self.mt] + 1j * x[3*self.mt:4*self.mt])
                gamma_c_actual = abs(np.vdot(h, wc))**2 / (abs(np.vdot(h, ws))**2 + self._sigma_b2_w)
                gamma_s_actual = abs(np.vdot(g, ws))**2 / (abs(np.vdot(g, wc))**2 + self._sigma_s2_w)
                phase_err = max(abs(np.vdot(h, wc).imag), abs(np.vdot(g, ws).imag))
                soc_feasible = (
                    gamma_c_actual >= gamma_c * (1.0 - 2e-6)
                    and gamma_s_actual >= gamma_s * (1.0 - 2e-6)
                    and phase_err <= 2e-5 * max(sigma_b, sigma_s, 1e-12)
                    and np.vdot(h, wc).real >= -1e-9
                    and np.vdot(g, ws).real >= -1e-9
                )
                normalized_power = float(np.dot(x, x))
                success = bool(stats.get("success", False)) or soc_feasible
                if success and soc_feasible and np.isfinite(normalized_power):
                    self._last_x = x.copy()
                    return _JointSolution(True, normalized_power, wc, ws, x, last_status)
            except Exception as exc:
                last_status = f"IPOPT_EXCEPTION:{type(exc).__name__}:{exc}"
        return _JointSolution(False, float("inf"), None, None, None, last_status)

    def set_noise(self, sigma_b2_w: float, sigma_s2_w: float) -> None:
        self._sigma_b2_w = float(sigma_b2_w)
        self._sigma_s2_w = float(sigma_s2_w)


class _CvxpyJointSolver:
    """Native complex SOCP backend using numerically scaled CVXPY variables.

    The physical beamformers are parameterized as
        w_c = sqrt(P_res) v_c,  w_s = sqrt(P_res) v_s,
    while the channels are normalized by the corresponding thermal-noise
    standard deviations.  The SOC noise terms therefore become exactly one,
    and the objective is normalized transmit power P_tx/P_res.

    The single base-QoS solve is independently re-evaluated in the original
    physical units. Solver status (including OPTIMAL_INACCURATE) is kept
    separate from physical feasibility before the response is admitted to
    the lookup table.
    """

    _PHYSICAL_RTOL = 2e-6

    def __init__(self, solver_name: str, p_res_w: float, verbose: bool = False):
        import cvxpy as cp

        self.cp = cp
        self.solver_name = str(solver_name).upper()
        self.p_res_w = float(p_res_w)
        self.verbose = bool(verbose)

    def solve_min_power(
        self,
        h_b: np.ndarray,
        g_k: np.ndarray,
        gamma_c: float,
        gamma_s: float,
        sigma_b2: float,
        sigma_s2: float,
        h_perturbed: list[np.ndarray] | None = None,
        g_perturbed: list[np.ndarray] | None = None,
        gamma_c_robust: float | None = None,
        gamma_s_robust: float | None = None,
    ) -> _JointSolution:
        cp = self.cp
        h = np.asarray(h_b, dtype=np.complex128).reshape(-1)
        g = np.asarray(g_k, dtype=np.complex128).reshape(-1)
        mt = h.size
        if g.size != mt:
            raise ValueError("Communication and sensing channels must have equal length")
        if self.p_res_w <= 0.0:
            raise ValueError("Reserved transmit power must be positive")
        if sigma_b2 <= 0.0 or sigma_s2 <= 0.0:
            raise ValueError("Noise powers must be positive")

        sigma_b = float(np.sqrt(sigma_b2))
        sigma_s = float(np.sqrt(sigma_s2))
        scale = float(np.sqrt(self.p_res_w))
        hbar = scale * h / sigma_b
        gbar = scale * g / sigma_s

        vc = cp.Variable(mt, complex=True)
        vs = cp.Variable(mt, complex=True)
        h_vc = np.conj(hbar) @ vc
        h_vs = np.conj(hbar) @ vs
        g_vc = np.conj(gbar) @ vc
        g_vs = np.conj(gbar) @ vs

        constraints = [
            cp.imag(h_vc) == 0,
            cp.real(h_vc) >= 0,
            cp.norm(
                cp.hstack([cp.reshape(h_vs, (1,), order="F"), np.array([1.0])]), 2
            ) <= cp.real(h_vc) / np.sqrt(gamma_c),
            cp.imag(g_vs) == 0,
            cp.real(g_vs) >= 0,
            cp.norm(
                cp.hstack([cp.reshape(g_vc, (1,), order="F"), np.array([1.0])]), 2
            ) <= cp.real(g_vs) / np.sqrt(gamma_s),
        ]
        # Optional broad-null angle-robust SOC constraints at perturbed LOS directions.
        gc_rob = float(gamma_c if gamma_c_robust is None else gamma_c_robust)
        gs_rob = float(gamma_s if gamma_s_robust is None else gamma_s_robust)
        if h_perturbed:
            for hp in h_perturbed:
                hp_bar = scale * np.asarray(hp, dtype=np.complex128).reshape(mt) / sigma_b
                hp_vc = np.conj(hp_bar) @ vc
                hp_vs = np.conj(hp_bar) @ vs
                constraints.extend([
                    cp.real(hp_vc) >= 0,
                    cp.norm(
                        cp.hstack([cp.reshape(hp_vs, (1,), order="F"), np.array([1.0])]), 2
                    ) <= cp.real(hp_vc) / np.sqrt(gc_rob),
                ])
        if g_perturbed:
            for gp in g_perturbed:
                gp_bar = scale * np.asarray(gp, dtype=np.complex128).reshape(mt) / sigma_s
                gp_vc = np.conj(gp_bar) @ vc
                gp_vs = np.conj(gp_bar) @ vs
                constraints.extend([
                    cp.real(gp_vs) >= 0,
                    cp.norm(
                        cp.hstack([cp.reshape(gp_vc, (1,), order="F"), np.array([1.0])]), 2
                    ) <= cp.real(gp_vs) / np.sqrt(gs_rob),
                ])
        objective = cp.Minimize(cp.sum_squares(cp.abs(vc)) + cp.sum_squares(cp.abs(vs)))
        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(
                solver=self.solver_name,
                verbose=self.verbose,
                warm_start=True,
            )
        except Exception as exc:
            return _JointSolution(
                False, float("inf"), None, None, None,
                f"{self.solver_name}_EXCEPTION:{type(exc).__name__}:{exc}",
            )

        status = str(problem.status)
        if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return _JointSolution(False, float("inf"), None, None, None, status)
        if vc.value is None or vs.value is None or problem.value is None:
            return _JointSolution(
                False, float("inf"), None, None, None,
                f"{status}:NO_SOLUTION_VALUE",
            )

        vcv = np.asarray(vc.value, dtype=np.complex128).reshape(mt)
        vsv = np.asarray(vs.value, dtype=np.complex128).reshape(mt)
        wc = scale * vcv
        ws = scale * vsv
        normalized_power = float(np.vdot(vcv, vcv).real + np.vdot(vsv, vsv).real)

        # Independent physical-unit post-check for the base-QoS solve.
        gamma_c_actual = (
            abs(np.vdot(h, wc)) ** 2
            / (abs(np.vdot(h, ws)) ** 2 + sigma_b2)
        )
        gamma_s_actual = (
            abs(np.vdot(g, ws)) ** 2
            / (abs(np.vdot(g, wc)) ** 2 + sigma_s2)
        )
        phase_err = max(abs(np.vdot(h, wc).imag), abs(np.vdot(g, ws).imag))
        physical_ok = (
            np.isfinite(normalized_power)
            and gamma_c_actual >= gamma_c * (1.0 - self._PHYSICAL_RTOL)
            and gamma_s_actual >= gamma_s * (1.0 - self._PHYSICAL_RTOL)
            and phase_err <= 2e-5 * max(sigma_b, sigma_s, 1e-12)
            and np.vdot(h, wc).real >= -1e-9
            and np.vdot(g, ws).real >= -1e-9
        )
        if not physical_ok:
            gc_ratio = gamma_c_actual / gamma_c
            gs_ratio = gamma_s_actual / gamma_s
            return _JointSolution(
                False, float("inf"), None, None, None,
                f"{status}:PHYSICAL_POSTCHECK_FAILED:"
                f"gc_ratio={gc_ratio:.9g}:gs_ratio={gs_ratio:.9g}",
            )
        return _JointSolution(True, normalized_power, wc, ws, None, status)


class JointBeamformingSOCP:
    """Solve the fixed-(communication, one-target sensing) beamforming SOCP.

    Production default: CVXPY + CLARABEL.  MOSEK and CPLEX are supported as
    optional conic cross-validation backends; CasADi/IPOPT remains a
    development/emergency fallback using an SOC-equivalent smooth NLP.
    """

    _CONIC_BACKENDS = {
        "clarabel": "CLARABEL",
        "mosek": "MOSEK",
        "cplex": "CPLEX",
    }

    def __init__(self, cfg: ISACConfig, backend: str = "auto"):
        self.cfg = cfg
        self.backend_name = ""
        self._ipopt: _CasadiIpoptJointSolver | None = None
        self._cvxpy: _CvxpyJointSolver | None = None
        requested = backend.lower()
        allowed = {"auto", "ipopt", *self._CONIC_BACKENDS.keys()}
        if requested not in allowed:
            raise ValueError(f"Unsupported SOCP backend: {backend}")

        if requested != "ipopt" and importlib.util.find_spec("cvxpy"):
            import cvxpy as cp

            installed = set(cp.installed_solvers())
            if requested == "auto":
                # CLARABEL is the validated paper-default.  Commercial conic
                # solvers remain optional alternatives/cross-checks.
                candidates = ["CLARABEL", "MOSEK", "CPLEX"]
            else:
                candidates = [self._CONIC_BACKENDS[requested]]
            preferred = next((name for name in candidates if name in installed), None)
            if preferred is not None:
                self._cvxpy = _CvxpyJointSolver(
                    preferred, cfg.p_res_w, verbose=cfg.solver_verbose
                )
                self.backend_name = f"CVXPY-{preferred}-SCALED-PHYSICAL-CHECKED"
                return
            if requested != "auto":
                raise RuntimeError(
                    f"Requested solver {candidates[0]} is not installed in CVXPY; "
                    f"installed={sorted(installed)}"
                )

        if requested in {"auto", "ipopt"}:
            if not importlib.util.find_spec("casadi"):
                raise RuntimeError(
                    "No supported conic solver is installed and CasADi/IPOPT fallback "
                    "is unavailable. Install cvxpy+CLARABEL (recommended), "
                    "cvxpy+MOSEK/CPLEX, or casadi."
                )
            self._ipopt = _CasadiIpoptJointSolver(
                cfg.mt, cfg.p_res_w, cfg.solver_verbose
            )
            self._ipopt.set_noise(cfg.sigma_b2_w, cfg.sigma_s2_w)
            self.backend_name = "CasADi-IPOPT(SOC-equivalent NLP fallback)"
            return
        raise RuntimeError("Could not initialize a supported SOCP backend")

    def solve_min_power(
        self,
        h_b: np.ndarray,
        g_k: np.ndarray,
        gamma_c: float | None = None,
        gamma_s: float | None = None,
        h_perturbed: list[np.ndarray] | None = None,
        g_perturbed: list[np.ndarray] | None = None,
        gamma_c_robust: float | None = None,
        gamma_s_robust: float | None = None,
    ) -> _JointSolution:
        """Minimum-power joint beamforming at the requested SINR thresholds."""
        gc = float(self.cfg.gamma_c_base if gamma_c is None else gamma_c)
        gs = float(self.cfg.gamma_s_base if gamma_s is None else gamma_s)
        if self._cvxpy is not None:
            return self._cvxpy.solve_min_power(
                h_b, g_k, gc, gs,
                self.cfg.sigma_b2_w, self.cfg.sigma_s2_w,
                h_perturbed=h_perturbed,
                g_perturbed=g_perturbed,
                gamma_c_robust=gamma_c_robust,
                gamma_s_robust=gamma_s_robust,
            )
        assert self._ipopt is not None
        return self._ipopt.solve_min_power(
            h_b, g_k, gc, gs,
            x0=self._ipopt._last_x,
        )


class ISACSOCPTableBuilder:
    """Build the Paper-20 P1 table over N x 2(K+1) discrete ISAC actions.

    When ``cfg.sinr_margin_db > 0``, beamformers are designed for the margined
    SINR thresholds ``(1 + delta_buf) * gamma_base`` with automatic power-budget
    binary-search fallback toward zero margin if the margined power exceeds
    ``P_res``.  Crucially, schedulable capacity ``C_{n,alpha}`` and nominal
    sensing bits ``s_{k,n,alpha}`` are always evaluated at the base thresholds
    ``(gamma_c_base, gamma_s_base)`` so the SINR headroom is preserved for P2
    trajectory maneuvering.
    """

    def __init__(self, cfg: ISACConfig, slot_duration_s: float,
                 backend: str = "auto"):
        self.cfg = cfg
        self.slot_duration_s = float(slot_duration_s)
        self.joint_solver = JointBeamformingSOCP(cfg, backend=backend)
        self.backend_name = self.joint_solver.backend_name

    def _quiet_entry(self, n_targets: int) -> SocpEntry:
        return SocpEntry(True, 0.0, 0.0,
                         np.zeros(n_targets), None, None, 0.0, 0.0,
                         "STATIC_SILENT", False, 0)

    def _single_stream_entry(
        self, channels: ISACChannels, communication_active: bool,
        target_one_based: int,
    ) -> SocpEntry:
        """Exact minimum-power single-stream response with SINR design margin & power fallback."""
        cfg = self.cfg
        if communication_active:
            v = np.asarray(channels.h_b, dtype=np.complex128)
            gamma_base = cfg.gamma_c_base
            noise2 = cfg.sigma_b2_w
        else:
            v = np.asarray(channels.g_targets[target_one_based - 1], dtype=np.complex128)
            gamma_base = cfg.gamma_s_base
            noise2 = cfg.sigma_s2_w
        norm2 = float(np.vdot(v, v).real)
        if norm2 <= 0.0:
            return SocpEntry(False, 0.0, 0.0,
                             np.zeros(len(channels.g_targets)), None, None, 0.0, 0.0,
                             "ANALYTIC_ZERO_CHANNEL", communication_active,
                             target_one_based)
        base_power = gamma_base * noise2 / norm2
        if base_power > cfg.p_res_w * (1.0 + 2e-6):
            return SocpEntry(False, 0.0, 0.0,
                             np.zeros(len(channels.g_targets)), None, None, 0.0, 0.0,
                             "ANALYTIC_INFEASIBLE_BASE_QOS", communication_active,
                             target_one_based)
        margin_target = cfg.sinr_margin_factor
        target_power = margin_target * base_power
        if target_power <= cfg.p_res_w * (1.0 + 2e-6):
            margin_eff = margin_target
            status = (
                "ANALYTIC_SINGLE_STREAM_BASE_QOS"
                if margin_target <= 1.0 + 1e-12
                else "ANALYTIC_SINGLE_STREAM_MARGINED"
            )
        else:
            # Exact analytical maximum feasible margin within P_res.
            margin_eff = max(1.0, min(margin_target, cfg.p_res_w / base_power))
            status = "ANALYTIC_SINGLE_STREAM_MARGIN_FALLBACK"

        gamma_design = margin_eff * gamma_base
        amp = np.sqrt(gamma_design * noise2) / norm2
        w = amp * v
        ptx = float(np.vdot(w, w).real)
        if communication_active:
            wc, ws = w, None
            gc = comm_sinr(channels.h_b, wc, ws, cfg.sigma_b2_w)
            gs = 0.0
        else:
            wc, ws = None, w
            gc = 0.0
            gs = sensing_sinr(
                channels.g_targets[target_one_based - 1], ws, None,
                cfg.sigma_s2_w, False,
            )
        # Paper 20 Section 3.2 & Appendix A.1: schedulable service rates use
        # base QoS thresholds so SINR margin is not consumed by extra offloading.
        capacity, sensing = action_services_bits(
            communication_active, target_one_based if not communication_active else 0,
            cfg.gamma_c_base if communication_active else 0.0,
            cfg.gamma_s_base if not communication_active else 0.0,
            cfg, self.slot_duration_s, len(channels.g_targets),
        )
        return SocpEntry(True, ptx, capacity, sensing, wc, ws, gc, gs,
                         status, communication_active, target_one_based)

    def _perturbed_channels(
        self, channels: ISACChannels, target_one_based: int, angle_deg: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build 4 angle-perturbed BS and target channels around the nominal body-frame LOS."""
        if angle_deg <= 1e-9:
            return [], []
        cfg = self.cfg
        da = float(np.deg2rad(angle_deg))
        h_pert: list[np.ndarray] = []
        g_pert: list[np.ndarray] = []

        el_b = channels.bs_geometry.elevation_rad
        az_b = channels.bs_geometry.azimuth_rad
        amp_b = float(np.sqrt(channels.beta_b))
        for d_el, d_az in ((da, 0.0), (-da, 0.0), (0.0, da), (0.0, -da)):
            el_p = float(np.clip(el_b + d_el, -0.5 * np.pi + 1e-6, 0.5 * np.pi - 1e-6))
            az_p = float(az_b + d_az)
            a_p = upa_steering_vector(el_p, az_p, cfg.mt_x, cfg.mt_y, cfg.dx_m, cfg.dy_m, cfg.wavelength_m)
            h_pert.append(amp_b * a_p)

        k_idx = target_one_based - 1
        tg = channels.target_geometry[k_idx]
        el_k = tg.elevation_rad
        az_k = tg.azimuth_rad
        amp_k = float(np.sqrt(channels.eta_targets[k_idx] * cfg.mr))
        for d_el, d_az in ((da, 0.0), (-da, 0.0), (0.0, da), (0.0, -da)):
            el_p = float(np.clip(el_k + d_el, -0.5 * np.pi + 1e-6, 0.5 * np.pi - 1e-6))
            az_p = float(az_k + d_az)
            a_p = upa_steering_vector(el_p, az_p, cfg.mt_x, cfg.mt_y, cfg.dx_m, cfg.dy_m, cfg.wavelength_m)
            g_pert.append(amp_k * a_p)

        return h_pert, g_pert

    def _try_joint_at_margin(
        self,
        channels: ISACChannels,
        target_one_based: int,
        margin_factor: float,
        robust_angle_deg: float = 0.0,
    ) -> tuple[bool, float, np.ndarray | None, np.ndarray | None, float, float, str]:
        cfg = self.cfg
        g = channels.g_targets[target_one_based - 1]
        gc_req = float(margin_factor * cfg.gamma_c_base)
        gs_req = float(margin_factor * cfg.gamma_s_base)
        h_pert, g_pert = self._perturbed_channels(channels, target_one_based, robust_angle_deg)
        sol = self.joint_solver.solve_min_power(
            channels.h_b, g, gc_req, gs_req,
            h_perturbed=h_pert if h_pert else None,
            g_perturbed=g_pert if g_pert else None,
            gamma_c_robust=cfg.gamma_c_base,
            gamma_s_robust=cfg.gamma_s_base,
        )
        if not sol.feasible or sol.w_c is None or sol.w_s is None:
            return False, float("inf"), None, None, 0.0, 0.0, f"JOINT_NUMERICAL_OR_CONIC_FAILURE:{sol.status}"
        wc, ws = sol.w_c, sol.w_s
        ptx = float(np.vdot(wc, wc).real + np.vdot(ws, ws).real)
        gc = comm_sinr(channels.h_b, wc, ws, cfg.sigma_b2_w)
        gs = sensing_sinr(g, ws, wc, cfg.sigma_s2_w, True)
        qos_ok = (
            gc >= gc_req * (1.0 - 2e-6)
            and gs >= gs_req * (1.0 - 2e-6)
        )
        if not qos_ok:
            return False, ptx, None, None, gc, gs, f"JOINT_PHYSICAL_POSTCHECK_FAILED:{sol.status}"
        if ptx > cfg.p_res_w * (1.0 + 2e-6):
            return False, ptx, None, None, gc, gs, f"PHYSICALLY_INFEASIBLE_MARGIN:{sol.status}"
        suffix = f":BROAD_NULL_{robust_angle_deg:.2f}deg" if robust_angle_deg > 1e-9 else ""
        return True, ptx, wc, ws, gc, gs, f"{self.backend_name}:{sol.status}{suffix}"

    def _joint_entry(self, channels: ISACChannels, target_one_based: int) -> SocpEntry:
        """Solve joint comm+sensing SOCP with optional broad-null angle robustness, SINR margin, and power fallback."""
        cfg = self.cfg
        K = len(channels.g_targets)
        margin_target = cfg.sinr_margin_factor
        angle_target = max(0.0, float(cfg.robust_angle_deg))

        ok, ptx, wc, ws, gc, gs, status = self._try_joint_at_margin(
            channels, target_one_based, margin_target, angle_target
        )
        if not ok and (margin_target > 1.0 + 1e-12 or angle_target > 1e-9):
            # Step 1: If broad-null is requested, first try keeping broad-null at base QoS (margin=1.0).
            if angle_target > 1e-9 and margin_target > 1.0 + 1e-12:
                ok_r0, ptx_r0, wc_r0, ws_r0, gc_r0, gs_r0, status_r0 = self._try_joint_at_margin(
                    channels, target_one_based, 1.0, angle_target
                )
                if ok_r0:
                    best = (ptx_r0, wc_r0, ws_r0, gc_r0, gs_r0, status_r0)
                    lo, hi = 1.0, margin_target
                    for _ in range(10):
                        if hi - lo <= 1e-3 * margin_target or (cfg.p_res_w - best[0]) <= 1e-4 * cfg.p_res_w:
                            break
                        mid = 0.5 * (lo + hi)
                        ok_m, ptx_m, wc_m, ws_m, gc_m, gs_m, status_m = self._try_joint_at_margin(
                            channels, target_one_based, mid, angle_target
                        )
                        if ok_m:
                            lo = mid
                            best = (ptx_m, wc_m, ws_m, gc_m, gs_m, status_m)
                        else:
                            hi = mid
                    ptx, wc, ws, gc, gs, status = best
                    status = f"{status}:MARGIN_FALLBACK"
                    ok = True

            # Step 2: If still not feasible, verify zero-margin zero-angle base QoS first.
            if not ok:
                ok0, ptx0, wc0, ws0, gc0, gs0, status0 = self._try_joint_at_margin(
                    channels, target_one_based, 1.0, 0.0
                )
                if not ok0:
                    fail_status = status0.replace("PHYSICALLY_INFEASIBLE_MARGIN", "PHYSICALLY_INFEASIBLE_BASE_QOS")
                    return SocpEntry(False, 0.0, 0.0, np.zeros(K), None, None, 0.0, 0.0,
                                     fail_status, True, target_one_based)
                best = (ptx0, wc0, ws0, gc0, gs0, status0)
                if angle_target > 1e-9:
                    # Binary-search largest feasible broad-null angle at base QoS.
                    lo_a, hi_a = 0.0, angle_target
                    for _ in range(8):
                        if hi_a - lo_a <= 0.05 or (cfg.p_res_w - best[0]) <= 1e-4 * cfg.p_res_w:
                            break
                        mid_a = 0.5 * (lo_a + hi_a)
                        ok_a, ptx_a, wc_a, ws_a, gc_a, gs_a, status_a = self._try_joint_at_margin(
                            channels, target_one_based, 1.0, mid_a
                        )
                        if ok_a:
                            lo_a = mid_a
                            best = (ptx_a, wc_a, ws_a, gc_a, gs_a, status_a)
                        else:
                            hi_a = mid_a
                    ptx, wc, ws, gc, gs, status = best
                    status = f"{status}:ANGLE_FALLBACK"
                    ok = True
                else:
                    lo, hi = 1.0, margin_target
                    for _ in range(12):
                        if hi - lo <= 1e-3 * margin_target or (cfg.p_res_w - best[0]) <= 1e-4 * cfg.p_res_w:
                            break
                        mid = 0.5 * (lo + hi)
                        ok_m, ptx_m, wc_m, ws_m, gc_m, gs_m, status_m = self._try_joint_at_margin(
                            channels, target_one_based, mid, 0.0
                        )
                        if ok_m:
                            lo = mid
                            best = (ptx_m, wc_m, ws_m, gc_m, gs_m, status_m)
                        else:
                            hi = mid
                    ptx, wc, ws, gc, gs, status = best
                    status = f"{status}:MARGIN_FALLBACK"
                    ok = True

        if not ok:
            fail_status = status.replace("PHYSICALLY_INFEASIBLE_MARGIN", "PHYSICALLY_INFEASIBLE_BASE_QOS")
            return SocpEntry(False, 0.0, 0.0, np.zeros(K), None, None, 0.0, 0.0,
                             fail_status, True, target_one_based)

        assert wc is not None and ws is not None
        # Paper 20 Section 3.2 & Appendix A.1: schedulable service rates use
        # base QoS thresholds so SINR margin is preserved for P2.
        capacity, sensing = action_services_bits(
            True, target_one_based, cfg.gamma_c_base, cfg.gamma_s_base, cfg,
            self.slot_duration_s, K,
        )
        return SocpEntry(
            True, ptx, capacity, sensing, wc, ws, gc, gs,
            status, True, target_one_based,
        )

    def solve_action(self, channels: ISACChannels, communication_active: bool,
                     sensing_target_one_based: int) -> SocpEntry:
        k = int(sensing_target_one_based)
        K = len(channels.g_targets)
        if k < 0 or k > K:
            raise ValueError(f"sensing target must be in 0..{K}")
        if not communication_active and k == 0:
            return self._quiet_entry(K)
        if communication_active and k == 0:
            return self._single_stream_entry(channels, True, 0)
        if not communication_active:
            return self._single_stream_entry(channels, False, k)
        return self._joint_entry(channels, k)

    def solve_slot(self, channels: ISACChannels) -> dict[tuple[int, int], SocpEntry]:
        """Return all 2(K+1) actions keyed by (c, kappa), c in {0,1}."""
        K = len(channels.g_targets)
        table: dict[tuple[int, int], SocpEntry] = {}
        for c in (0, 1):
            for kappa in range(K + 1):
                table[(c, kappa)] = self.solve_action(channels, bool(c), kappa)
        return table
