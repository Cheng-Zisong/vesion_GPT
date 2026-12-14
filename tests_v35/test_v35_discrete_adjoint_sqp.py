"""Unit, local-FD, adjoint-vs-forward, causality, and integration tests for V35
(Control Parameterization + Exact Penalty + Discrete Adjoint + SQP)."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

V35_ROOT = Path(__file__).resolve().parents[1]
P1_ROOT = V35_ROOT / "P1"
P2_ROOT = V35_ROOT / "P2"

for p in (V35_ROOT, P1_ROOT, P2_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _make_short_horizon_problem(tmp_path: Path, M: int = 8):
    """Build a self-contained M-second 13D BEMT + Fixed-Beam ISAC test problem."""
    from dataclasses import replace
    from isac.channel import build_isac_channels
    from isac.config import ISACConfig
    from isac.socp import ISACSOCPTableBuilder
    from p2.flight import Integrator
    from p2.fixed_beam import FixedBeamISAC, FixedP1WithBeams

    cfg = json.loads((P2_ROOT / "config" / "p2_180.json").read_text(encoding="utf-8"))
    cfg["scenario"]["T"] = float(M)
    cfg["scenario"]["delta"] = 1.0
    cfg["scenario"]["N"] = M
    cfg["scenario"]["q0"] = [50.0, 50.0, 80.0]
    cfg["scenario"]["qe"] = [50.0, 50.0, 80.0]
    cfg["p2"]["M"] = M
    cfg["p2"]["dt_control"] = 1.0
    cfg["p2"]["dt_integrate"] = 0.05

    integ = Integrator(cfg)
    w_h = float(integ.flight.bemt.omega_hover)
    u1_h = 4.0 * (w_h ** 2)
    U_hover = np.zeros((M, 4), dtype=float)
    U_hover[:, 0] = u1_h
    rep0 = integ.run(U_hover, with_jac=False)

    # Set qe to exact hover endpoint so U_hover is strictly original-feasible
    cfg["scenario"]["qe"] = rep0.boundary[-1, :3].tolist()
    integ = Integrator(cfg)

    p1_cfg = replace(ISACConfig.from_yaml(P1_ROOT / "config" / "baseline_k3.yaml"), sinr_margin_db=1.5)
    builder = ISACSOCPTableBuilder(p1_cfg, slot_duration_s=1.0, backend="auto")
    bs = np.asarray(cfg["scenario"]["bs"], dtype=float)
    targets = np.asarray(cfg["scenario"]["targets"], dtype=float)
    K = len(targets)
    mt = int(np.prod(cfg["isac"]["Mt_xy"]))

    w_c = np.zeros((M, mt), dtype=np.complex128)
    w_s = np.zeros((M, mt), dtype=np.complex128)
    rows = []
    for n in range(M):
        q_n = rep0.boundary[n, :3]
        ang_n = rep0.boundary[n, 6:9]
        ch = build_isac_channels(q_n, ang_n, bs, targets, p1_cfg)
        c_on = (n % 2 == 0)
        k_on = 1 if (n % 3 != 0) else 0
        e = builder.solve_action(ch, c_on, k_on)
        if not e.feasible:
            e = builder.solve_action(ch, c_on, 0)
            k_on = 0
        if not e.feasible:
            c_on, k_on = False, 0
            e = builder.solve_action(ch, False, 0)
        if e.w_c is not None:
            w_c[n] = e.w_c
        if e.w_s is not None:
            w_s[n] = e.w_s
        row = {
            "slot": n + 1,
            "time_start_s": float(n),
            "c": int(c_on),
            "kappa": int(k_on),
            "uav_cpu_target": 0,
            "bs_cpu_target": 0,
            "P_tx_W": float(e.P_tx_W),
            "C_offered_bits": float(e.C_bits),
        }
        for k in range(1, K + 1):
            row[f"sensing_{k}_bits"] = float(e.sensing_bits[k - 1])
            row[f"local_{k}_bits"] = 0.0
            row[f"offload_{k}_bits"] = float(e.C_bits * 0.5) if (c_on and k == 1) else 0.0
            row[f"bs_{k}_bits"] = 0.0
        rows.append(row)

    plan_csv = tmp_path / "p1_plan_best.csv"
    plan_npz = tmp_path / "p1_plan_best.npz"
    pd.DataFrame(rows).to_csv(plan_csv, index=False)
    np.savez_compressed(plan_npz, w_c=w_c, w_s=w_s)
    plan = FixedP1WithBeams(plan_csv, cfg, beams_npz=plan_npz)
    isac = FixedBeamISAC(cfg, plan)
    return cfg, integ, plan, isac, U_hover, plan_csv, plan_npz


def test_sparse_sqp_slot_start_cache_and_audit(tmp_path):
    from p2.sparse_sqp import SparseSQP
    from p2.exact_penalty_sqp import u_to_r
    cfg, _, _, _, U, plan, beams = _make_short_horizon_problem(tmp_path, M=6)
    solver = SparseSQP(cfg, plan, beams_npz=beams)
    np.testing.assert_array_equal(solver.nodes, np.arange(6))
    y = np.r_[u_to_r(U, solver.ev.omega_max).ravel(), 0.03]
    q0, _, _ = solver.ev.evaluate(y, 10., need_grad=False)
    q1, g, info = solver.ev.evaluate(y, 10., need_grad=True)
    assert q0 == pytest.approx(q1)
    assert g[-1] > 0. and np.linalg.norm(g[:-1]) > 0.
    assert info['fb'].grad_z_c is not None
    _, result, rep = solver.run(U, max_outer_iters=1, sqp_max_iter=2)
    assert result['accepted'] > 0
    assert result['refined']['feasible'] and result['final']['feasible']
    assert rep.Eprop <= result['baseline']['E_prop_J']
    assert np.linalg.norm(rep.boundary[-1,3:6]) <= cfg['flight']['terminal_speed_max']


def test_grid_sqp_clock_and_endpoint_repair(tmp_path):
    import scipy.sparse as sp
    from p2.sparse_sqp_v2 import GridSQP
    cfg, _, _, _, u, plan, beams = _make_short_horizon_problem(tmp_path, M=6)
    solver = GridSQP(cfg, plan, beams_npz=beams)
    grids = solver._grids()
    assert [g.dt for g in grids] == [.05, .025, .0125, .00625, .003125]
    assert cfg["p2"]["dt_integrate"] == .05
    perturbed = u.copy()
    perturbed[-2:,0] *= 1.005
    rows = solver._sweep(perturbed,grids[:3])
    n = solver.M*16+1
    metric,grad,mat = solver._metric(np.ones(n), np.zeros(n), sp.eye(n),
                                     {"rep":rows[0][0]})
    assert mat.shape == (n,n+5) and np.all(grad[n:] == 0.)
    full = metric.toarray()
    np.linalg.cholesky(full+np.triu(full,1).T)
    assert np.linalg.norm(full[:n,n:]) > 0.
    w,K = solver._correction(rows)
    corrected = solver._repair_step(rows[0][0],w,K,1.)
    for grid in grids:
        assert grid.run(corrected).stats["terminal_pos_error"] < .1*grid.run(perturbed).stats["terminal_pos_error"]
    controls,result,rep = solver.run(u,max_outer_iters=1,sqp_max_iter=2)
    assert result["solver"] == "SPARSE_SQP_V2"
    assert len(result["grid_checks"]) == 5
    assert all(check["feasible"] for check in result["grid_checks"].values())
    assert rep.Eprop <= result["baseline"]["E_prop_J"]
    np.testing.assert_allclose(rep.boundary,solver.integ.run(controls).boundary)


def test_rotor_speed_squared_bijection_and_gradient():
    from p2.exact_penalty_sqp import grad_rho_to_grad_r, grad_u_to_grad_r, r_to_u, u_to_r

    rng = np.random.default_rng(42)
    M = 12
    omega_max = 640.0
    R = rng.uniform(0.1, 0.9, size=(M, 4))
    U = r_to_u(R, omega_max)
    R_back = u_to_r(U, omega_max)
    assert np.allclose(R, R_back, rtol=1e-12, atol=1e-12)

    W = rng.normal(size=(M, 4))
    grad_r_from_u = grad_u_to_grad_r(W, omega_max)
    grad_r_from_rho = grad_rho_to_grad_r(W.T.ravel(), M, omega_max)
    assert np.allclose(grad_r_from_u, grad_r_from_rho, rtol=1e-13, atol=1e-13)

    dR = rng.normal(size=(M, 4))
    eps = 1e-6
    f_plus = float(np.sum(W * r_to_u(R + eps * dR, omega_max)))
    f_minus = float(np.sum(W * r_to_u(R - eps * dR, omega_max)))
    fd = (f_plus - f_minus) / (2.0 * eps)
    ana = float(np.dot(grad_r_from_u, dR.ravel()))
    assert abs(ana - fd) / max(abs(fd), 1e-12) < 1e-9


def test_local_rk4_segment_jacobians_and_safety_gradients_fd(tmp_path: Path):
    """Verify segment-level Psi_m, Upsilon_m, cx_m, cu_m against central FD on a 1-segment horizon."""
    from p2.flight import Integrator

    cfg, _, _, _, U_hover, _, _ = _make_short_horizon_problem(tmp_path, M=1)
    # Trigger active safety penalty inside the single segment
    cfg["flight"]["Hmin"] = 80.5
    integ = Integrator(cfg)

    U_test = U_hover.copy()
    U_test[0, 0] *= 0.99
    U_test[0, 1] = 200.0
    U_test[0, 2] = -150.0
    eta_p = 0.002

    rep, gf0, _, seg = integ.run_with_safety_penalty_adjoint(U_test, eta_p=eta_p, with_jac=True, H_ref=80.5)
    assert seg is not None and gf0 > 0.0
    Psi0 = seg.Psi[0]
    Ups0 = seg.Upsilon[0]
    cu0 = seg.cu[0]

    # Check Upsilon_0 and cu_0 along a random control direction
    rng = np.random.default_rng(123)
    du = rng.normal(size=(1, 4))
    du /= np.linalg.norm(du)
    h_u = 1e-2  # u is O(1e5)
    rep_p, gfp, _, _ = integ.run_with_safety_penalty_adjoint(U_test + h_u * du, eta_p=eta_p, with_jac=False, H_ref=80.5)
    rep_m, gfm, _, _ = integ.run_with_safety_penalty_adjoint(U_test - h_u * du, eta_p=eta_p, with_jac=False, H_ref=80.5)
    fd_x = (rep_p.boundary[1] - rep_m.boundary[1]) / (2.0 * h_u)
    ana_x = Ups0 @ du[0]
    assert np.linalg.norm(ana_x - fd_x) / max(np.linalg.norm(fd_x), 1e-12) < 1e-6

    fd_gf = (gfp - gfm) / (2.0 * h_u)
    ana_gf = float(np.dot(cu0, du[0]))
    assert abs(ana_gf - fd_gf) / max(abs(fd_gf), 1e-12) < 1e-6

    # Verify Psi0 is non-degenerate and matches pure-Python fallback
    old_flag = integ._can_use_numba
    integ._can_use_numba = lambda: False
    rep_py, gf_py, _, seg_py = integ.run_with_safety_penalty_adjoint(U_test, eta_p=eta_p, with_jac=True, H_ref=80.5)
    integ._can_use_numba = old_flag
    assert seg_py is not None
    assert abs(gf_py - gf0) < 1e-13
    assert np.allclose(seg_py.Psi, seg.Psi, rtol=1e-12, atol=1e-12)
    assert np.allclose(seg_py.Upsilon, seg.Upsilon, rtol=1e-12, atol=1e-12)
    assert np.allclose(seg_py.cx, seg.cx, rtol=1e-12, atol=1e-12)
    assert np.allclose(seg_py.cu, seg.cu, rtol=1e-12, atol=1e-12)


def test_discrete_adjoint_matches_forward_sensitivity_exact(tmp_path: Path):
    """Adjoint and forward sensitivity gradients must match to machine precision (<1e-11)
    when Gamma_d, Gamma_f, terminal position, terminal velocity, and total energy are ALL active.
    """
    from p2.exact_penalty_sqp import ExactPenaltyEvaluator, PenaltyParams, u_to_r

    cfg, integ, _, isac, U_hover, _, _ = _make_short_horizon_problem(tmp_path, M=8)
    cfg["flight"]["Hmin"] = 80.5
    cfg["scenario"]["Emax"] = 100.0  # force r_E > 0 simultaneously!
    isac.gamma_c_req[isac.plan.delta_c] *= 1.8
    isac.gamma_s_req[isac.plan.delta_s] *= 1.8
    M = int(cfg["p2"]["M"])
    omega_max = float(cfg["flight"]["omega_max"])

    rng = np.random.default_rng(7)
    r_base = u_to_r(U_hover, omega_max)
    r_test = np.clip(r_base - 0.004 + rng.uniform(-1e-4, 1e-4, size=(M, 4)), 0.05, 0.95)
    y_test = np.concatenate([r_test.ravel(), [0.08]])
    params = PenaltyParams.from_cfg(cfg)

    ev_adj = ExactPenaltyEvaluator(cfg, integ, isac, params, grad_mode="adjoint")
    ev_fwd = ExactPenaltyEvaluator(cfg, integ, isac, params, grad_mode="forward")

    Q_adj, g_adj, info_adj = ev_adj.evaluate(y_test, 25.0, need_grad=True)
    Q_fwd, g_fwd, info_fwd = ev_fwd.evaluate(y_test, 25.0, need_grad=True)

    assert not info_adj["bemt_failed"] and not info_fwd["bemt_failed"]
    assert info_adj["Gamma_d"] > 0.0 and info_adj["Gamma_f"] > 0.0 and info_adj["Omega"] > 0.0
    assert abs(Q_adj - Q_fwd) <= 1e-12 * max(abs(Q_fwd), 1.0)
    rel_err = float(np.linalg.norm(g_adj - g_fwd) / max(np.linalg.norm(g_fwd), 1e-12))
    assert rel_err < 1e-11, f"Adjoint vs Forward gradient mismatch: rel_err={rel_err:.3e}"


def test_discrete_adjoint_full_gradient_central_fd_sweep(tmp_path: Path):
    """Verify ExactPenaltyEvaluator (adjoint mode) against central FD across multiple step sizes."""
    from p2.exact_penalty_sqp import ExactPenaltyEvaluator, PenaltyParams, u_to_r

    cfg, integ, _, isac, U_hover, _, _ = _make_short_horizon_problem(tmp_path, M=8)
    cfg["flight"]["Hmin"] = 80.5
    isac.gamma_c_req[isac.plan.delta_c] *= 1.8
    isac.gamma_s_req[isac.plan.delta_s] *= 1.8
    M = int(cfg["p2"]["M"])
    omega_max = float(cfg["flight"]["omega_max"])

    rng = np.random.default_rng(11)
    r_base = u_to_r(U_hover, omega_max)
    r_test = np.clip(r_base - 0.004 + rng.uniform(-1e-4, 1e-4, size=(M, 4)), 0.05, 0.95)
    y_test = np.concatenate([r_test.ravel(), [0.08]])
    params = PenaltyParams.from_cfg(cfg)
    ev = ExactPenaltyEvaluator(cfg, integ, isac, params, grad_mode="adjoint")

    mu_p = 25.0
    _, grad0, info0 = ev.evaluate(y_test, mu_p, need_grad=True)
    assert info0["Gamma_d"] > 0.0 and info0["Gamma_f"] > 0.0 and info0["Omega"] > 0.0

    # Auxiliary variable zeta central FD
    hz = 1e-6
    yp = y_test.copy(); yp[-1] += hz
    ym = y_test.copy(); ym[-1] -= hz
    Qp, _, _ = ev.evaluate(yp, mu_p, need_grad=False)
    Qm, _, _ = ev.evaluate(ym, mu_p, need_grad=False)
    fd_zeta = (Qp - Qm) / (2.0 * hz)
    rel_zeta = abs(grad0[-1] - fd_zeta) / max(abs(fd_zeta), abs(grad0[-1]), 1e-12)
    assert rel_zeta < 1e-5

    # Control directional derivatives across step sweep
    d = np.zeros_like(y_test)
    d[: 4 * M] = rng.normal(size=4 * M)
    d /= np.linalg.norm(d)
    ana_dir = float(np.dot(grad0, d))
    best_rel = float("inf")
    for h in (1e-5, 1e-6, 1e-7):
        Qp, _, _ = ev.evaluate(y_test + h * d, mu_p, need_grad=False)
        Qm, _, _ = ev.evaluate(y_test - h * d, mu_p, need_grad=False)
        fd_dir = (Qp - Qm) / (2.0 * h)
        rel = abs(ana_dir - fd_dir) / max(abs(fd_dir), abs(ana_dir), 1e-12)
        best_rel = min(best_rel, rel)
    assert best_rel < 1e-5, f"Directional FD mismatch: best_rel={best_rel:.3e}"


def test_discrete_adjoint_causality_and_terminal_no_double_count(tmp_path: Path):
    """Verify causality (single node k0 -> zero grad for m >= k0), pure terminal energy,
    and pure last-node b[M] without omission or double counting."""
    from p2.exact_penalty_sqp import discrete_adjoint_sweep

    cfg, integ, _, _, U_hover, _, _ = _make_short_horizon_problem(tmp_path, M=8)
    M = int(cfg["p2"]["M"])
    rng = np.random.default_rng(99)
    U_test = U_hover.copy()
    U_test[:, 0] *= 0.995
    U_test[:, 1] += rng.uniform(-50.0, 50.0, size=M)

    rep_adj, _, _, seg = integ.run_with_safety_penalty_adjoint(U_test, eta_p=0.0, with_jac=True)
    rep_fwd, _, _, _ = integ.run_with_safety_penalty(U_test, eta_p=0.0, with_jac=True)
    assert seg is not None and rep_fwd.terminal_J is not None

    # 1. Causality: activate ONLY node k0 = 4 (0-indexed boundary[4], affected by segments 0..3 only)
    k0 = 4
    b_only = np.zeros((M + 1, 13), dtype=float)
    b_only[k0] = rng.normal(size=13)
    grad_U_k0 = discrete_adjoint_sweep(seg, np.zeros(13), b_only, a_weight=0.0)
    assert np.all(grad_U_k0[k0:] == 0.0), "Future controls m >= k0 must have strictly zero gradient"
    assert np.linalg.norm(grad_U_k0[:k0]) > 0.0, "Earlier controls m < k0 must have nonzero gradient"

    # 2. Pure terminal energy: grad_Phi_T = e_13 / Emax matches S[12, :] / Emax
    Emax = float(cfg["scenario"]["Emax"])
    e13 = np.zeros(13); e13[12] = 1.0 / Emax
    grad_U_E = discrete_adjoint_sweep(seg, e13, np.zeros((M + 1, 13)), a_weight=0.0)
    grad_U_E_fwd = (rep_fwd.terminal_J[12, :] / Emax).reshape(4, M).T
    assert np.allclose(grad_U_E, grad_U_E_fwd, rtol=1e-12, atol=1e-12)

    # 3. Pure last-node b[M]: matches S_M^T b[M] exactly once (no omission or double counting)
    b_last = np.zeros((M + 1, 13), dtype=float)
    b_last[M] = rng.normal(size=13)
    grad_U_last = discrete_adjoint_sweep(seg, np.zeros(13), b_last, a_weight=0.0)
    grad_U_last_fwd = (rep_fwd.terminal_J.T @ b_last[M]).reshape(4, M).T
    assert np.allclose(grad_U_last, grad_U_last_fwd, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("explicit_term", [True, False])
def test_p2_exact_penalty_sqp_adjoint_vs_forward_end_to_end(tmp_path: Path, explicit_term: bool):
    """Run P2ExactPenaltySQP end-to-end with both adjoint and forward modes and verify identical results."""
    from p2.exact_penalty_sqp import P2ExactPenaltySQP, validate_original

    cfg, integ, _, isac, U_hover, plan_csv, plan_npz = _make_short_horizon_problem(tmp_path, M=6)
    cfg["p2"]["exact_penalty_sqp"]["O_max"] = 2
    cfg["p2"]["exact_penalty_sqp"]["sqp_max_iter"] = 20
    cfg["p2"]["exact_penalty_sqp"]["explicit_terminal_constraints"] = explicit_term

    solver_adj = P2ExactPenaltySQP(cfg, plan_csv, beams_npz=plan_npz, grad_mode="adjoint")
    U_adj, res_adj, rep_adj = solver_adj.run(U_hover)

    solver_fwd = P2ExactPenaltySQP(cfg, plan_csv, beams_npz=plan_npz, grad_mode="forward")
    U_fwd, res_fwd, _ = solver_fwd.run(U_hover)

    assert res_adj["final"]["feasible"] is True
    assert res_adj["status"] in {"CONVERGED_IMPROVED", "NO_IMPROVEMENT_FEASIBLE"}
    assert res_adj["algorithm"]["grad_mode"] == "adjoint"
    assert res_adj["final"]["E_prop_J"] <= res_adj["baseline"]["E_prop_J"] + 1e-9
    assert abs(res_adj["final"]["E_prop_J"] - res_fwd["final"]["E_prop_J"]) < 1e-6
    assert np.allclose(U_adj, U_fwd, rtol=1e-6, atol=1e-6)

    aud, _, _ = validate_original(U_adj, integ, isac, cfg, solver_adj.params, rep=rep_adj)
    assert aud["feasible"] is True and aud["sinr_ok"] is True


def test_continuous_adjoint_python_matches_numba_and_causality(tmp_path: Path):
    """Verify continuous adjoint Python fallback vs Numba, causality, and single-node SINR jump."""
    from p2.exact_penalty_sqp import build_terminal_adjoint_matrix

    cfg, integ, _, _, U_hover, _, _ = _make_short_horizon_problem(tmp_path, M=8)
    cfg["flight"]["Hmin"] = 80.5  # trigger safety penalty
    from p2.flight import Integrator
    integ = Integrator(cfg)

    M = int(cfg["p2"]["M"])
    rng = np.random.default_rng(2026)
    U_test = U_hover.copy()
    U_test[:, 0] *= 0.992
    U_test[:, 1] += rng.uniform(-120.0, 120.0, size=M)
    U_test[:, 2] += rng.uniform(-120.0, 120.0, size=M)
    eta_p = 0.002

    rep_nb, gf_nb, ar_nb = integ.run_forward_cont(U_test, eta_p=eta_p, H_ref=80.5)
    fine_nb = rep_nb.fine
    grad_phi = rng.normal(size=13)
    b_nodes = rng.normal(size=(M + 1, 13))
    Lam_T = build_terminal_adjoint_matrix(1.0, rep_nb.boundary[-1, 3:6], float(cfg["flight"]["terminal_speed_max"]))
    gU_nb, Jterm_nb = integ.run_backward_cont_adjoint(
        U_test, fine_nb, grad_phi, b_nodes,
        eta_p=eta_p, H_ref=80.5, a_weight=1.0, term_Lam_T=Lam_T,
    )

    old_flag = integ._can_use_numba
    integ._can_use_numba = lambda: False
    try:
        rep_py, gf_py, ar_py = integ.run_forward_cont(U_test, eta_p=eta_p, H_ref=80.5)
        fine_py = rep_py.fine
        gU_py, Jterm_py = integ.run_backward_cont_adjoint(
            U_test, fine_py, grad_phi, b_nodes,
            eta_p=eta_p, H_ref=80.5, a_weight=1.0, term_Lam_T=Lam_T,
        )
    finally:
        integ._can_use_numba = old_flag

    assert Jterm_nb is not None and Jterm_py is not None
    assert abs(gf_nb - gf_py) < 1e-13
    assert abs(ar_nb - ar_py) < 1e-13
    assert np.allclose(rep_nb.boundary, rep_py.boundary, rtol=1e-10, atol=1e-10)
    assert np.allclose(fine_nb, fine_py, rtol=1e-10, atol=1e-10)
    assert np.allclose(gU_nb, gU_py, rtol=1e-10, atol=1e-10)
    assert np.allclose(Jterm_nb, Jterm_py, rtol=1e-10, atol=1e-10)

    # Single-node SINR jump causality: activate ONLY node k0 = 4 (affected by segments 0..3 only)
    k0 = 4
    b_only = np.zeros((M + 1, 13), dtype=float)
    b_only[k0] = rng.normal(size=13)
    gU_k0, _ = integ.run_backward_cont_adjoint(
        U_test, fine_nb, np.zeros(13), b_only,
        eta_p=0.0, a_weight=0.0, term_Lam_T=None,
    )
    assert np.all(gU_k0[k0:] == 0.0), "Future controls m >= k0 must have strictly zero gradient"
    assert np.linalg.norm(gU_k0[:k0]) > 0.0, "Earlier controls m < k0 must have nonzero gradient"


def test_continuous_adjoint_step_convergence_smooth_and_kinked(tmp_path: Path):
    """Verify O(h^4)/O(h^2) step-size convergence of continuous adjoint vs discrete adjoint."""
    from p2.exact_penalty_sqp import build_terminal_adjoint_matrix, discrete_adjoint_sweep
    from p2.flight import Integrator

    cfg, integ0, _, _, U_hover, _, _ = _make_short_horizon_problem(tmp_path, M=8)
    M = int(cfg["p2"]["M"])
    rng = np.random.default_rng(77)
    U_test = U_hover.copy()
    U_test[:, 0] *= 0.992
    U_test[:, 1] += rng.uniform(-150.0, 150.0, size=M)
    U_test[:, 2] += rng.uniform(-150.0, 150.0, size=M)
    grad_phi = np.zeros(13); grad_phi[12] = 1.0 / 100.0
    b_nodes = rng.normal(size=(M + 1, 13))

    # 1. Smooth case (safety inactive) -> very small error, shrinking rapidly with dt
    errs_smooth = []
    for dt in (0.05, 0.025, 0.0125):
        c = deepcopy(cfg)
        c["flight"]["Hmin"] = 75.0
        c["p2"]["dt_integrate"] = dt
        integ = Integrator(c)
        rep_d, _, _, seg = integ.run_with_safety_penalty_adjoint(U_test, eta_p=0.002, with_jac=True, H_ref=75.0)
        g_disc = discrete_adjoint_sweep(seg, grad_phi, b_nodes, a_weight=1.0)
        rep_c, _, _ = integ.run_forward_cont(U_test, eta_p=0.002, H_ref=75.0)
        Lam_T = build_terminal_adjoint_matrix(1.0, rep_c.boundary[-1, 3:6], float(c["flight"]["terminal_speed_max"]))
        g_cont, J_cont = integ.run_backward_cont_adjoint(
            U_test, rep_c.fine, grad_phi, b_nodes,
            eta_p=0.002, H_ref=75.0, a_weight=1.0, term_Lam_T=Lam_T,
        )
        assert J_cont is not None
        errs_smooth.append(float(np.linalg.norm(g_cont - g_disc) / max(np.linalg.norm(g_disc), 1e-12)))
    assert errs_smooth[0] < 1e-8
    assert errs_smooth[1] < errs_smooth[0] * 0.25
    assert errs_smooth[2] < errs_smooth[1] * 0.25

    # 2. Kinked safety case (Hmin = 80.5 crossed mid-flight) -> O(h^2) convergence
    errs_kink = []
    for dt in (0.05, 0.025, 0.0125):
        c = deepcopy(cfg)
        c["flight"]["Hmin"] = 80.5
        c["p2"]["dt_integrate"] = dt
        integ = Integrator(c)
        _, _, _, seg = integ.run_with_safety_penalty_adjoint(U_test, eta_p=0.002, with_jac=True, H_ref=80.5)
        g_disc = discrete_adjoint_sweep(seg, grad_phi, b_nodes, a_weight=1.0)
        rep_c, _, _ = integ.run_forward_cont(U_test, eta_p=0.002, H_ref=80.5)
        g_cont, _ = integ.run_backward_cont_adjoint(
            U_test, rep_c.fine, grad_phi, b_nodes,
            eta_p=0.002, H_ref=80.5, a_weight=1.0, term_Lam_T=None,
        )
        errs_kink.append(float(np.linalg.norm(g_cont - g_disc) / max(np.linalg.norm(g_disc), 1e-12)))
    assert errs_kink[0] < 1e-5
    assert errs_kink[1] < errs_kink[0] * 0.35
    assert errs_kink[2] < errs_kink[1] * 0.35


def test_continuous_adjoint_evaluator_cross_val_and_central_fd(tmp_path: Path):
    """Verify ExactPenaltyEvaluator(grad_mode='continuous_adjoint') against adjoint/forward and central FD."""
    from p2.exact_penalty_sqp import (
        ExactPenaltyEvaluator, PenaltyParams, build_terminal_adjoint_matrix,
        r_to_u, terminal_adjoint_sweep, u_to_r,
    )

    cfg, integ, _, isac, U_hover, _, _ = _make_short_horizon_problem(tmp_path, M=8)
    cfg["flight"]["Hmin"] = 80.5
    cfg["scenario"]["Emax"] = 100.0
    isac.gamma_c_req[isac.plan.delta_c] *= 1.8
    isac.gamma_s_req[isac.plan.delta_s] *= 1.8
    M = int(cfg["p2"]["M"])
    omega_max = float(cfg["flight"]["omega_max"])

    rng = np.random.default_rng(17)
    r_base = u_to_r(U_hover, omega_max)
    r_test = np.clip(r_base - 0.004 + rng.uniform(-1e-4, 1e-4, size=(M, 4)), 0.05, 0.95)
    y_test = np.concatenate([r_test.ravel(), [0.08]])
    params = PenaltyParams.from_cfg(cfg)
    assert params.grad_mode == "continuous_adjoint"

    ev_cont = ExactPenaltyEvaluator(cfg, integ, isac, params)  # default = continuous_adjoint
    ev_adj = ExactPenaltyEvaluator(cfg, integ, isac, params, grad_mode="adjoint")

    mu_p = 25.0
    Q_cont, g_cont, info_cont = ev_cont.evaluate(y_test, mu_p, need_grad=True)
    Q_adj, g_adj, info_adj = ev_adj.evaluate(y_test, mu_p, need_grad=True)
    assert not info_cont["bemt_failed"] and not info_adj["bemt_failed"]
    assert abs(Q_cont - Q_adj) <= 1e-12 * max(abs(Q_adj), 1.0)
    rel_grad = float(np.linalg.norm(g_cont - g_adj) / max(np.linalg.norm(g_adj), 1e-12))
    assert rel_grad < 1e-6, f"Continuous vs Discrete adjoint mismatch: rel_grad={rel_grad:.3e}"

    # Verify explicit terminal 4-column Jacobian vs terminal_adjoint_sweep
    U_test = r_to_u(r_test, omega_max)
    rep_c, _, _ = integ.run_forward_cont(U_test, eta_p=0.0, H_ref=80.5)
    Lam_T = build_terminal_adjoint_matrix(params.L_ref, rep_c.boundary[-1, 3:6], float(cfg["flight"]["terminal_speed_max"]))
    _, J_cont = integ.run_backward_cont_adjoint(
        U_test, rep_c.fine, np.zeros(13), np.zeros((M + 1, 13)),
        eta_p=0.0, H_ref=80.5, a_weight=0.0, term_Lam_T=Lam_T,
    )
    _, _, _, seg = integ.run_with_safety_penalty_adjoint(U_test, eta_p=0.0, with_jac=True, H_ref=80.5)
    J_disc = terminal_adjoint_sweep(seg, params.L_ref, rep_c.boundary[-1, 3:6], float(cfg["flight"]["terminal_speed_max"]))
    assert J_cont is not None
    rel_term = float(np.linalg.norm(J_cont - J_disc) / max(np.linalg.norm(J_disc), 1e-12))
    assert rel_term < 1e-9, f"Terminal Jacobian mismatch: rel_term={rel_term:.3e}"

    # Random-direction central FD sweep
    d = np.zeros_like(y_test)
    d[: 4 * M] = rng.normal(size=4 * M)
    d /= np.linalg.norm(d)
    ana_dir = float(np.dot(g_cont, d))
    best_rel = float("inf")
    for h in (1e-5, 1e-6, 1e-7):
        Qp, _, _ = ev_cont.evaluate(y_test + h * d, mu_p, need_grad=False)
        Qm, _, _ = ev_cont.evaluate(y_test - h * d, mu_p, need_grad=False)
        fd_dir = (Qp - Qm) / (2.0 * h)
        best_rel = min(best_rel, abs(ana_dir - fd_dir) / max(abs(fd_dir), abs(ana_dir), 1e-12))
    assert best_rel < 1e-5, f"Continuous adjoint FD mismatch: best_rel={best_rel:.3e}"


@pytest.mark.parametrize("explicit_term", [True, False])
def test_p2_exact_penalty_sqp_continuous_adjoint_end_to_end(tmp_path: Path, explicit_term: bool):
    """Run P2ExactPenaltySQP end-to-end with default continuous_adjoint and match discrete adjoint."""
    from p2.exact_penalty_sqp import P2ExactPenaltySQP, validate_original

    cfg, integ, _, isac, U_hover, plan_csv, plan_npz = _make_short_horizon_problem(tmp_path, M=6)
    cfg["p2"]["exact_penalty_sqp"]["O_max"] = 2
    cfg["p2"]["exact_penalty_sqp"]["sqp_max_iter"] = 20
    cfg["p2"]["exact_penalty_sqp"]["explicit_terminal_constraints"] = explicit_term

    solver_cont = P2ExactPenaltySQP(cfg, plan_csv, beams_npz=plan_npz)  # default continuous_adjoint
    U_cont, res_cont, rep_cont = solver_cont.run(U_hover)

    solver_adj = P2ExactPenaltySQP(cfg, plan_csv, beams_npz=plan_npz, grad_mode="adjoint")
    U_adj, res_adj, _ = solver_adj.run(U_hover)

    assert res_cont["final"]["feasible"] is True
    assert res_cont["status"] in {"CONVERGED_IMPROVED", "NO_IMPROVEMENT_FEASIBLE"}
    assert res_cont["algorithm"]["grad_mode"] == "continuous_adjoint"
    assert res_cont["final"]["E_prop_J"] <= res_cont["baseline"]["E_prop_J"] + 1e-9
    assert abs(res_cont["final"]["E_prop_J"] - res_adj["final"]["E_prop_J"]) < 1e-5
    assert np.allclose(U_cont, U_adj, rtol=1e-4, atol=1e-4)

    aud, _, _ = validate_original(U_cont, integ, isac, cfg, solver_cont.params, rep=rep_cont)
    assert aud["feasible"] is True and aud["sinr_ok"] is True


def test_v35_ao_dry_run_end_to_end(tmp_path: Path):
    cmd = [
        sys.executable,
        str(V35_ROOT / "run_joint_v35.py"),
        "--dry-run",
        "--outer-iterations", "2",
        "--output-root", str(tmp_path / "dry_out"),
    ]
    res = subprocess.run(cmd, cwd=str(V35_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "--solver trust_region_sqp" in res.stdout
    assert "--sinr-margin-db" in res.stdout
    assert "--beams" in res.stdout


def test_continuous_adjoint_multi_matches_single_and_python(tmp_path: Path):
    """Verify fused multi-column continuous adjoint matches single-pass Numba & pure Python."""
    cfg, integ, _, _, U_smooth, _, _ = _make_short_horizon_problem(tmp_path, M=6)
    rep = integ.run(U_smooth, with_jac=False, guard_paths=False)
    M = len(U_smooth)
    n_cols = 8
    rng = np.random.default_rng(7)
    Lam_T_mat = np.zeros((13, n_cols), dtype=float)
    Lam_T_mat[:6, :6] = np.eye(6)
    bn_mat = np.zeros((M + 1, 13, n_cols), dtype=float)
    bn_mat[2, 2, 6] = 1.5
    bn_mat[4, 6, 7] = -0.8
    bn_mat[4, 7, 7] = 0.4
    g_xM = np.zeros(13, dtype=float)
    g_xM[12] = 1.0e-3
    bn0 = rng.normal(scale=1e-3, size=(M + 1, 13))

    g0_ref, gt_ref = integ.run_backward_cont_adjoint(
        U_smooth, rep.fine, g_xM, bn0, eta_p=0.01, H_ref=60.0, a_weight=2.0, term_Lam_T=Lam_T_mat[:, :4]
    )
    g0_nb, gcols_nb = integ.run_backward_cont_multi(
        U_smooth, rep.fine, g_xM, bn0, Lam_T_mat, bn_mat, eta_p=0.01, H_ref=60.0, a_weight=2.0
    )
    assert np.allclose(g0_nb, g0_ref, atol=1e-12, rtol=1e-12)
    assert np.allclose(gcols_nb[:, :, :4], gt_ref, atol=1e-12, rtol=1e-12)

    g_col6_ref, _ = integ.run_backward_cont_adjoint(
        U_smooth, rep.fine, np.zeros(13), bn_mat[:, :, 6], eta_p=0.0, H_ref=60.0, a_weight=0.0
    )
    assert np.allclose(gcols_nb[:, :, 6], g_col6_ref, atol=1e-12, rtol=1e-12)

    orig_use = integ._can_use_numba
    integ._can_use_numba = lambda: False
    try:
        g0_py, gcols_py = integ.run_backward_cont_multi(
            U_smooth, rep.fine, g_xM, bn0, Lam_T_mat, bn_mat, eta_p=0.01, H_ref=60.0, a_weight=2.0
        )
    finally:
        integ._can_use_numba = orig_use

    assert np.allclose(g0_nb, g0_py, atol=1e-10, rtol=1e-10)
    assert np.allclose(gcols_nb, gcols_py, atol=1e-10, rtol=1e-10)
