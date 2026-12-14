import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p2.flight import BEMTRootError, Flight, Integrator  # noqa: E402
from p2.recourse import FixedP1, ISAC  # noqa: E402


def _cfg():
    return json.loads((ROOT / "config" / "p2_360.json").read_text(encoding="utf-8"))


def _scalar_reference_outputs(bemt, w, va, derivatives=False):
    """Unaccelerated scalar grid-scan + high-precision Brentq reference."""
    grid = np.linspace(1e-8, bemt.b["vi_max"], bemt.b["scan_n"])
    R = bemt.residual(grid, w, va)
    crossings = np.flatnonzero(R[:-1] * R[1:] < 0)
    zeros = np.flatnonzero(np.abs(R) < bemt.b["root_tol"])
    count = int(len(crossings) + len(zeros))
    if count != 1:
        raise BEMTRootError(f"Expected unique positive BEMT root; found {count}")
    if len(zeros):
        vi = float(grid[zeros[0]])
    else:
        j = int(crossings[0])
        vi = float(brentq(lambda v: bemt.residual(v, w, va), grid[j], grid[j + 1], xtol=1e-13, rtol=1e-13))
    res = float(bemt.residual(vi, w, va))
    fr, qr = bemt.raw(w, va, vi)
    F, Q = bemt.kF * fr, bemt.kQ * qr
    m = bemt.motor
    I = Q / m["Ktau"] + m["I0"]
    RPM = w * 30 / np.pi
    V = RPM / m["KV"] + I * m["Rm"]
    P = V * I
    if not derivatives:
        return np.array([F, Q, P]), vi, res, None
    # 4th-order central FD (O(h^4) truncation, low cancellation) to verify exact analytical Jacobian
    hw = max(5e-3, abs(w) * 1e-4)
    hv = 2e-3
    hi = 2e-3

    def fd4(fn):
        return (-fn(2.0) + 8.0 * fn(1.0) - 8.0 * fn(-1.0) + fn(-2.0)) / 12.0

    Fw = fd4(lambda s: bemt.raw(w + s * hw, va, vi)[0]) / hw
    Qw = fd4(lambda s: bemt.raw(w + s * hw, va, vi)[1]) / hw
    Fv = fd4(lambda s: bemt.raw(w, va + s * hv, vi)[0]) / hv
    Qv = fd4(lambda s: bemt.raw(w, va + s * hv, vi)[1]) / hv
    Fi = fd4(lambda s: bemt.raw(w, va, vi + s * hi)[0]) / hi
    Qi = fd4(lambda s: bemt.raw(w, va, vi + s * hi)[1]) / hi
    ss = np.sign(va + vi)
    Ri = Fi - 2 * bemt.rho * bemt.area * (abs(va + vi) + vi * ss)
    viw = -Fw / Ri
    viv = -(Fv - 2 * bemt.rho * bemt.area * vi * ss) / Ri
    Fw_t = bemt.kF * (Fw + Fi * viw); Fv_t = bemt.kF * (Fv + Fi * viv)
    Qw_t = bemt.kQ * (Qw + Qi * viw); Qv_t = bemt.kQ * (Qv + Qi * viv)
    PdQ = (RPM / m["KV"] + 2 * I * m["Rm"]) / m["Ktau"]
    Pw_t = (30 / np.pi / m["KV"]) * I + PdQ * Qw_t
    Pv_t = PdQ * Qv_t
    return np.array([F, Q, P]), vi, res, np.array([[Fw_t, Fv_t], [Qw_t, Qv_t], [Pw_t, Pv_t]])


def test_bemt_pointwise_outputs_and_jacobians_align_within_1e10():
    cfg = _cfg()
    flight = Flight(cfg)
    bemt = flight.bemt
    rng = np.random.default_rng(42)

    # Sweep normal axial velocities across hover, climb, and moderate descent (where unique root holds)
    for va in [-2.0, -0.8, -1e-4, 0.0, 0.5, 2.5, 5.0]:
        w4 = rng.uniform(400.0, 560.0, size=4)
        F, Q, P, vi, res, D = bemt.outputs_4(w4, float(va), derivatives=True)
        for j in range(4):
            ref_vals, ref_vi, ref_res, ref_D = _scalar_reference_outputs(bemt, float(w4[j]), float(va), True)
            vals_j, vi_j, _, D_j = bemt.outputs(float(w4[j]), float(va), derivatives=True)
            np.testing.assert_allclose(np.array([F[j], Q[j], P[j]]), ref_vals, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(vals_j, ref_vals, rtol=1e-11, atol=1e-11)
            assert abs(vi[j] - ref_vi) < 1e-11
            assert abs(vi_j - ref_vi) < 1e-11
            assert abs(res[j]) < 1e-10 and abs(ref_res) < 1e-10
            np.testing.assert_allclose(D[j], ref_D, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(D_j, ref_D, rtol=1e-10, atol=1e-10)


def test_bemt_preserves_multiroot_vrs_error():
    cfg = _cfg()
    bemt = Flight(cfg).bemt
    # Excessive axial climb inflow at low RPM leaves no positive root (count == 0)
    w4 = np.array([150.0, 150.0, 150.0, 150.0])
    with pytest.raises(BEMTRootError):
        bemt.outputs_4(w4, 25.0, derivatives=False)


def test_rk4_replay_determinism_and_exact_reference_alignment():
    cfg = _cfg()
    cfg["scenario"]["T"] = 3.0
    cfg["scenario"]["N"] = 6
    cfg["scenario"]["delta"] = 0.5
    cfg["p2"]["M"] = 6
    cfg["p2"]["dt_control"] = 0.5
    cfg["p2"]["dt_integrate"] = 0.05
    ig_fast = Integrator(cfg)
    w_h = ig_fast.flight.bemt.omega_hover
    U = np.tile([4.05 * w_h**2, 120.0, -90.0, 40.0], (6, 1))
    U[2:, 1] = -80.0
    U[4:, 2] = 110.0

    # Replace flight.bemt.outputs_4 temporarily with scalar reference calls inside a reference run
    r1 = ig_fast.run(U, with_jac=True)
    r2 = ig_fast.run(U, with_jac=True)
    np.testing.assert_allclose(r1.boundary, r2.boundary, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(r1.terminal_J, r2.terminal_J, rtol=0.0, atol=0.0)

    ig_ref = Integrator(cfg)
    orig_bemt = ig_ref.flight.bemt

    def ref_outputs_4(w4, va, derivatives=False):
        outs = [_scalar_reference_outputs(orig_bemt, float(w4[j]), float(va), derivatives) for j in range(4)]
        vals = np.array([o[0] for o in outs])
        vi = np.array([o[1] for o in outs])
        res = np.array([o[2] for o in outs])
        D = None if not derivatives else np.array([o[3] for o in outs])
        return vals[:, 0], vals[:, 1], vals[:, 2], vi, res, D

    orig_bemt.outputs_4 = ref_outputs_4
    r_ref = ig_ref.run(U, with_jac=True)

    np.testing.assert_allclose(r1.boundary, r_ref.boundary, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(r1.fine, r_ref.fine, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(r1.A, r_ref.A, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(r1.B, r_ref.B, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(r1.terminal_J, r_ref.terminal_J, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(r1.path_J, r_ref.path_J, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(r1.G, r_ref.G, rtol=1e-9, atol=1e-10)


def test_numba_matches_numpy_fallback_when_used():
    cfg = _cfg()
    cfg["scenario"]["T"] = 3.0
    cfg["scenario"]["N"] = 6
    cfg["scenario"]["delta"] = 0.5
    cfg["p2"]["M"] = 6
    cfg["p2"]["dt_control"] = 0.5
    cfg["p2"]["dt_integrate"] = 0.05
    ig = Integrator(cfg)
    w_h = ig.flight.bemt.omega_hover
    U = np.tile([4.05 * w_h**2, 120.0, -90.0, 40.0], (6, 1))
    U[2:, 1] = -80.0
    U[4:, 2] = 110.0

    r_nb = ig.run(U, with_jac=True, guard_paths=True)
    ig_py = Integrator(cfg)
    ig_py._can_use_numba = lambda: False
    r_py = ig_py.run(U, with_jac=True, guard_paths=True)

    np.testing.assert_allclose(r_nb.boundary, r_py.boundary, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(r_nb.fine, r_py.fine, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(r_nb.A, r_py.A, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_nb.B, r_py.B, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(r_nb.terminal_J, r_py.terminal_J, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_nb.G, r_py.G, rtol=1e-10, atol=1e-10)


def test_isac_analytic_and_kkt_geometry_gradients_match_fd():
    cfg = _cfg()
    cfg["scenario"]["T"] = 4.0
    cfg["scenario"]["delta"] = 1.0
    cfg["scenario"]["N"] = 4
    plan = FixedP1.__new__(FixedP1)
    plan.cfg = cfg
    plan.times = np.arange(4, dtype=float)
    plan.sensing = np.array([
        [0.0, 0.0, 0.0],
        [2.5e6, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [2.5e6, 0.0, 0.0],
    ])
    plan.offload = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [6.0e6, 0.0, 0.0],
        [6.0e6, 0.0, 0.0],
    ])
    plan.local = np.zeros((4, 3))
    plan.Ecpu = 0.0

    isac = ISAC(cfg, plan)
    geom = np.array([
        [150.0, 180.0, 80.0, 0.05, -0.04, 0.2],   # silent
        [170.0, 210.0, 75.0, -0.08, 0.06, -0.4],  # sense-only
        [210.0, 250.0, 70.0, 0.12, 0.09, 0.7],    # comm-only
        [230.0, 270.0, 72.0, -0.10, 0.11, -0.3],  # joint SOCP
    ])
    base, _ = isac.all(geom)
    gp_kkt, nsol = isac.geometry_fd(geom, base)
    assert nsol == 0
    gp_fd = np.array([isac._slot_grad_fd(n, geom[n]) if n > 0 else np.zeros(6) for n in range(4)])

    np.testing.assert_allclose(gp_kkt[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(gp_kkt[1], gp_fd[1], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(gp_kkt[2], gp_fd[2], rtol=1e-6, atol=1e-7)
    # Joint SOCP duals converge within CLARABEL solver tolerance (~1e-4 relative on KKT sensitivity)
    np.testing.assert_allclose(gp_kkt[3], gp_fd[3], rtol=5e-4, atol=5e-5)

