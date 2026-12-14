from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from p2.optimizer import P2
from p2.endpoint_repair import endpoint_repair_trigger_mode, solve_true_endpoint_repair_qp

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return json.loads((ROOT / 'config' / 'p2_180.json').read_text(encoding='utf-8'))


def test_solve_true_endpoint_repair_qp_enforces_isac_rows():
    cp = pytest.importorskip('cvxpy')
    if 'CLARABEL' not in cp.installed_solvers():
        pytest.skip('CLARABEL solver not installed')
    cfg = _cfg()
    cfg['p2']['M'] = 2
    cfg['p2']['repair_state_trust_enabled'] = False
    cfg['p2']['repair_terminal_speed_enabled'] = False
    cfg['flight']['terminal_speed_max'] = 0.1
    cfg['scenario']['qe'] = [550.0, 550.0, 80.0]

    boundary = np.zeros((3, 13))
    boundary[1:, 2] = 80.0
    boundary[-1, :3] = [550.0 - 0.1, 550.0, 80.0]
    boundary[-1, 3:6] = [0.0, 0.0, 0.0]
    # Segment 0 ch-1 moves terminal x by +20 m/unit-z, segment 1 ch-1 moves terminal x by +20 m/unit-z.
    term_J = np.zeros((13, 8))
    term_J[0, 0] = 2e-4  # * 1e5 = 20 m/unit-z
    term_J[0, 1] = 2e-4  # * 1e5 = 20 m/unit-z
    U = np.full((2, 4), [600000.0, 0.0, 0.0, 0.0])
    rep = SimpleNamespace(
        Eprop=100.0,
        boundary=boundary,
        controls=U,
        terminal_J=term_J,
        path_J=np.zeros((3, 3, 8)),
        G=np.zeros((2, 6, 8)),
        stats={'terminal_pos_error': 0.1, 'terminal_speed': 0.0},
    )
    # Without ISAC guard, min-norm repair splits equally between z[0] and z[1] (z[0] = z[1] = 0.0025).
    # With ISAC guard on seg-0 control u1 (r_phys[0] * 1e5 = 10.0, ub_w = 0.01 -> z[0] <= 0.001),
    # repair shifts effort to z[1] instead of violating ISAC Pmax.
    isac_rows = [np.array([1e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])]
    isac_rhs = [0.01]

    dU, info = solve_true_endpoint_repair_qp(
        rep, cfg, cfg['p2']['scales'], incumbent_E=105.0,
        max_scaled_change=0.01, enforce_propulsion_improvement=False,
        isac_rows=isac_rows, isac_rhs=isac_rhs,
    )
    assert dU is not None
    assert info['status'] == 'REPAIR_QP_OK'
    dvec = np.asarray(dU, float).T.reshape(-1)
    assert float(isac_rows[0] @ dvec) <= 0.01 + 1e-6


def test_try_true_endpoint_repair_near_active_isac_guard_and_socp_abort(monkeypatch):
    cfg = _cfg()
    cfg['p2']['M'] = 2
    cfg['flight']['terminal_speed_max'] = 0.1
    cfg['scenario']['qe'] = [550.0, 550.0, 80.0]
    cfg['p2']['repair_isac_guard_enabled'] = True
    cfg['p2']['repair_isac_guard_ratio'] = 0.85
    cfg['p2']['repair_isac_margin_W'] = 1e-4
    cfg['p2']['repair_abort_on_socp_infeasible'] = True
    cfg['p2']['repair_max_iterations'] = 2
    cfg['p2']['repair_line_search'] = [1.0, 0.5, 0.25, 0.125]
    cfg['p2']['repair_terminal_speed_enabled'] = False

    P = object.__new__(P2)
    P.cfg = cfg
    P.M = 2
    P.scales = np.asarray(cfg['p2']['scales'], float)
    P._objective_mode_name = 'PROPULSION_PLUS_RF'
    P.Emax = 70000.0
    P.Pmax = 1.0
    P.delta = 1.0
    P.plan = SimpleNamespace(Ecpu=0.0)
    P.state_trust_position_m = 2.0
    P.v27_xy_radius_m = 2.0
    events = []
    P._event = lambda e: events.append(e)
    P.altitude_lock_tolerance_m = None
    P._altitude_lock_metrics = lambda r: {'enabled': False, 'ok': True}
    P._physical_state_trust_ok = lambda *a, **k: (True, {'max_xy_m': 0.0, 'max_z_m': 0.0})
    P.geometry = lambda r: np.zeros((2, 6))

    slot_calls = []
    # After repair replay, return SOCP infeasible (> Pmax=1.0) so abort triggers on gamma=1.0
    all_calls = {'n': 0}

    def fake_all(g):
        all_calls['n'] += 1
        if all_calls['n'] == 1:
            return np.array([0.50, 0.90]), np.array(['FEASIBLE', 'FEASIBLE'])
        return np.array([0.50, 1.05]), np.array(['FEASIBLE', 'POWER_LIMIT'])

    P.isac = SimpleNamespace(
        all=fake_all,
        slot=lambda n, q: slot_calls.append(int(n)) or (0.90, 'FEASIBLE'),
        thresholds=lambda n: (0, 1.0, 1.0),
    )

    boundary = np.zeros((3, 13))
    boundary[1:, 2] = 80.0
    boundary[-1, :3] = [550.0, 550.0, 80.0]
    base_stats = {
        'alt_min': 79.0, 'roll_abs_max': 0.1, 'pitch_abs_max': 0.1,
        'rotor_min': 380.0, 'rotor_max': 450.0,
    }
    rep_inc = SimpleNamespace(
        Eprop=100.0, boundary=boundary.copy(), controls=np.zeros((2, 4)),
        stats={**base_stats, 'terminal_pos_error': 0.01, 'terminal_speed': 0.05},
    )
    cand_bad = SimpleNamespace(
        Eprop=99.0, boundary=boundary.copy(), controls=np.zeros((2, 4)),
        terminal_J=np.zeros((13, 8)), path_J=np.zeros((3, 3, 8)), G=np.zeros((2, 6, 8)),
        stats={**base_stats, 'terminal_pos_error': 0.50, 'terminal_speed': 0.05},
    )
    repaired_cand = SimpleNamespace(
        Eprop=99.1, boundary=boundary.copy(), controls=np.zeros((2, 4)),
        stats={**base_stats, 'terminal_pos_error': 0.01, 'terminal_speed': 0.05},
    )

    replay_calls = {'n': 0}

    def fake_run(U, sens=False, **kwargs):
        replay_calls['n'] += 1
        if sens:
            return cand_bad
        return repaired_cand

    P.integ = SimpleNamespace(run=fake_run)
    P.audit = lambda r, pmin, st: {
        'feasible': False, 'checks': {'isac_power': False},
        'E_total_J': 100.0, 'E_prop_J': 99.1, 'E_RF_J': 0.9, 'max_pmin_W': 1.05,
    }

    captured = {}

    def fake_qp(*args, **kwargs):
        captured['isac_rows'] = kwargs.get('isac_rows')
        captured['isac_rhs'] = kwargs.get('isac_rhs')
        return np.ones((2, 4)) * 1e-3, {'status': 'REPAIR_QP_OK', 'linear_position_step': np.zeros((3, 3)), 'terminal_linear_step': np.zeros(3)}

    import p2.endpoint_repair as er_mod
    monkeypatch.setattr(er_mod, 'solve_true_endpoint_repair_qp', fake_qp)

    P._stage1_constraint_model_diagnostics = lambda *a, **k: {}
    res = P._try_true_endpoint_repair(
        np.zeros((2, 4)), cand_bad, rep_inc, 1, 1, 1.0, 0.01, {'incumbent_objective_J': 110.0}
    )
    assert res is None, events
    fail_ev = [e for e in events if e.get('stage') == 'endpoint_repair_failed']
    assert len(fail_ev) == 1 and 'REPAIRED_SOCP_OR_BUDGET_INFEASIBLE' in fail_ev[0]['reasons'], events
    # Only slot 1 (p=0.90 >= 0.85) gets 6-dim central FD (12 slot calls), slot 0 (0.50) skipped
    assert slot_calls == [1] * 12
    assert len(captured['isac_rows']) == 1
    assert captured['isac_rhs'][0] == pytest.approx(1.0 - 1e-4 - 0.90)
    # Aborted immediately on gamma=1.0 + iteration 1 without testing 0.5/0.25/0.125 or iteration 2
    non_sens_replays = replay_calls['n'] - 1
    assert non_sens_replays == 1
    fail_ev = [e for e in events if e.get('stage') == 'endpoint_repair_failed']
    assert len(fail_ev) == 1
    assert 'REPAIRED_SOCP_OR_BUDGET_INFEASIBLE' in fail_ev[0]['reasons']


def test_endpoint_repair_trigger_mode_skips_robust_damped_when_disabled():
    cfg = _cfg()
    cfg['p2']['repair_max_trigger_error_m'] = 3.0
    cfg['p2']['repair_extended_trigger_error_m'] = 3.5
    cfg['p2']['repair_robust_trigger_error_m'] = 3.5
    cfg['p2']['repair_robust_damped_enabled'] = False
    cand = SimpleNamespace(Eprop=99.0, stats={'terminal_pos_error': 4.5, 'terminal_speed': 0.05})
    assert endpoint_repair_trigger_mode(cand, cfg) is None


def test_main_qp_applies_terminal_speed_qp_inner_factor():
    cp = pytest.importorskip('cvxpy')
    if 'CLARABEL' not in cp.installed_solvers():
        pytest.skip('CLARABEL solver not installed')
    cfg = _cfg()
    cfg['p2']['M'] = 2
    cfg['p2']['terminal_speed_soc_enabled'] = True
    cfg['p2']['terminal_speed_qp_inner_factor'] = 0.92
    cfg['p2']['v25_regularization'] = 'full_grid'
    cfg['p2']['lexicographic_tiebreak_enabled'] = False
    cfg['p2']['state_tube_position_m'] = 0.0
    cfg['p2']['state_tube_attitude_rad'] = 0.0
    cfg['flight']['terminal_speed_max'] = 0.1
    cfg['scenario']['qe'] = [550.0, 550.0, 80.0]

    P = object.__new__(P2)
    P.cfg = cfg
    P.M = 2
    P.scales = np.asarray(cfg['p2']['scales'], float)
    P._objective_mode_name = 'PROPULSION_PLUS_RF'
    P.Emax = 70000.0
    P.Pmax = 1.0
    P.delta = 1.0
    P.state_trust_position_m = 0.0
    P.v27_xy_radius_m = 0.0
    P._event = lambda e: None
    P._objective_value = lambda rep, pmin: float(rep.Eprop)
    P._objective_gradient = lambda g0, JacP: np.asarray(g0, float)
    P._active_isac_curvature_terms = lambda pmin, trust: (np.zeros_like(pmin), [])
    P._lexicographic_stage1_metrics = lambda rep, invD, z: {
        'max_target_away_m': 0.0, 'max_target_reference_excess_m': 0.0,
        'current_max_target_reference_excess_m': 0.0, 'max_position_step_m': 0.0,
    }

    boundary = np.zeros((3, 13))
    boundary[1:, 2] = 80.0
    boundary[-1, :3] = [550.0, 550.0, 80.0]
    boundary[-1, 3:6] = [0.098, 0.0, 0.0]
    term_J = np.zeros((13, 8))
    term_J[3, 2] = 1e-2  # channel-2 seg-0 controls vx linearly
    U = np.full((2, 4), [600000.0, 0.0, 0.0, 0.0])
    rep = SimpleNamespace(
        Eprop=100.0, boundary=boundary, controls=U, terminal_J=term_J,
        path_J=np.zeros((3, 3, 8)), G=np.zeros((2, 6, 8)),
        stats={'terminal_pos_error': 0.0, 'terminal_speed': 0.098},
    )
    G = np.zeros((5, 8))
    G[0, 2] = 10.0  # slight improvement incentivizes reducing vx even further, constrained inside 0.092
    step, qp = P._build_qp(rep, G, np.zeros((3, 8)), np.zeros(2), np.zeros((2, 8)), 100.0, trust=0.05)
    assert step is not None
    assert qp['solver'] == 'CLARABEL'
    dvec = np.asarray(step, float).T.reshape(-1)
    v_pred = boundary[-1, 3:6] + term_J[3:6] @ dvec
    assert np.linalg.norm(v_pred) <= 0.092 + 1e-6
