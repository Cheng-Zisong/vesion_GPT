from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from p2.optimizer import P2
from p2.endpoint_repair import solve_true_endpoint_repair_qp, predict_min_norm_scaled_step

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return json.loads((ROOT / 'config' / 'p2_180.json').read_text(encoding='utf-8'))


def test_speed_only_repair_mode_does_not_hit_unknown_hold():
    P = object.__new__(P2)
    P.cfg = _cfg()
    P.state_trust_position_m = 1.0
    P.v27_xy_radius_m = 2.0
    nxt, reason = P._updated_trust_after_accept(
        1e-4, 1.0, 1.0, 1e-4,
        {'trigger_mode': 'TERMINAL_SPEED', 'repair_iterations': 1,
         'initial_terminal_error_m': 0.01, 'repair_gamma': 1.0},
    )
    assert 'UNKNOWN' not in reason
    assert nxt >= 1e-4


def test_backtracking_repairs_or_rebuilds_on_pure_speed_failure():
    P = object.__new__(P2)
    cfg = _cfg()
    cfg['flight']['terminal_speed_max'] = 0.1
    cfg['p2']['repair_terminal_speed_enabled'] = True
    cfg['p2']['terminal_speed_soc_enabled'] = True
    cfg['p2']['line_search_factors'] = [1.0]
    P.cfg = cfg
    P.M = 2
    P.scales = np.asarray(cfg['p2']['scales'], float)
    P._objective_mode_name = 'PROPULSION_PLUS_RF'
    P.Emax = 70000.0
    P.Pmax = 1.0
    P.delta = 1.0
    P.plan = SimpleNamespace(Ecpu=0.0)
    P._event = lambda e: None
    P.altitude_lock_tolerance_m = None
    P._altitude_lock_metrics = lambda r: {'enabled': False, 'ok': True}
    P.geometry = lambda r: np.zeros((2, 6))

    boundary = np.zeros((3, 13))
    boundary[-1, :3] = [550.0, 550.0, 80.0]
    boundary[-1, 3:6] = [0.0999, 0.0, 0.0]
    rep = SimpleNamespace(
        Eprop=100.0,
        boundary=boundary,
        controls=np.zeros((2, 4)),
        terminal_J=np.zeros((13, 8)),
        stats={'terminal_pos_error': 0.01, 'terminal_speed': 0.0999},
    )
    cand_bad = SimpleNamespace(
        Eprop=99.0,
        boundary=boundary,
        controls=np.zeros((2, 4)),
        stats={
            'terminal_pos_error': 0.01,
            'terminal_speed': 0.105,
            'alt_min': 79.0,
            'roll_abs_max': 0.1,
            'pitch_abs_max': 0.1,
            'rotor_min': 390.0,
            'rotor_max': 440.0,
        },
    )
    P.integ = SimpleNamespace(run=lambda *a, **k: cand_bad)
    called = {'repair': 0}

    def fake_repair(*a, **k):
        called['repair'] += 1
        return None

    P._try_true_endpoint_repair = fake_repair
    out = list(P._candidate_backtracking(
        np.zeros((2, 4)), np.zeros((2, 4)), rep, 1, 1, 0.005,
        {'predicted_drop_J': 1.0, 'incumbent_objective_J': 110.0},
    ))
    assert called['repair'] == 1
    assert out[0]['request_qp_rebuild'] is True
    assert 'NONLINEAR_SPEED_DEFECT_REBUILD' in out[0]['reason']


def test_soc_terminal_speed_preconditioner_and_qp_ball():
    cp = pytest.importorskip('cvxpy')
    if 'CLARABEL' not in cp.installed_solvers():
        pytest.skip('CLARABEL solver not installed')
    cfg = _cfg()
    cfg['p2']['M'] = 2
    cfg['p2']['terminal_speed_soc_enabled'] = True
    cfg['p2']['repair_terminal_speed_enabled'] = True
    cfg['p2']['repair_state_trust_enabled'] = False
    cfg['flight']['terminal_speed_max'] = 0.1
    cfg['scenario']['qe'] = [550.0, 550.0, 80.0]

    boundary = np.zeros((3, 13))
    boundary[1:, 2] = 80.0
    boundary[-1, :3] = [550.0, 550.0, 80.0]
    boundary[-1, 3:6] = [0.095, 0.0, 0.0]
    term_J = np.zeros((13, 8))
    # Map channel-1 segment 0 -> vx (2e-5 * 1e5 = 2.0 per unit z), channel-2 -> vy
    term_J[3, 0] = 2e-5
    term_J[4, 2] = 1e-3
    path_J = np.zeros((3, 3, 8))
    U = np.full((2, 4), [600000.0, 0.0, 0.0, 0.0])
    rep = SimpleNamespace(
        Eprop=100.0,
        boundary=boundary,
        controls=U,
        terminal_J=term_J,
        path_J=path_J,
        G=np.zeros((2, 6, 8)),
        stats={'terminal_pos_error': 0.0, 'terminal_speed': 0.095},
    )
    z, pos_err = predict_min_norm_scaled_step(rep, cfg, cfg['p2']['scales'])
    assert pos_err == pytest.approx(0.0)
    assert np.max(np.abs(z)) > 0.0

    dU, info = solve_true_endpoint_repair_qp(
        rep, cfg, cfg['p2']['scales'], incumbent_E=105.0,
        max_scaled_change=0.005, enforce_propulsion_improvement=False,
    )
    assert dU is not None
    assert info['status'] == 'REPAIR_QP_OK'
    assert info['predicted_speed_m_s'] <= 0.09 + 1e-4


def test_main_qp_enforces_soc_terminal_speed_ball():
    cp = pytest.importorskip('cvxpy')
    if 'CLARABEL' not in cp.installed_solvers():
        pytest.skip('CLARABEL solver not installed')
    cfg = _cfg()
    cfg['p2']['M'] = 2
    cfg['p2']['terminal_speed_soc_enabled'] = True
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
    # Start very close to terminal speed 0.1 along x: tangent hyperplane fails to bound orthogonal vy!
    boundary[-1, 3:6] = [0.0999, 0.0, 0.0]
    term_J = np.zeros((13, 8))
    # Give channel-2 segment 0 direct orthogonal vy sensitivity AND negative cost gradient so linear tangent would violate ball
    term_J[4, 2] = 1e-2  # scaled: 1e-2 * 1e3 = 10 m/s per unit z2
    U = np.full((2, 4), [600000.0, 0.0, 0.0, 0.0])
    rep = SimpleNamespace(
        Eprop=100.0,
        boundary=boundary,
        controls=U,
        terminal_J=term_J,
        path_J=np.zeros((3, 3, 8)),
        G=np.zeros((2, 6, 8)),
        stats={'terminal_pos_error': 0.0, 'terminal_speed': 0.0999},
    )
    G = np.zeros((5, 8))
    G[0, 2] = -10.0  # incentivizes orthogonal vy perturbation if unconstrained
    J = np.zeros((3, 8))
    pmin = np.zeros(2)
    JacP = np.zeros((2, 8))
    step, qp = P._build_qp(rep, G, J, pmin, JacP, 100.0, trust=0.005)
    assert step is not None
    assert qp['solver'] == 'CLARABEL'
    dvec = np.asarray(step, float).T.reshape(-1)
    v_pred = boundary[-1, 3:6] + term_J[3:6] @ dvec
    # SOC ball strictly bounds orthogonal vy inside sqrt(0.1^2 - 0.0999^2) ~ 0.00447 m/s
    assert np.linalg.norm(v_pred) <= 0.1 + 1e-6
