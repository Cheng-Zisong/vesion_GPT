from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from p2.optimizer import P2
from p2.endpoint_repair import solve_true_endpoint_repair_qp

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return json.loads((ROOT / 'config' / 'p2_180.json').read_text(encoding='utf-8'))


def test_main_qp_enforces_hmin_guard_margin():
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
    cfg['p2']['path_hmin_guard_margin_m'] = 0.06
    cfg['flight']['Hmin'] = 60.0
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
    boundary[1, 2] = 60.036  # inside [60.0, 60.06] sag zone
    boundary[2, :3] = [550.0, 550.0, 80.0]
    path_J = np.zeros((3, 3, 8))
    path_J[1, 0, 0] = 2e-4  # +20 m/unit-z at seg 0
    term_J = np.zeros((13, 8))
    term_J[0, 1] = 1e-4  # keep terminal solvable independently if needed
    U = np.full((2, 4), [600000.0, 0.0, 0.0, 0.0])
    rep = SimpleNamespace(
        Eprop=100.0, boundary=boundary, controls=U, terminal_J=term_J,
        path_J=path_J, G=np.zeros((2, 6, 8)),
        stats={'terminal_pos_error': 0.0, 'terminal_speed': 0.0},
    )
    G = np.zeros((5, 8))
    G[0, 0] = 5.0  # cost wants to lower u1 (lower z0), so Hmin guard must lift z1 >= 60.06
    step, qp = P._build_qp(rep, G, np.zeros((3, 8)), np.zeros(2), np.zeros((2, 8)), 100.0, trust=0.01)
    assert step is not None
    dvec = np.asarray(step, float).T.reshape(-1)
    z1_pred = boundary[1, 2] + float(path_J[1, 0] @ dvec)
    assert z1_pred >= 60.06 - 1e-6


def test_repair_qp_enforces_hmin_guard_margin():
    cp = pytest.importorskip('cvxpy')
    if 'CLARABEL' not in cp.installed_solvers():
        pytest.skip('CLARABEL solver not installed')
    cfg = _cfg()
    cfg['p2']['M'] = 2
    cfg['p2']['repair_state_trust_enabled'] = False
    cfg['p2']['repair_terminal_speed_enabled'] = False
    cfg['p2']['path_hmin_guard_margin_m'] = 0.06
    cfg['flight']['Hmin'] = 60.0
    cfg['flight']['terminal_speed_max'] = 0.1
    cfg['scenario']['qe'] = [550.0, 550.0, 80.0]

    boundary = np.zeros((3, 13))
    boundary[1, 2] = 60.036
    boundary[-1, :3] = [550.0 - 0.05, 550.0, 80.0]
    path_J = np.zeros((3, 3, 8))
    path_J[1, 0, 0] = 2e-4
    term_J = np.zeros((13, 8))
    term_J[0, 1] = 2e-4
    U = np.full((2, 4), [600000.0, 0.0, 0.0, 0.0])
    rep = SimpleNamespace(
        Eprop=100.0, boundary=boundary, controls=U, terminal_J=term_J,
        path_J=path_J, G=np.zeros((2, 6, 8)),
        stats={'terminal_pos_error': 0.05, 'terminal_speed': 0.0},
    )
    dU, info = solve_true_endpoint_repair_qp(
        rep, cfg, cfg['p2']['scales'], incumbent_E=105.0,
        max_scaled_change=0.01, enforce_propulsion_improvement=False,
    )
    assert dU is not None and info['status'] == 'REPAIR_QP_OK'
    dvec = np.asarray(dU, float).T.reshape(-1)
    assert boundary[1, 2] + float(path_J[1, 0] @ dvec) >= 60.06 - 1e-6
