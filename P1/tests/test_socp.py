from pathlib import Path
import sys
import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isac.config import ISACConfig
from isac.trajectory import load_scheduler_trajectory
from isac.channel import build_isac_channels
from isac.socp import ISACSOCPTableBuilder

RAW = yaml.safe_load((ROOT / "config" / "baseline_k3.yaml").read_text())
CFG = ISACConfig.from_yaml(ROOT / "config" / "baseline_k3.yaml")
BS = np.asarray(RAW["scenario"]["bs_m"], dtype=float)
TARGETS = np.asarray(RAW["scenario"]["targets_m"], dtype=float)
TRAJ = load_scheduler_trajectory(
    ROOT / "data" / "trajectory_at_scheduler_grid.csv", 90, 2.0
)


def _channels_near_target(k_one_based: int = 1):
    k = k_one_based - 1
    idx = int(np.argmin(np.linalg.norm(TRAJ.q_m[:, :2] - TARGETS[k, :2], axis=1)))
    return build_isac_channels(TRAJ.q_m[idx], TRAJ.euler_rad[idx], BS, TARGETS, CFG)


def test_silent_action_is_static_zero_entry():
    builder = ISACSOCPTableBuilder(CFG, 2.0, backend="ipopt")
    e = builder.solve_action(_channels_near_target(1), False, 0)
    assert e.feasible
    assert e.P_tx_W == 0.0
    assert e.C_bits == 0.0
    assert np.all(e.sensing_bits == 0.0)
    assert e.w_c is None and e.w_s is None


def test_communication_only_is_exact_base_qos_minimum_power():
    builder = ISACSOCPTableBuilder(CFG, 2.0, backend="ipopt")
    ch = _channels_near_target(1)
    e = builder.solve_action(ch, True, 0)
    assert e.feasible
    expected = CFG.gamma_c_base * CFG.sigma_b2_w / float(np.vdot(ch.h_b, ch.h_b).real)
    assert abs(e.P_tx_W - expected) <= max(1e-12, expected * 1e-9)
    assert e.gamma_c >= CFG.gamma_c_base * (1.0 - 1e-8)
    assert e.P_tx_W <= CFG.p_res_w


def test_sensing_only_is_exact_base_qos_minimum_power():
    builder = ISACSOCPTableBuilder(CFG, 2.0, backend="ipopt")
    ch = _channels_near_target(1)
    e = builder.solve_action(ch, False, 1)
    g = ch.g_targets[0]
    expected = CFG.gamma_s_base * CFG.sigma_s2_w / float(np.vdot(g, g).real)
    assert e.feasible
    assert abs(e.P_tx_W - expected) <= max(1e-12, expected * 1e-9)
    assert e.gamma_s >= CFG.gamma_s_base * (1.0 - 1e-8)
    assert e.P_tx_W <= CFG.p_res_w
    assert e.C_bits == 0.0
    assert e.sensing_bits[0] > 0.0
    assert np.count_nonzero(e.sensing_bits) == 1


def test_joint_isac_base_qos_postcheck_near_target():
    builder = ISACSOCPTableBuilder(CFG, 2.0, backend="ipopt")
    e = builder.solve_action(_channels_near_target(1), True, 1)
    assert e.feasible, e.solver_status
    assert e.w_c is not None and e.w_s is not None
    assert e.P_tx_W <= CFG.p_res_w * (1.0 + 2e-6)
    assert e.gamma_c >= CFG.gamma_c_base * (1.0 - 2e-6)
    assert e.gamma_s >= CFG.gamma_s_base * (1.0 - 2e-6)
    assert e.C_bits > 0.0 and e.sensing_bits[0] > 0.0


def test_slot_table_has_2k_plus_2_actions_and_static_silent():
    builder = ISACSOCPTableBuilder(CFG, 2.0, backend="ipopt")
    table = builder.solve_slot(_channels_near_target(2))
    assert len(table) == 2 * (3 + 1)
    assert table[(0, 0)].feasible
    assert table[(0, 0)].P_tx_W == 0.0
    assert table[(1, 0)].feasible


def test_joint_solution_not_worse_than_feasible_zero_forcing_bound():
    builder = ISACSOCPTableBuilder(CFG, 2.0, backend="ipopt")
    ch = _channels_near_target(1)
    e = builder.solve_action(ch, True, 1)
    assert e.feasible, e.solver_status
    h = ch.h_b
    g = ch.g_targets[0]
    uc = h - g * (np.vdot(g, h) / np.vdot(g, g))
    us = g - h * (np.vdot(h, g) / np.vdot(h, h))
    hc = np.vdot(h, uc)
    gs = np.vdot(g, us)
    wc_zf = (np.sqrt(CFG.gamma_c_base * CFG.sigma_b2_w) / abs(hc)) * np.exp(-1j * np.angle(hc)) * uc
    ws_zf = (np.sqrt(CFG.gamma_s_base * CFG.sigma_s2_w) / abs(gs)) * np.exp(-1j * np.angle(gs)) * us
    p_zf = float(np.vdot(wc_zf, wc_zf).real + np.vdot(ws_zf, ws_zf).real)
    assert p_zf <= CFG.p_res_w
    assert e.P_tx_W <= p_zf * (1.0 + 2e-5)


def test_clarabel_scaled_joint_solution_when_available():
    import importlib.util
    import pytest

    if importlib.util.find_spec("cvxpy") is None:
        pytest.skip("CVXPY not installed")
    import cvxpy as cp
    if "CLARABEL" not in set(cp.installed_solvers()):
        pytest.skip("CLARABEL not installed in CVXPY")

    builder = ISACSOCPTableBuilder(CFG, 2.0, backend="clarabel")
    e = builder.solve_action(_channels_near_target(1), True, 1)
    assert e.feasible, e.solver_status
    assert "SCALED-PHYSICAL-CHECKED" in e.solver_status
    assert e.P_tx_W <= CFG.p_res_w * (1.0 + 2e-6)
    assert e.gamma_c >= CFG.gamma_c_base * (1.0 - 2e-6)
    assert e.gamma_s >= CFG.gamma_s_base * (1.0 - 2e-6)
