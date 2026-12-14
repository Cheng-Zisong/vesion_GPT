"""Unit and integration tests for V32_newSolution (Paper 20).

Verifies:
1. P1 margined SOCP (single-stream & joint) + binary-search power fallback + base-QoS rate capping.
2. P2 fixed-beam analytic SINR gradients vs central finite differences across all 6 geometry axes.
3. P2 pure-propulsion SCP curvature update & audit logic.
4. Outer AO annealed SINR margin schedule and dry-run pipeline.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest

V32_ROOT = Path(__file__).resolve().parents[1]
P1_ROOT = V32_ROOT / "P1"
P2_ROOT = V32_ROOT / "P2"

if str(V32_ROOT) not in sys.path:
    sys.path.insert(0, str(V32_ROOT))
if str(P1_ROOT) not in sys.path:
    sys.path.insert(0, str(P1_ROOT))
if str(P2_ROOT) not in sys.path:
    sys.path.insert(0, str(P2_ROOT))


def _sample_isac_cfg(sinr_margin_db: float = 1.5, reserve_fraction: float = 0.2):
    from isac.config import ISACConfig
    cfg = ISACConfig.from_yaml(P1_ROOT / "config" / "baseline_k3.yaml")
    return replace(cfg, sinr_margin_db=sinr_margin_db, reserve_fraction=reserve_fraction)


def test_p1_margined_single_stream_and_base_rate_cap():
    from isac.channel import build_isac_channels
    from isac.rates import action_services_bits
    from isac.socp import ISACSOCPTableBuilder

    cfg = _sample_isac_cfg(sinr_margin_db=1.5)
    builder = ISACSOCPTableBuilder(cfg, slot_duration_s=1.0, backend="auto")
    q = np.array([150.0, 330.0, 70.0])
    euler = np.array([0.05, -0.04, 0.2])
    bs = np.array([300.0, 400.0, 0.0])
    targets = np.array([[150.0, 330.0, 0.0], [300.0, 120.0, 0.0], [470.0, 360.0, 0.0]])
    ch = build_isac_channels(q, euler, bs, targets, cfg)

    # Comm-only
    ec = builder.solve_action(ch, True, 0)
    assert ec.feasible
    assert ec.w_c is not None and ec.w_s is None
    assert ec.gamma_c == pytest.approx(cfg.gamma_c_design, rel=1e-5)
    base_c, _ = action_services_bits(True, 0, cfg.gamma_c_base, 0.0, cfg, 1.0, 3)
    assert ec.C_bits == pytest.approx(base_c, rel=1e-9)

    # Sensing-only target 1 (directly overhead -> small power, full 1.5 dB margin achievable)
    es = builder.solve_action(ch, False, 1)
    assert es.feasible
    assert es.w_s is not None and es.w_c is None
    assert es.gamma_s == pytest.approx(cfg.gamma_s_design, rel=1e-5)
    _, base_s = action_services_bits(False, 1, 0.0, cfg.gamma_s_base, cfg, 1.0, 3)
    assert np.allclose(es.sensing_bits, base_s, rtol=1e-9)


def test_p1_margined_joint_socp_and_power_fallback():
    from isac.channel import build_isac_channels
    from isac.rates import action_services_bits
    from isac.socp import ISACSOCPTableBuilder

    cfg = _sample_isac_cfg(sinr_margin_db=1.5)
    builder = ISACSOCPTableBuilder(cfg, slot_duration_s=1.0, backend="auto")
    q = np.array([155.0, 325.0, 68.0])
    euler = np.array([0.08, -0.06, 0.3])
    bs = np.array([300.0, 400.0, 0.0])
    targets = np.array([[150.0, 330.0, 0.0], [300.0, 120.0, 0.0], [470.0, 360.0, 0.0]])
    ch = build_isac_channels(q, euler, bs, targets, cfg)

    ej = builder.solve_action(ch, True, 1)
    assert ej.feasible
    assert ej.w_c is not None and ej.w_s is not None
    assert ej.P_tx_W <= cfg.p_res_w * (1.0 + 2e-6)
    assert ej.gamma_c >= cfg.gamma_c_design * (1.0 - 1e-4)
    assert ej.gamma_s >= cfg.gamma_s_design * (1.0 - 1e-4)
    base_c, base_s = action_services_bits(True, 1, cfg.gamma_c_base, cfg.gamma_s_base, cfg, 1.0, 3)
    assert ej.C_bits == pytest.approx(base_c, rel=1e-9)
    assert np.allclose(ej.sensing_bits, base_s, rtol=1e-9)

    # Now force a tight P_res between base power and margined power to test binary-search fallback.
    cfg_base = replace(cfg, sinr_margin_db=0.0)
    ej0 = ISACSOCPTableBuilder(cfg_base, slot_duration_s=1.0, backend="auto").solve_action(ch, True, 1)
    assert ej0.feasible and ej0.P_tx_W < ej.P_tx_W
    mid_pres = 0.5 * (ej0.P_tx_W + ej.P_tx_W)
    cfg_tight = replace(cfg, pmax_w=mid_pres / (1.0 - cfg.reserve_fraction))
    ej_fb = ISACSOCPTableBuilder(cfg_tight, slot_duration_s=1.0, backend="auto").solve_action(ch, True, 1)
    assert ej_fb.feasible
    assert "MARGIN_FALLBACK" in ej_fb.solver_status
    assert ej_fb.P_tx_W <= cfg_tight.p_res_w * (1.0 + 2e-6)
    assert ej_fb.gamma_c >= cfg_tight.gamma_c_base * (1.0 - 1e-5)
    assert ej_fb.gamma_s >= cfg_tight.gamma_s_base * (1.0 - 1e-5)
    assert ej_fb.gamma_c < cfg.gamma_c_design


def test_p2_fixed_beam_analytic_sinr_gradients_match_fd(tmp_path: Path):
    """Verify Paper 20 Eqs. (662)-(673) analytic gradients against central FD."""
    from isac.channel import build_isac_channels
    from isac.socp import ISACSOCPTableBuilder
    from p2.fixed_beam import FixedP1WithBeams, FixedBeamISAC
    from config_tools.resolver import resolve_effective_configs
    import json

    paths, _ = resolve_effective_configs(
        global_path=V32_ROOT / "config" / "global_k3_h80_60Mbit.yaml",
        p1_base=P1_ROOT / "config" / "baseline_k3.yaml",
        p2_base=P2_ROOT / "config" / "p2_180.json",
        phase1_base=V32_ROOT / "Phase12" / "config" / "baseline_k3.yaml",
        output_dir=tmp_path / "cfg",
    )
    p2_cfg = json.loads(paths.p2.read_text(encoding="utf-8"))
    N = int(p2_cfg["scenario"]["N"])
    K = len(p2_cfg["scenario"]["targets"])
    mt = int(np.prod(p2_cfg["isac"]["Mt_xy"]))

    # Construct a synthetic 3-slot active plan (slot 0: comm-only, slot 1: sense-only, slot 2: joint)
    cfg_p1 = _sample_isac_cfg(sinr_margin_db=1.5)
    builder = ISACSOCPTableBuilder(cfg_p1, slot_duration_s=1.0, backend="auto")
    bs = np.asarray(p2_cfg["scenario"]["bs"], dtype=float)
    targets = np.asarray(p2_cfg["scenario"]["targets"], dtype=float)

    geom = np.tile(np.array([160.0, 320.0, 72.0, 0.12, -0.09, 0.35]), (N, 1))
    ch = build_isac_channels(geom[0, :3], geom[0, 3:], bs, targets, cfg_p1)
    e_comm = builder.solve_action(ch, True, 0)
    e_sense = builder.solve_action(ch, False, 1)
    e_joint = builder.solve_action(ch, True, 1)
    assert e_comm.feasible and e_sense.feasible and e_joint.feasible

    w_c = np.zeros((N, mt), dtype=np.complex128)
    w_s = np.zeros((N, mt), dtype=np.complex128)
    w_c[0] = e_comm.w_c
    w_s[1] = e_sense.w_s
    w_c[2] = e_joint.w_c
    w_s[2] = e_joint.w_s

    rows = []
    for n in range(N):
        row = {
            "slot": n + 1, "time_start_s": float(n),
            "c": 1 if n in (0, 2) else 0,
            "kappa": 1 if n in (1, 2) else 0,
            "uav_cpu_target": 0, "bs_cpu_target": 0,
            "P_tx_W": float(np.vdot(w_c[n], w_c[n]).real + np.vdot(w_s[n], w_s[n]).real),
            "C_offered_bits": 0.0,
        }
        for k in range(1, K + 1):
            row[f"sensing_{k}_bits"] = float(e_sense.sensing_bits[0]) if (k == 1 and n in (1, 2)) else 0.0
            row[f"local_{k}_bits"] = 0.0
            row[f"offload_{k}_bits"] = float(e_comm.C_bits * 0.5) if (k == 1 and n in (0, 2)) else 0.0
            row[f"bs_{k}_bits"] = 0.0
        rows.append(row)
    plan_csv = tmp_path / "p1_plan_best.csv"
    plan_npz = tmp_path / "p1_plan_best.npz"
    pd.DataFrame(rows).to_csv(plan_csv, index=False)
    np.savez_compressed(plan_npz, w_c=w_c, w_s=w_s)

    plan = FixedP1WithBeams(plan_csv, p2_cfg, beams_npz=plan_npz)
    isac = FixedBeamISAC(p2_cfg, plan)
    ev = isac.evaluate(geom, need_grad=True)
    assert ev.sinr_ok
    assert ev.grad_z_c is not None and ev.grad_z_s is not None

    # Central finite difference check on all 6 axes for slots 0, 1, 2
    eps = np.array([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6])
    for slot in (0, 1, 2):
        fd_c = np.zeros(6)
        fd_s = np.zeros(6)
        for ax in range(6):
            gp = geom.copy(); gm = geom.copy()
            gp[slot, ax] += eps[ax]; gm[slot, ax] -= eps[ax]
            ep = isac.evaluate(gp, need_grad=False)
            em = isac.evaluate(gm, need_grad=False)
            fd_c[ax] = (ep.gamma_c[slot] - em.gamma_c[slot]) / (2.0 * eps[ax])
            fd_s[ax] = (ep.gamma_s[slot] - em.gamma_s[slot]) / (2.0 * eps[ax])
        if ev.comm_active[slot]:
            rel_c = np.linalg.norm(ev.grad_z_c[slot] - fd_c) / max(1e-12, np.linalg.norm(fd_c))
            assert rel_c < 1e-6, f"slot {slot} comm grad mismatch: rel={rel_c}"
        if ev.sense_active[slot]:
            rel_s = np.linalg.norm(ev.grad_z_s[slot] - fd_s) / max(1e-12, np.linalg.norm(fd_s))
            assert rel_s < 1e-6, f"slot {slot} sense grad mismatch: rel={rel_s}"


def test_annealed_sinr_margin_schedule():
    import run_joint_p1_p2 as rj

    assert rj.scheduled_sinr_margin_db(0, init_db=1.5, anneal_rounds=15) == pytest.approx(1.5)
    assert rj.scheduled_sinr_margin_db(5, init_db=1.5, anneal_rounds=15) == pytest.approx(1.0)
    assert rj.scheduled_sinr_margin_db(15, init_db=1.5, anneal_rounds=15) == pytest.approx(0.0)
    assert rj.scheduled_sinr_margin_db(20, init_db=1.5, anneal_rounds=15) == pytest.approx(0.0)


def test_v32_dry_run_end_to_end(tmp_path: Path):
    cmd = [
        sys.executable,
        str(V32_ROOT / "run_joint_v32_newSolution.py"),
        "--dry-run",
        "--outer-iterations", "2",
        "--output-root", str(tmp_path / "dry_out"),
    ]
    res = subprocess.run(cmd, cwd=str(V32_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "--sinr-margin-db" in res.stdout
    assert "--beams" in res.stdout


def test_p2_fixed_beam_scp_real_iteration(tmp_path: Path):
    """Run real fixed-beam pure-propulsion P2 SCP for 2 iterations on a real trajectory."""
    import json
    from config_tools.resolver import resolve_effective_configs
    from isac.channel import build_isac_channels
    from isac.socp import ISACSOCPTableBuilder
    from p2.flight import Integrator
    from p2.optimizer import P2

    paths, _ = resolve_effective_configs(
        global_path=V32_ROOT / "config" / "global_k3_h80_60Mbit.yaml",
        p1_base=P1_ROOT / "config" / "baseline_k3.yaml",
        p2_base=P2_ROOT / "config" / "p2_180.json",
        phase1_base=V32_ROOT / "Phase12" / "config" / "baseline_k3.yaml",
        output_dir=tmp_path / "cfg",
    )
    p2_cfg = json.loads(paths.p2.read_text(encoding="utf-8"))
    # Use a real feasible seed control matrix (180 x 4) from V31 cache if available, else generate via Phase12.
    v31_cache = Path(r"d:\AICODING\CSCANDCONTROL3\Gemini\V31_strategy1\initial_trajectory_cache_v31_strategy1")
    seed_csvs = list(v31_cache.rglob("initial_control_seed*.csv")) if v31_cache.exists() else []
    if not seed_csvs:
        pytest.skip("No cached 180-segment seed CSV found for real P2 SCP test")
    seed_df = pd.read_csv(seed_csvs[0])
    if len(seed_df) != int(p2_cfg["p2"]["M"]):
        pytest.skip(f"Cached seed length {len(seed_df)} != M={p2_cfg['p2']['M']}")
    U0 = seed_df[["u1", "u2", "u3", "u4"]].to_numpy(float)

    integ = Integrator(p2_cfg)
    rep0 = integ.run(U0, False)
    N = int(p2_cfg["scenario"]["N"])
    K = len(p2_cfg["scenario"]["targets"])
    mt = int(np.prod(p2_cfg["isac"]["Mt_xy"]))
    bs = np.asarray(p2_cfg["scenario"]["bs"], dtype=float)
    targets = np.asarray(p2_cfg["scenario"]["targets"], dtype=float)

    # Build margined P1 beams (1.5 dB) for a realistic subset of feasible slots along rep0.
    cfg_p1 = _sample_isac_cfg(sinr_margin_db=1.5)
    builder = ISACSOCPTableBuilder(cfg_p1, slot_duration_s=1.0, backend="auto")
    w_c = np.zeros((N, mt), dtype=np.complex128)
    w_s = np.zeros((N, mt), dtype=np.complex128)
    rows = []
    active_count = 0
    for n in range(N):
        q = rep0.boundary[n, :3]
        euler = rep0.boundary[n, 6:9]
        ch = build_isac_channels(q, euler, bs, targets, cfg_p1)
        c_on, kappa = 0, 0
        e_sel = None
        if n % 6 == 0 and n < N - 1:
            # Pick nearest target
            dists = [np.linalg.norm(q - targets[k]) for k in range(K)]
            k_near = int(np.argmin(dists)) + 1
            ej = builder.solve_action(ch, True, k_near)
            if ej.feasible:
                c_on, kappa, e_sel = 1, k_near, ej
            else:
                ec = builder.solve_action(ch, True, 0)
                if ec.feasible:
                    c_on, kappa, e_sel = 1, 0, ec
        if e_sel is not None:
            active_count += 1
            if e_sel.w_c is not None:
                w_c[n] = e_sel.w_c
            if e_sel.w_s is not None:
                w_s[n] = e_sel.w_s
        row = {
            "slot": n + 1, "time_start_s": float(n),
            "c": c_on, "kappa": kappa,
            "uav_cpu_target": 0, "bs_cpu_target": 0,
            "P_tx_W": 0.0 if e_sel is None else float(e_sel.P_tx_W),
            "C_offered_bits": 0.0 if e_sel is None else float(e_sel.C_bits),
        }
        for k in range(1, K + 1):
            row[f"sensing_{k}_bits"] = float(e_sel.sensing_bits[k - 1]) if (e_sel is not None and kappa == k) else 0.0
            row[f"local_{k}_bits"] = 0.0
            row[f"offload_{k}_bits"] = float(e_sel.C_bits * 0.5) if (e_sel is not None and c_on == 1 and k == 1) else 0.0
            row[f"bs_{k}_bits"] = 0.0
        rows.append(row)
    assert active_count >= 5

    plan_csv = tmp_path / "p1_plan_best.csv"
    plan_npz = tmp_path / "p1_plan_best.npz"
    pd.DataFrame(rows).to_csv(plan_csv, index=False)
    np.savez_compressed(plan_npz, w_c=w_c, w_s=w_s)

    solver = P2(p2_cfg, str(plan_csv), progress_log=tmp_path / "p2.jsonl", beams_npz=plan_npz)
    U_opt, res, final_rep = solver.run(U0, iterations=2, skip_fd_check=True)
    assert res["baseline"]["checks"]["sinr_comm"]
    assert res["baseline"]["checks"]["sinr_sense"]
    assert res["final"]["feasible"]
    assert res["final"]["checks"]["sinr_comm"]
    assert res["final"]["checks"]["sinr_sense"]
    assert res["accepted"] >= 1
    assert res["final"]["E_prop_J"] < res["baseline"]["E_prop_J"]
    assert res["final"]["E_RF_J"] == pytest.approx(res["baseline"]["E_RF_J"], rel=1e-12)


def test_resume_snapshot_preserves_plan_carryover(tmp_path: Path):
    """Resume must snapshot p1_plan_carryover.* (not rejected p1_plan_best.*) when incumbent used carryover."""
    import run_joint_p1_p2 as runner

    exp = tmp_path / "exp"
    joint_dir = exp / "joint"
    # Round 1: accepted p1_reopt
    p1_1 = exp / "P1" / "iter_01"
    (p1_1 / "checkpoints").mkdir(parents=True)
    (p1_1 / "checkpoints" / "ppo_final.pt").write_text("ckpt_r1")
    (p1_1 / "p1_plan_best.csv").write_text("plan_r1")
    (p1_1 / "p1_plan_best.json").write_text('{"Tbar": 104.8}')
    (p1_1 / "p1_plan_best.npz").write_bytes(b"npz_r1")
    # Round 2: accepted plan_carryover; p1_plan_best.* is the rejected P1 candidate
    p1_2 = exp / "P1" / "iter_02"
    p2_2 = exp / "P2" / "iter_02"
    (p1_2 / "checkpoints").mkdir(parents=True)
    p2_2.mkdir(parents=True)
    (p1_2 / "checkpoints" / "ppo_final.pt").write_text("ckpt_r2_rejected")
    (p1_2 / "p1_plan_best.csv").write_text("plan_r2_rejected")
    (p1_2 / "p1_plan_best.json").write_text('{"Tbar": 106.0}')
    (p1_2 / "p1_plan_best.npz").write_bytes(b"npz_r2_rejected")
    (p1_2 / "p1_plan_carryover.csv").write_text("plan_r2_carryover")
    (p1_2 / "p1_plan_carryover.json").write_text('{"Tbar": 104.8}')
    (p1_2 / "p1_plan_carryover.npz").write_bytes(b"npz_r2_carryover")
    (p2_2 / "p2_final_controls.csv").write_text("ctrl_r2")
    (p2_2 / "p2_final_trajectory.csv").write_text("traj_r2")
    (p2_2 / "p2_summary.json").write_text("{}")

    history = [
        {"outer_iter": 1, "accepted": True, "candidate_selection_source": "p1_reopt"},
        {"outer_iter": 2, "accepted": True, "candidate_selection_source": "plan_carryover"},
    ]
    state = runner.snapshot_incumbent_from_round(exp, joint_dir, 2, 0.6558, history=history)
    assert Path(state["plan_csv"]).read_text() == "plan_r2_carryover"
    assert Path(state["plan_json"]).read_text() == '{"Tbar": 104.8}'
    assert Path(state["plan_npz"]).read_bytes() == b"npz_r2_carryover"
    assert Path(state["checkpoint"]).read_text() == "ckpt_r1"


def test_carryover_refreshes_beams_from_socp_table(tmp_path: Path):
    """materialize_carryover_plan refreshes active-slot beams from the new trajectory's socp_table.npz."""
    import json
    import run_joint_p1_p2 as runner

    p1_dir = tmp_path / "P1" / "iter_05"
    p1_dir.mkdir(parents=True)
    inc_dir = tmp_path / "inc"
    inc_dir.mkdir(parents=True)

    N, K, mt = 3, 2, 4
    plan_df = pd.DataFrame([
        {"slot": 1, "c": 1, "kappa": 1, "P_tx_W": 0.50, "C_offered_bits": 100.0, "sensing_1_bits": 50.0, "sensing_2_bits": 0.0},
        {"slot": 2, "c": 1, "kappa": 0, "P_tx_W": 0.30, "C_offered_bits": 100.0, "sensing_1_bits": 0.0, "sensing_2_bits": 0.0},
        {"slot": 3, "c": 0, "kappa": 0, "P_tx_W": 0.00, "C_offered_bits": 0.0, "sensing_1_bits": 0.0, "sensing_2_bits": 0.0},
    ])
    inc_csv = inc_dir / "p1_plan_best.csv"
    inc_json = inc_dir / "p1_plan_best.json"
    inc_npz = inc_dir / "p1_plan_best.npz"
    plan_df.to_csv(inc_csv, index=False)
    inc_json.write_text(json.dumps({"E_prop_J": 47000.0, "E_RF_J": 0.80, "E_U_cmp_J": 10.0, "avg_completion_time_s": 100.0}))
    old_wc = np.ones((N, mt), dtype=np.complex128) * 0.1
    old_ws = np.ones((N, mt), dtype=np.complex128) * 0.2
    np.savez_compressed(inc_npz, w_c=old_wc, w_s=old_ws)

    # New SOCP table on latest trajectory: slot 0 feasible with lower power & new beam; slot 1 infeasible (keep old)
    n_act = 2 * (K + 1)
    feasible = np.zeros((N, n_act), dtype=bool)
    p_tx = np.zeros((N, n_act))
    cap = np.zeros((N, n_act))
    sens = np.zeros((N, n_act, K))
    tbl_wc = np.zeros((N, n_act, mt), dtype=np.complex128)
    tbl_ws = np.zeros((N, n_act, mt), dtype=np.complex128)
    a0 = 1 * (K + 1) + 1
    feasible[0, a0] = True
    p_tx[0, a0] = 0.25
    cap[0, a0] = 100.0
    sens[0, a0, 0] = 50.0
    tbl_wc[0, a0] = np.ones(mt, dtype=np.complex128) * 0.7
    tbl_ws[0, a0] = np.ones(mt, dtype=np.complex128) * 0.8
    np.savez_compressed(p1_dir / "socp_table.npz", feasible=feasible, p_tx_w=p_tx, capacity_bits=cap, sensing_bits=sens, w_c=tbl_wc, w_s=tbl_ws)

    p1_cfg = {"scenario": {"mu_E": 0.9, "mu_T": 0.1, "Emax_J": 70000.0, "T_s": 3.0}}
    p2_summary = {"final": {"E_prop_J": 46500.0, "E_RF_J": 0.80}}
    inc_p1m = {"E_U_cmp_J": 10.0, "avg_completion_time_s": 1.5}
    c_csv, c_json, c_npz, m = runner.materialize_carryover_plan(
        p1_dir=p1_dir,
        inc_plan_csv=inc_csv,
        inc_plan_json=inc_json,
        inc_plan_npz=inc_npz,
        p2_summary=p2_summary,
        pre_reopt_j=0.70,
        inc_p1m=inc_p1m,
        p1_cfg=p1_cfg,
        incumbent_j=0.90,
    )
    meta = json.loads(c_json.read_text())
    assert meta["carryover_beams_refreshed"] is True
    assert meta["carryover_beams_refreshed_slots"] == 1
    assert m["E_RF_J"] == pytest.approx(0.25 + 0.30, rel=1e-9)
    with np.load(c_npz) as refreshed:
        assert np.allclose(refreshed["w_c"][0], 0.7)
        assert np.allclose(refreshed["w_s"][0], 0.8)
        assert np.allclose(refreshed["w_c"][1], 0.1)  # slot 1 infeasible -> kept old P2-verified beam
        assert np.allclose(refreshed["w_c"][2], 0.0)  # idle slot


def test_parallel_socp_table_matches_serial():
    """Parallel build_socp_table must produce identical results to serial execution."""
    from isac.socp_table import build_socp_table
    from isac.trajectory import SchedulerTrajectory

    cfg = _sample_isac_cfg(sinr_margin_db=1.5)
    N = 8
    traj = SchedulerTrajectory(
        slot_index=np.arange(1, N + 1, dtype=int),
        slot_start_time_s=np.arange(N, dtype=float),
        q_m=np.column_stack([
            np.linspace(120.0, 260.0, N),
            np.linspace(180.0, 260.0, N),
            np.full(N, 75.0),
        ]),
        euler_rad=np.zeros((N, 3), dtype=float),
    )
    bs = np.array([300.0, 400.0, 0.0])
    targets = np.array([[150.0, 330.0, 0.0], [300.0, 120.0, 0.0], [470.0, 360.0, 0.0]])

    t_ser = build_socp_table(traj, bs, targets, cfg, 1.0, backend="auto", progress=False, workers=1)
    t_par = build_socp_table(traj, bs, targets, cfg, 1.0, backend="auto", progress=False, workers=4)

    assert np.array_equal(t_ser.feasible, t_par.feasible)
    assert np.allclose(t_ser.p_tx_w, t_par.p_tx_w, atol=1e-12, rtol=1e-12)
    assert np.allclose(t_ser.capacity_bits, t_par.capacity_bits, atol=1e-12, rtol=1e-12)
    assert np.allclose(t_ser.sensing_bits, t_par.sensing_bits, atol=1e-12, rtol=1e-12)
    assert np.allclose(t_ser.w_c, t_par.w_c, atol=1e-10, rtol=1e-10)
    assert np.allclose(t_ser.w_s, t_par.w_s, atol=1e-10, rtol=1e-10)


def test_direct_clarabel_matches_cvxpy_on_p2_qp():
    """Direct sparse Clarabel main QP must match CVXPY solution to tight tolerance."""
    import cvxpy as cp
    from p2.clarabel_direct import solve_main_qp_clarabel
    from p2.flight import MIX

    rng = np.random.default_rng(7)
    M = 6
    n = 4 * M
    U = np.tile(np.array([15.0, 0.0, 0.0, 0.0]), (M, 1))
    invD = np.repeat(np.array([10.0, 1.0, 1.0, 1.0]), M)
    omega_max_sq = 500.0 ** 2
    g_obj = rng.standard_normal(n) * 0.1
    reg_diag = np.full(n, 0.05)
    A_eq = rng.standard_normal((3, n)) * 0.05
    b_eq = np.array([0.01, -0.01, 0.005])
    v0 = np.array([0.02, -0.01, 0.01])
    Jv = rng.standard_normal((3, n)) * 0.05
    lin_rows = [rng.standard_normal(n) * 0.05 for _ in range(10)]
    lin_ubs = [0.2] * 10
    curv_rows = [rng.standard_normal(n) * 0.05 for _ in range(4)]
    curv_coeffs = [5.0, 10.0, 2.0, 8.0]
    curv_ubs = [0.15] * 4
    trust = 0.02

    z_dir, st = solve_main_qp_clarabel(
        decision_n=n, M=M, U=U, invD=invD, MIX=MIX, omega_max_sq=omega_max_sq,
        projection=None, g_obj=g_obj, reg_diag=reg_diag, A_eq=A_eq, b_eq=b_eq,
        use_soc_speed=True, v0=v0, Jv_scaled=Jv, speed_qp_target=0.1,
        speed_row_scaled=None, speed_ub_scaled=0.0,
        lin_rows=lin_rows, lin_ubs=lin_ubs,
        curv_rows=curv_rows, curv_coeffs=curv_coeffs, curv_ubs=curv_ubs,
        trust=trust, tol_gap_abs=1e-9, tol_feas=1e-9,
    )
    assert z_dir is not None and st in ("Solved", "AlmostSolved")

    z = cp.Variable(n)
    s_inf = cp.Variable(nonneg=True)
    cons = [
        A_eq @ z == b_eq,
        cp.norm2(v0 + Jv @ z) <= 0.1,
        np.vstack(lin_rows) @ z <= np.asarray(lin_ubs),
        cp.abs(z) <= s_inf,
        s_inf <= trust,
    ]
    for r, c, ub in zip(curv_rows, curv_coeffs, curv_ubs):
        cons.append(r @ z + c * cp.square(s_inf) <= ub)
    newU = cp.vstack([U[:, j] + cp.multiply(invD[j * M:(j + 1) * M], z[j * M:(j + 1) * M]) for j in range(4)])
    om2 = MIX @ newU
    cons.extend([om2 >= 0, om2 <= omega_max_sq])
    prob = cp.Problem(cp.Minimize(g_obj @ z + 0.5 * 0.05 * cp.sum_squares(z)), cons)
    prob.solve(solver=cp.CLARABEL, verbose=False, tol_gap_abs=1e-9, tol_feas=1e-9)
    assert prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
    assert np.allclose(z_dir, np.asarray(z.value, dtype=float), atol=1e-5, rtol=1e-4)





