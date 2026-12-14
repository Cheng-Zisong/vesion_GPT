from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
P1_ROOT = ROOT / "P1"
P2_ROOT = ROOT / "P2"
PHASE_ROOT = ROOT / "Phase12"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _json_default(x: Any):
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    raise TypeError(type(x).__name__)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _hash_obj(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _phase_generator(phase_cfg: Path, out: Path) -> None:
    cmd = [sys.executable, str(PHASE_ROOT / "scripts" / "generate_initial_trajectory.py"),
           "--config", str(phase_cfg), "--output", str(out)]
    proc = subprocess.run(cmd, cwd=str(PHASE_ROOT), text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    (out / "phase1_generation.log").write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Phase-I generation failed with code {proc.returncode}; see {out/'phase1_generation.log'}")


def _write_p2_seed_csv(U: np.ndarray, p2_cfg: dict[str, Any], out_seed: Path) -> None:
    """Write an authoritative P2-grid control seed with rotor diagnostics."""
    U = np.asarray(U, dtype=float)
    dt = float(p2_cfg["p2"]["dt_control"])
    flight = _load_module("trajectory_manager_p2_flight_seed_writer", P2_ROOT / "p2" / "flight.py")
    rows = []
    for m, u in enumerate(U):
        omega = flight.mixer(u, p2_cfg["flight"]["omega_max"])
        rows.append([m * dt, (m + 1) * dt, *u.tolist(), *omega.tolist()])
    out_seed.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["t_start_s", "t_end_s", "u1", "u2", "u3", "u4",
                                    "omega1_rad_s", "omega2_rad_s", "omega3_rad_s", "omega4_rad_s"]).to_csv(out_seed, index=False)


def _resample_seed(source_seed: Path, p2_cfg: dict[str, Any], out_seed: Path) -> np.ndarray:
    df = pd.read_csv(source_seed)
    cols = ["u1", "u2", "u3", "u4"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Initial seed missing columns: {missing}")
    if "t_start_s" not in df.columns or "t_end_s" not in df.columns:
        raise ValueError("Initial seed must contain t_start_s and t_end_s")
    starts = df["t_start_s"].to_numpy(float)
    ends = df["t_end_s"].to_numpy(float)
    U0 = df[cols].to_numpy(float)
    if len(df) == 0 or np.any(~np.isfinite(U0)) or np.any(ends <= starts):
        raise ValueError("Initial seed contains invalid intervals or controls")
    if np.any(np.diff(starts) < -1e-10):
        raise ValueError("Initial seed intervals are not ordered")

    M = int(p2_cfg["p2"]["M"])
    dt = float(p2_cfg["p2"]["dt_control"])

    # V16/V17: Phase-I and P2 must share exactly the same piecewise-constant
    # control grid.  The old midpoint sampler silently discarded every other
    # 0.25-s Phase-I control when P2 used 0.5 s.  Because the TRUE-BEMT model
    # is nonlinear and the seed is open-loop, that lossy downsampling can
    # accumulate into a completely different trajectory over 180 s.  Never
    # hide a grid mismatch behind resampling again.
    expected_starts = np.arange(M, dtype=float) * dt
    expected_ends = (np.arange(M, dtype=float) + 1.0) * dt
    tol = 1e-9
    exact_grid = (
        len(df) == M
        and np.allclose(starts, expected_starts, atol=tol, rtol=0.0)
        and np.allclose(ends, expected_ends, atol=tol, rtol=0.0)
    )
    if not exact_grid:
        src_dt = float(np.median(ends - starts)) if len(df) else float("nan")
        raise ValueError(
            "Phase-I/P2 control-grid mismatch: lossy midpoint resampling is disabled. "
            f"Phase-I seed has {len(df)} intervals (median dt={src_dt:.9g}s), while P2 expects "
            f"{M} intervals (dt_control={dt:.9g}s). Set algorithm.phase1.controller_dt_s equal "
            "to algorithm.p2_scp.dt_control_s and regenerate/reuse a matching Phase-I seed."
        )
    U = U0.copy()

    _write_p2_seed_csv(U, p2_cfg, out_seed)
    return U


def _replay_p2(U: np.ndarray, p2_cfg: dict[str, Any]):
    flight = _load_module("trajectory_manager_p2_flight_replay", P2_ROOT / "p2" / "flight.py")
    return flight.Integrator(p2_cfg).run(U, False)


def _terminal_repairability(rep, p2_cfg: dict[str, Any], phase_metrics: dict[str, Any]) -> dict[str, Any]:
    """Classify whether a TRUE-BEMT replay is strict or locally repairable.

    The repair envelope is an initializer contract only.  Final acceptance still
    requires the original P2 endpoint position and terminal-speed constraints.
    """
    sc, f, p2 = p2_cfg["scenario"], p2_cfg["flight"], p2_cfg["p2"]
    st = dict(rep.stats)
    pos = float(st["terminal_pos_error"])
    speed = float(st["terminal_speed"])
    strict_pos = float(p2.get("endpoint_tol_m", 0.05))
    strict_speed = float(f["terminal_speed_max"])
    repair_pos = float(p2.get("repair_max_trigger_error_m", max(3.0, strict_pos)))
    repair_speed = float(phase_metrics.get("repairable_terminal_speed_limit_m_s", strict_speed))
    path_ok = bool(
        np.all(np.isfinite(np.asarray(rep.fine, dtype=float)))
        and float(st["alt_min"]) >= float(f["Hmin"]) - 1e-8
        and float(st["roll_abs_max"]) <= float(f["phi_max"]) + 1e-8
        and float(st["pitch_abs_max"]) <= float(f["theta_max"]) + 1e-8
        and float(st["rotor_min"]) >= -1e-8
        and float(st["rotor_max"]) <= float(f["omega_max"]) + 1e-8
        and float(rep.Eprop) <= float(sc["Emax"]) + 1e-8
    )
    strict = path_ok and pos <= strict_pos + 1e-9 and speed <= strict_speed + 1e-9
    repairable = path_ok and pos <= repair_pos + 1e-9 and speed <= repair_speed + 1e-9
    return {
        "strict": bool(strict), "repairable": bool(repairable), "path_ok": bool(path_ok),
        "terminal_position_error_m": pos, "terminal_speed_m_s": speed,
        "strict_position_limit_m": strict_pos, "strict_speed_limit_m_s": strict_speed,
        "repairable_position_limit_m": repair_pos, "repairable_speed_limit_m_s": repair_speed,
    }


def _pre_p1_restore_terminal(U: np.ndarray, rep, p2_cfg: dict[str, Any],
                             phase_metrics: dict[str, Any], validation_cfg: dict[str, Any]):
    """Repair a small endpoint position/speed defect before service precheck/P1.

    This is deliberately service-independent: it uses only the TRUE-BEMT flight
    model and the existing joint position/speed endpoint QP.  After restoration,
    the normal service precheck is run on the repaired trajectory, so P1 never
    sees a flight-infeasible initializer merely because Phase-I stopped inside
    the local P2 restoration basin.
    """
    initial = _terminal_repairability(rep, p2_cfg, phase_metrics)
    report = {"mode": "PRE_P1_TRUE_BEMT_JOINT_ENDPOINT_RESTORE", "before": initial, "updates": []}
    if initial["strict"]:
        report.update({"status": "ALREADY_STRICT", "after": initial})
        return np.asarray(U, float).copy(), rep, report
    if not initial["repairable"]:
        report.update({"status": "NOT_REPAIRABLE", "after": initial})
        return np.asarray(U, float).copy(), rep, report

    sys.path.insert(0, str(P2_ROOT))
    try:
        from p2.flight import Integrator
        from p2.endpoint_repair import solve_true_endpoint_repair_qp
    finally:
        if sys.path and sys.path[0] == str(P2_ROOT):
            sys.path.pop(0)

    p2, f = p2_cfg["p2"], p2_cfg["flight"]
    integ = Integrator(p2_cfg)
    scales = np.asarray(p2["scales"], dtype=float)
    current = np.asarray(U, dtype=float).copy()
    current_rep = rep
    max_updates = int(validation_cfg.get(
        "pre_p1_endpoint_restoration_max_iterations",
        p2.get("initial_restoration_max_iterations", 8)))
    cap = float(validation_cfg.get(
        "pre_p1_endpoint_restoration_max_scaled_step",
        p2.get("initial_restoration_max_scaled_step", 0.02)))
    line_search = tuple(float(x) for x in validation_cfg.get(
        "pre_p1_endpoint_restoration_line_search",
        p2.get("initial_restoration_line_search", [1.0, 0.5, 0.25, 0.125, 0.0625])))

    def violation(info: dict[str, Any]) -> float:
        pos_den = max(info["repairable_position_limit_m"] - info["strict_position_limit_m"], 1e-9)
        spd_den = max(info["repairable_speed_limit_m_s"] - info["strict_speed_limit_m_s"], 1e-9)
        return (max(0.0, info["terminal_position_error_m"] - info["strict_position_limit_m"]) / pos_den
                + max(0.0, info["terminal_speed_m_s"] - info["strict_speed_limit_m_s"]) / spd_den)

    for it in range(max_updates):
        before = _terminal_repairability(current_rep, p2_cfg, phase_metrics)
        if before["strict"]:
            break
        local = integ.run(current, True, guard_paths=True)
        dU, qp = solve_true_endpoint_repair_qp(
            local, p2_cfg, scales, local.Eprop, cap,
            event_callback=None, adjoint_rows=None,
            enforce_propulsion_improvement=False)
        entry = {"iteration": it + 1, "before": before, "qp": qp}
        if dU is None:
            entry["status"] = "QP_FAILED"
            report["updates"].append(entry)
            current_rep = local
            break

        base_v = violation(before)
        best = None
        for gamma in line_search:
            if not (0.0 < gamma <= 1.0):
                continue
            try:
                candU = current + gamma * np.asarray(dU, dtype=float)
                cand = integ.run(candU, False, guard_paths=True)
                info = _terminal_repairability(cand, p2_cfg, phase_metrics)
                if not info["repairable"]:
                    continue
                score = (violation(info), info["terminal_position_error_m"], info["terminal_speed_m_s"])
                if info["strict"] or score[0] < base_v - 1e-5:
                    if best is None or score < best[0]:
                        best = (score, gamma, candU, cand, info)
            except Exception as exc:
                entry.setdefault("trial_errors", []).append({"gamma": gamma, "error": f"{type(exc).__name__}: {str(exc)[:220]}"})
        if best is None:
            entry["status"] = "NO_TRUE_REPLAY_PROGRESS"
            report["updates"].append(entry)
            current_rep = local
            break
        _, gamma, current, current_rep, after = best
        entry.update({"status": "ACCEPTED", "gamma": float(gamma), "after": after})
        report["updates"].append(entry)
        if after["strict"]:
            break

    final = _terminal_repairability(current_rep, p2_cfg, phase_metrics)
    report.update({"status": "RESTORED_STRICT" if final["strict"] else "RESTORATION_INCOMPLETE", "after": final})
    return current, current_rep, report


def _scheduler_trajectory_from_replay(rep, p2_cfg: dict[str, Any], out_csv: Path) -> pd.DataFrame:
    sc, p2 = p2_cfg["scenario"], p2_cfg["p2"]
    N, delta, dt = int(sc["N"]), float(sc["delta"]), float(p2["dt_control"])
    times = np.arange(N + 1, dtype=float) * delta
    idx_float = times / dt
    idx = np.rint(idx_float).astype(int)
    if np.max(np.abs(idx_float - idx)) > 1e-9:
        raise ValueError("Scheduler times do not align with P2 control boundaries")
    if idx[-1] > len(rep.boundary) - 1:
        raise ValueError("P2 replay is shorter than the scheduler horizon")
    x = np.asarray(rep.boundary)[idx]
    out = pd.DataFrame({
        "n": np.arange(N + 1, dtype=int), "t_s": times,
        "x_m": x[:, 0], "y_m": x[:, 1], "z_m": x[:, 2],
        "phi_rad": x[:, 6], "theta_rad": x[:, 7], "psi_rad": x[:, 8],
    })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def _p2_replay_validation(rep, p2_cfg: dict[str, Any], phase_metrics: dict[str, Any], validation_cfg: dict[str, Any]) -> dict[str, Any]:
    sc, f, p2 = p2_cfg["scenario"], p2_cfg["flight"], p2_cfg["p2"]
    fine = np.asarray(rep.fine, dtype=float)
    stats = dict(rep.stats)
    terminal_error = float(stats["terminal_pos_error"])
    terminal_speed = float(stats["terminal_speed"])
    strict_tol = float(validation_cfg.get("terminal_position_tol_m", p2.get("endpoint_tol_m", 0.05)))
    strict_speed = float(f["terminal_speed_max"])
    repairable_tol = float(p2.get("repair_max_trigger_error_m", max(3.0, strict_tol)))
    repairable_speed = float(phase_metrics.get("repairable_terminal_speed_limit_m_s", strict_speed))
    path_checks = {
        "phase1_generator_seed_usable": bool(phase_metrics.get("phase1_seed_usable_for_p2", phase_metrics.get("flight_phase1_feasible", False))),
        "finite_state": bool(np.all(np.isfinite(fine))),
        "minimum_altitude": float(np.min(fine[:, 2])) >= float(f["Hmin"]) - 1e-6,
        "roll_bound": float(np.max(np.abs(fine[:, 6]))) <= float(f["phi_max"]) + 1e-6,
        "pitch_bound": float(np.max(np.abs(fine[:, 7]))) <= float(f["theta_max"]) + 1e-6,
        "rotor_speed_bound": float(stats["rotor_max"]) <= float(f["omega_max"]) + 1e-6,
        "propulsion_energy_alone_below_Emax": float(rep.Eprop) <= float(sc["Emax"]),
    }
    endpoint_checks = {
        "terminal_position_repairable": terminal_error <= repairable_tol + 1e-9,
        "terminal_speed_repairable": terminal_speed <= repairable_speed + 1e-9,
    }
    checks = {**path_checks, **endpoint_checks}
    joint_seed_ok = bool(all(checks.values()))
    strict_terminal_ok = bool(terminal_error <= strict_tol + 1e-9 and terminal_speed <= strict_speed + 1e-9)
    if strict_terminal_ok:
        endpoint_status = "STRICT_OK"
    elif joint_seed_ok:
        endpoint_status = "P2_ENDPOINT_REPAIR_REQUIRED"
    else:
        endpoint_status = "UNREPAIRABLE"
    return {
        "hard_checks": checks,
        # Backward-compatible key: for the joint initializer this means the
        # replay is acceptable either strictly or inside the declared local
        # P2 restoration basin. Final P2 acceptance remains strict.
        "hard_flight_replay_ok": joint_seed_ok,
        "joint_seed_replay_ok": joint_seed_ok,
        "strict_terminal_ok": strict_terminal_ok,
        "endpoint_status": endpoint_status,
        "terminal_position_error_m": terminal_error,
        "strict_terminal_position_tol_m": strict_tol,
        "p2_repairable_position_error_m": repairable_tol,
        "terminal_speed_m_s": terminal_speed,
        "strict_terminal_speed_limit_m_s": strict_speed,
        "p2_repairable_speed_limit_m_s": repairable_speed,
        "minimum_altitude_m": float(stats["alt_min"]),
        "maximum_abs_roll_rad": float(stats["roll_abs_max"]),
        "maximum_abs_pitch_rad": float(stats["pitch_abs_max"]),
        "maximum_rotor_speed_rad_s": float(stats["rotor_max"]),
        "propulsion_energy_J": float(rep.Eprop),
    }

def _trajectory_consistency(cache_dir: Path, rep, p2_cfg: dict[str, Any], tol_m: float) -> dict[str, Any]:
    source = cache_dir / "initial_trajectory.csv"
    if not source.exists():
        return {"available": False, "ok": True, "max_position_error_m": None, "tolerance_m": tol_m}
    df = pd.read_csv(source)
    needed = {"t_s", "x_m", "y_m", "z_m"}
    if not needed.issubset(df.columns):
        return {"available": True, "ok": False, "reason": "cached initial_trajectory.csv missing columns", "tolerance_m": tol_m}
    dt = float(p2_cfg["p2"]["dt_control"])
    t = np.arange(len(rep.boundary), dtype=float) * dt
    q_cached = np.column_stack([np.interp(t, df["t_s"], df[c]) for c in ("x_m", "y_m", "z_m")])
    err = np.linalg.norm(q_cached - np.asarray(rep.boundary)[:, :3], axis=1)
    maxerr = float(np.max(err))
    return {"available": True, "ok": maxerr <= tol_m, "max_position_error_m": maxerr,
            "mean_position_error_m": float(np.mean(err)), "tolerance_m": tol_m}


def _service_precheck(p1_cfg_path: Path, scheduler_csv: Path, validation_cfg: dict[str, Any]) -> dict[str, Any]:
    # Analytic sensing-only/communication-only necessary-condition check.  It deliberately
    # avoids the joint SOCP so the same expensive table is not built twice before P1.
    sys.path.insert(0, str(P1_ROOT))
    try:
        from isac.config import ISACConfig
        from isac.trajectory import load_scheduler_trajectory
        from isac.channel import build_isac_channels
        from isac.rates import radar_information_rate_bps, communication_rate_bps
    finally:
        if sys.path and sys.path[0] == str(P1_ROOT):
            sys.path.pop(0)

    raw = _read_yaml(p1_cfg_path)
    cfg = ISACConfig.from_yaml(p1_cfg_path)
    sc = raw["scenario"]
    N, delta, K = int(sc["N"]), float(sc["delta_s"]), int(sc["K"])
    traj = load_scheduler_trajectory(scheduler_csv, N, delta)
    bs = np.asarray(sc["bs_m"], dtype=float)
    targets = np.asarray(sc["targets_m"], dtype=float)
    D = np.asarray(sc["D_bits"], dtype=float)
    sensing_slot_bits = radar_information_rate_bps(cfg.gamma_s_base, cfg) * delta
    comm_slot_bits = communication_rate_bps(cfg.gamma_c_base, cfg) * delta

    sense_feasible = np.zeros((N, K), dtype=bool)
    comm_feasible = np.zeros(N, dtype=bool)
    sense_power = np.full((N, K), np.inf)
    comm_power = np.full(N, np.inf)
    for n in range(N):
        ch = build_isac_channels(traj.q_m[n], traj.euler_rad[n], bs, targets, cfg)
        hnorm = float(np.vdot(ch.h_b, ch.h_b).real)
        if hnorm > 0:
            comm_power[n] = cfg.gamma_c_base * cfg.sigma_b2_w / hnorm
            comm_feasible[n] = comm_power[n] <= cfg.p_res_w * (1.0 + 1e-8)
        for k, g in enumerate(ch.g_targets):
            gnorm = float(np.vdot(g, g).real)
            if gnorm > 0:
                sense_power[n, k] = cfg.gamma_s_base * cfg.sigma_s2_w / gnorm
                sense_feasible[n, k] = sense_power[n, k] <= cfg.p_res_w * (1.0 + 1e-8)

    per_target = []
    all_have = True
    all_envelope = True
    for k in range(K):
        slots = int(sense_feasible[:, k].sum())
        envelope = float(slots * sensing_slot_bits)
        has = slots > 0
        enough = envelope + 1e-6 >= float(D[k])
        all_have &= has
        all_envelope &= enough
        per_target.append({
            "target": k + 1, "feasible_sensing_only_slots": slots,
            "sensing_bits_per_base_qos_slot": float(sensing_slot_bits),
            "sensing_only_envelope_bits": envelope, "task_bits": float(D[k]),
            "has_sensing_opportunity": bool(has), "envelope_ge_task": bool(enough),
            "minimum_required_power_W": float(np.min(sense_power[:, k])),
        })

    require_op = bool(validation_cfg.get("require_each_target_sensing_opportunity", True))
    require_env = bool(validation_cfg.get("require_sensing_envelope_ge_task", True))
    ok = ((not require_op) or all_have) and ((not require_env) or all_envelope)
    return {
        "status": "PASS" if ok else "FAIL",
        "necessary_condition_only": True,
        "note": "This analytic precheck is necessary, not sufficient: it checks sensing-only/communication-only base-QoS opportunities but not joint scheduling conflicts or PPO terminal feasibility.",
        "p_res_W": float(cfg.p_res_w),
        "communication_feasible_slots": int(comm_feasible.sum()),
        "communication_base_qos_bits_per_feasible_slot": float(comm_slot_bits),
        "minimum_communication_required_power_W": float(np.min(comm_power)),
        "targets": per_target,
        "all_targets_have_sensing_opportunity": bool(all_have),
        "all_target_sensing_envelopes_ge_task": bool(all_envelope),
        "validation_passed": bool(ok),
    }


def _generate_cache(cache_dir: Path, phase_cfg: Path, generation_signature: str, K: int) -> None:
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=cache_dir.name + "_tmp_", dir=str(cache_dir.parent)))
    try:
        _phase_generator(phase_cfg, tmp)
        required = ["initial_control_seed_highres.csv", "initial_trajectory.csv", "initial_trajectory_metrics.json"]
        missing = [name for name in required if not (tmp / name).exists()]
        if missing:
            raise RuntimeError(f"Phase-I generator did not produce required artifacts: {missing}")
        _save_json(tmp / "cache_manifest.json", {
            "schema": "initial-trajectory-cache-v2", "K": int(K),
            "trajectory_generation_signature": generation_signature,
            "generator": "Phase12/scripts/generate_initial_trajectory.py",
        })
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        os.replace(tmp, cache_dir)
    except Exception as exc:
        # Preserve failed Phase-I artifacts/logs for diagnosis instead of deleting the
        # temporary directory named in the exception.  A later run creates a new tmp
        # directory, so keeping this one cannot contaminate a successful cache entry.
        try:
            (tmp / "FAILED_GENERATION.txt").write_text(
                f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
            )
        except Exception:
            pass
        raise RuntimeError(
            f"Phase-I cache generation failed; diagnostic directory preserved at {tmp}: {exc}"
        ) from exc


def ensure_initial_trajectory(
    *, p1_cfg_path: str | Path, p2_cfg_path: str | Path, phase_cfg_path: str | Path,
    config_manifest_path: str | Path, global_config_path: str | Path,
    cache_root: str | Path, experiment_initial_dir: str | Path,
    force_regenerate: bool = False,
) -> dict[str, Any]:
    p1_cfg_path, p2_cfg_path = Path(p1_cfg_path).resolve(), Path(p2_cfg_path).resolve()
    phase_cfg_path, config_manifest_path = Path(phase_cfg_path).resolve(), Path(config_manifest_path).resolve()
    global_config_path = Path(global_config_path).resolve()
    cache_root, exp_dir = Path(cache_root).resolve(), Path(experiment_initial_dir).resolve()
    exp_dir.mkdir(parents=True, exist_ok=True)

    cfg_manifest = _read_json(config_manifest_path)
    signatures = cfg_manifest["signatures"]
    generation_sig = str(signatures["trajectory_generation_signature"])
    K = int(cfg_manifest["derived"]["K"])
    cache_dir = cache_root / f"K{K}_{generation_sig[:12]}"
    global_cfg = _read_yaml(global_config_path)
    validation_cfg = global_cfg.get("trajectory_validation", {}) or {}

    generated = False
    if force_regenerate or not cache_dir.exists():
        _generate_cache(cache_dir, phase_cfg_path, generation_sig, K)
        generated = True
    else:
        man = cache_dir / "cache_manifest.json"
        if not man.exists() or _read_json(man).get("trajectory_generation_signature") != generation_sig:
            _generate_cache(cache_dir, phase_cfg_path, generation_sig, K)
            generated = True

    attempts = 0
    while True:
        attempts += 1
        p2_cfg = _read_json(p2_cfg_path)
        phase_metrics = _read_json(cache_dir / "initial_trajectory_metrics.json")
        effective_seed = exp_dir / "initial_control_seed_highres.csv"
        U = _resample_seed(cache_dir / "initial_control_seed_highres.csv", p2_cfg, effective_seed)
        rep_raw = _replay_p2(U, p2_cfg)
        # First prove that the cache/P2 interface reproduces the Phase-I trajectory.
        # Any intentional endpoint restoration happens only after this check, so the
        # consistency audit is not confused with a legitimate control correction.
        consistency = _trajectory_consistency(cache_dir, rep_raw, p2_cfg, float(validation_cfg.get("replay_position_consistency_tol_m", 0.2)))
        pre_restore_enabled = bool(validation_cfg.get("pre_p1_endpoint_restoration_enabled", False))
        if pre_restore_enabled:
            U, rep, pre_p1_restoration = _pre_p1_restore_terminal(U, rep_raw, p2_cfg, phase_metrics, validation_cfg)
            if pre_p1_restoration["status"] == "RESTORED_STRICT":
                _write_p2_seed_csv(U, p2_cfg, effective_seed)
            restoration_gate = pre_p1_restoration["status"] in ("ALREADY_STRICT", "RESTORED_STRICT")
        else:
            U, rep = U, rep_raw
            pre_p1_restoration = {
                "mode": "DEFER_TO_P2_INITIAL_RESTORATION",
                "status": "DEFERRED_TO_P2",
                "reason": "Avoid duplicating the expensive full endpoint-sensitivity solve before P1; P1 uses scheduler geometry, while P2 performs the strict joint position/speed restoration before SCP.",
                "before": _terminal_repairability(rep_raw, p2_cfg, phase_metrics),
            }
            restoration_gate = True
        scheduler_csv = exp_dir / "trajectory_at_scheduler_grid.csv"
        _scheduler_trajectory_from_replay(rep, p2_cfg, scheduler_csv)
        replay_validation = _p2_replay_validation(rep, p2_cfg, phase_metrics, validation_cfg)
        service = _service_precheck(p1_cfg_path, scheduler_csv, validation_cfg)
        overall_ok = bool(restoration_gate and replay_validation["hard_flight_replay_ok"] and consistency["ok"] and service["validation_passed"])

        report = {
            "schema": "initial-trajectory-validation-v1",
            "status": "PASS" if overall_ok else "FAIL",
            "cache_dir": str(cache_dir), "cache_hit": not generated,
            "generation_signature": generation_sig,
            "service_signature": signatures["service_signature"],
            "scheduler_signature": signatures["scheduler_signature"],
            "phase1_metrics_status": phase_metrics.get("status"),
            "p2_true_bemt_replay": replay_validation,
            "cache_vs_p2_replay_consistency": consistency,
            "pre_p1_endpoint_restoration": pre_p1_restoration,
            "service_precheck": service,
            "validation_attempt": attempts,
        }
        _save_json(exp_dir / "initial_trajectory_validation.json", report)
        _save_json(exp_dir / "initial_trajectory_metrics.json", {
            "status": "JOINT_INITIAL_TRUE_BEMT_REPLAY_VALIDATED" if overall_ok else "JOINT_INITIAL_TRUE_BEMT_REPLAY_INVALID",
            "propulsion_energy_J": float(rep.Eprop),
            "terminal_position_error_m": replay_validation["terminal_position_error_m"],
            "terminal_speed_m_s": replay_validation["terminal_speed_m_s"],
            "minimum_altitude_m": replay_validation["minimum_altitude_m"],
            "maximum_abs_roll_rad": replay_validation["maximum_abs_roll_rad"],
            "maximum_abs_pitch_rad": replay_validation["maximum_abs_pitch_rad"],
            "endpoint_status": replay_validation["endpoint_status"],
            "pre_p1_endpoint_restoration_status": pre_p1_restoration["status"],
            "source_seed": str(effective_seed),
            "source_cache": str(cache_dir),
        })
        # Save P2 replay boundary for audit.
        dt = float(p2_cfg["p2"]["dt_control"])
        names = ["x_m","y_m","z_m","vx_m_s","vy_m_s","vz_m_s","phi_rad","theta_rad","psi_rad","phi_dot","theta_dot","psi_dot","Eprop_J"]
        replay_df = pd.DataFrame(np.asarray(rep.boundary), columns=names)
        replay_df.insert(0, "time_s", np.arange(len(replay_df), dtype=float) * dt)
        replay_df.to_csv(exp_dir / "initial_p2_true_bemt_replay.csv", index=False)

        # Copy generator provenance artifacts into the experiment without making them authoritative.
        for name in ("initial_trajectory.csv", "initial_trajectory_metrics.json", "phase1_report.md",
                     "initial_trajectory_topdown.png", "initial_trajectory_constraints.png", "cache_manifest.json"):
            src = cache_dir / name
            if src.exists():
                dst_name = "phase1_" + name if name != "cache_manifest.json" else "phase1_cache_manifest.json"
                _atomic_copy(src, exp_dir / dst_name)

        if overall_ok:
            return {
                "status": "PASS", "cache_dir": str(cache_dir), "cache_hit": not generated,
                "p2_seed": str(effective_seed), "p1_trajectory": str(scheduler_csv),
                "p1_metrics": str(exp_dir / "initial_trajectory_metrics.json"),
                "validation_report": str(exp_dir / "initial_trajectory_validation.json"),
                "propulsion_energy_J": float(rep.Eprop),
                "endpoint_status": replay_validation["endpoint_status"],
            }

        can_regen = bool(validation_cfg.get("regenerate_once_on_validation_failure", True)) and attempts == 1 and not force_regenerate
        if can_regen:
            _generate_cache(cache_dir, phase_cfg_path, generation_sig, K)
            generated = True
            continue
        raise RuntimeError(
            "Initial trajectory validation failed after generation/cache validation. "
            f"Inspect {exp_dir/'initial_trajectory_validation.json'}"
        )
