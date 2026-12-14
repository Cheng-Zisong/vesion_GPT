from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

from config_tools.resolver import resolve_effective_configs, load_global_config
from config_tools.trajectory_manager import ensure_initial_trajectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
P1_ROOT = ROOT / "P1"
P2_ROOT = ROOT / "P2"


def _json_default(x: Any):
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    raise TypeError(type(x).__name__)


def save_json(path: Path, obj: Any) -> None:
    """Atomically write JSON so Ctrl+C cannot leave a half-written metadata file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def timestamp_dir(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = base / stem
    i = 1
    while p.exists():
        p = base / f"{stem}_{i:02d}"
        i += 1
    p.mkdir(parents=True, exist_ok=False)
    return p


def _subprocess_env(threads: int | None) -> dict[str, str] | None:
    if threads is None:
        return None
    env = os.environ.copy()
    t = str(max(1, int(threads)))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = t
    return env


def run_and_tee(cmd: list[str], cwd: Path, log_path: Path, prefix: str, dry_run: bool = False, threads: int | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    printable = subprocess.list2cmdline(cmd)
    print(f"[{prefix}] command: {printable}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"cwd={cwd}\ncommand={printable}\n\n")
        if dry_run:
            log.write("DRY RUN: command not executed.\n")
            return
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=_subprocess_env(threads),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[{prefix}] {line}", end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"{prefix} failed with exit code {rc}; see {log_path}")


def _load_p2_flight_module():
    # Import only the P2 flight model; no CVXPY dependency is required here.
    mod_path = P2_ROOT / "p2" / "flight.py"
    spec = importlib.util.spec_from_file_location("joint_p2_flight", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_p1_trajectory_from_p2_csv(p2_trajectory_csv: Path, out_csv: Path) -> None:
    df = pd.read_csv(p2_trajectory_csv)
    required = ["time_s", "x_m", "y_m", "z_m", "phi_rad", "theta_rad", "psi_rad"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"P2 trajectory missing columns: {missing}")
    out = pd.DataFrame({
        "n": np.arange(len(df), dtype=int),
        "t_s": df["time_s"].to_numpy(float),
        "x_m": df["x_m"].to_numpy(float),
        "y_m": df["y_m"].to_numpy(float),
        "z_m": df["z_m"].to_numpy(float),
        "phi_rad": df["phi_rad"].to_numpy(float),
        "theta_rad": df["theta_rad"].to_numpy(float),
        "psi_rad": df["psi_rad"].to_numpy(float),
    })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)


def write_metrics_from_p2_summary(p2_summary: dict, out_json: Path) -> None:
    final = p2_summary["final"]
    fs = final.get("flight_stats", {})
    payload = {
        "status": "JOINT_OUTER_LOOP_P2_TRAJECTORY",
        "propulsion_energy_J": float(final["E_prop_J"]),
        "terminal_position_error_m": float(final.get("terminal_pos_error_m", math.nan)),
        "terminal_speed_m_s": float(final.get("terminal_speed_m_s", math.nan)),
        "minimum_altitude_m": float(fs.get("alt_min", math.nan)),
        "maximum_abs_roll_rad": float(fs.get("roll_abs_max", math.nan)),
        "maximum_abs_pitch_rad": float(fs.get("pitch_abs_max", math.nan)),
        "source": "previous P2 final trajectory",
    }
    save_json(out_json, payload)


def build_initial_p1_inputs(p2_config: Path, p2_seed: Path, p1_round_dir: Path) -> tuple[Path, Path, float]:
    cfg = load_json(p2_config)
    seed = pd.read_csv(p2_seed)
    controls = seed[["u1", "u2", "u3", "u4"]].to_numpy(float)
    if controls.shape != (int(cfg["p2"]["M"]), 4):
        raise ValueError(f"Initial P2 seed shape {controls.shape} does not match ({cfg['p2']['M']},4)")
    flight = _load_p2_flight_module()
    rep = flight.Integrator(cfg).run(controls, False)
    dt = float(cfg["p2"]["dt_control"])
    x = np.asarray(rep.boundary, dtype=float)
    traj_path = p1_round_dir / "input_trajectory.csv"
    traj = pd.DataFrame({
        "n": np.arange(len(x), dtype=int),
        "t_s": np.arange(len(x), dtype=float) * dt,
        "x_m": x[:, 0], "y_m": x[:, 1], "z_m": x[:, 2],
        "phi_rad": x[:, 6], "theta_rad": x[:, 7], "psi_rad": x[:, 8],
    })
    traj.to_csv(traj_path, index=False)
    metrics_path = p1_round_dir / "input_trajectory_metrics.json"
    stats = dict(rep.stats)
    save_json(metrics_path, {
        "status": "JOINT_OUTER_LOOP_INITIAL_TRUE_BEMT_REPLAY",
        "propulsion_energy_J": float(rep.Eprop),
        "terminal_position_error_m": float(stats.get("terminal_pos_error", math.nan)),
        "terminal_speed_m_s": float(stats.get("terminal_speed", math.nan)),
        "minimum_altitude_m": float(stats.get("alt_min", math.nan)),
        "maximum_abs_roll_rad": float(stats.get("roll_abs_max", math.nan)),
        "maximum_abs_pitch_rad": float(stats.get("pitch_abs_max", math.nan)),
        "source_seed": str(p2_seed.resolve()),
    })
    return traj_path, metrics_path, float(rep.Eprop)


def p1_plan_metrics(plan_json: Path, p1_cfg: dict) -> dict[str, float]:
    d = load_json(plan_json)
    completion = np.asarray(d["completion_times_s"], dtype=float)
    avg_t = float(np.mean(completion))
    sc = p1_cfg["scenario"]
    emax = float(sc["Emax_J"])
    mu_e = float(sc["mu_E"])
    mu_t = float(sc["mu_T"])
    horizon = float(sc["T_s"])
    e_prop = float(d["E_prop_J"])
    e_rf = float(d["E_RF_J"])
    e_cpu = float(d["E_U_cmp_J"])
    j_recomputed = mu_e * (e_prop + e_rf + e_cpu) / emax + mu_t * avg_t / horizon
    return {
        "p1_J_reported": float(d["raw_joint_cost"]),
        "p1_J_recomputed": j_recomputed,
        "avg_completion_time_s": avg_t,
        "E_prop_J": e_prop,
        "E_RF_J": e_rf,
        "E_U_cmp_J": e_cpu,
        "E_total_J": e_prop + e_rf + e_cpu,
    }


def compute_joint_after_p2(p1m: dict[str, float], p2_summary: dict, p1_cfg: dict) -> dict[str, float | bool | str]:
    sc = p1_cfg["scenario"]
    final = p2_summary["final"]
    e_prop = float(final["E_prop_J"])
    e_rf = float(final["E_RF_J"])
    e_cpu = float(p1m["E_U_cmp_J"])
    avg_t = float(p1m["avg_completion_time_s"])
    j = (
        float(sc["mu_E"]) * (e_prop + e_rf + e_cpu) / float(sc["Emax_J"])
        + float(sc["mu_T"]) * avg_t / float(sc["T_s"])
    )
    p2_cpu = float(final.get("E_cpu_J", e_cpu))
    fs = final.get("flight_stats", {})
    return {
        "joint_J": float(j),
        "joint_E_total_J": float(e_prop + e_rf + e_cpu),
        "p2_E_prop_J": e_prop,
        "p2_E_RF_J": e_rf,
        "p2_E_cpu_J": p2_cpu,
        "cpu_energy_consistency_abs_J": abs(p2_cpu - e_cpu),
        "p2_feasible": bool(final.get("feasible", False)),
        "p2_terminal_pos_error_m": float(final.get("terminal_pos_error_m", math.nan)),
        "p2_terminal_speed_m_s": float(final.get("terminal_speed_m_s", math.nan)),
        "p2_min_altitude_m": float(final.get("alt_min_m", fs.get("alt_min", fs.get("alt_min_m", math.nan)))),
        "p2_status": str(p2_summary.get("status", "UNKNOWN")),
        "p2_accepted_steps": int(p2_summary.get("accepted", 0)),
    }


def _relative_improvement(old_j: float, new_j: float) -> float:
    return (float(old_j) - float(new_j)) / max(abs(float(old_j)), 1e-12)


def should_use_policy_warm_start(start_mode: str, previous_checkpoint: Path | None) -> bool:
    """Return whether this P1 outer round should load incumbent policy weights.

    The PPO optimizer and RNG are fresh for every invocation in both modes.  Only
    policy parameters are transferred in ``warm_start`` mode.
    """
    if start_mode not in {"warm_start", "cold_each_round"}:
        raise ValueError(f"Unsupported P1 start mode: {start_mode}")
    return bool(start_mode == "warm_start" and previous_checkpoint is not None)


def evaluate_candidate(
    incumbent_j: float | None,
    candidate_j: float,
    *,
    accept_abs_tol: float,
    significant_rel_tol: float,
) -> dict[str, Any]:
    """Decide whether a feasible outer candidate replaces the incumbent.

    Any strict objective improvement larger than ``accept_abs_tol`` is accepted so
    small P2 improvements are not discarded.  Patience, however, is reset only by
    a *significant* relative improvement.  This separates monotone incumbent
    acceptance from the stopping criterion.
    """
    candidate_j = float(candidate_j)
    if incumbent_j is None or not math.isfinite(float(incumbent_j)):
        return {
            "accepted": True,
            "significant": True,
            "relative_improvement": math.inf,
            "reason": "initial_feasible_incumbent",
        }
    incumbent_j = float(incumbent_j)
    rel = _relative_improvement(incumbent_j, candidate_j)
    accepted = candidate_j < incumbent_j - float(accept_abs_tol)
    significant = accepted and rel >= float(significant_rel_tol)
    if not accepted:
        reason = "rejected_not_better_than_incumbent"
    elif significant:
        reason = "accepted_significant_improvement"
    else:
        reason = "accepted_minor_improvement"
    return {
        "accepted": bool(accepted),
        "significant": bool(significant),
        "relative_improvement": float(rel),
        "reason": reason,
    }


def _candidate_j(row: dict[str, Any]) -> float:
    if "candidate_joint_J" in row and pd.notna(row["candidate_joint_J"]):
        return float(row["candidate_joint_J"])
    return float(row["joint_J"])


def annotate_legacy_history(
    history: list[dict[str, Any]], *, accept_abs_tol: float, significant_rel_tol: float
) -> tuple[list[dict[str, Any]], int | None, float | None, int]:
    """Add incumbent fields to old histories produced before incumbent acceptance.

    Legacy raw candidates are replayed in iteration order.  A new strict minimum is
    treated as accepted.  This makes old experiments resumable without pretending
    that a worse late candidate was the current outer state.
    """
    incumbent_j: float | None = None
    incumbent_round: int | None = None
    streak = 0
    out: list[dict[str, Any]] = []
    for src in sorted(history, key=lambda r: int(r["outer_iter"])):
        r = dict(src)
        cand = _candidate_j(r)
        before = incumbent_j
        decision = evaluate_candidate(
            incumbent_j, cand,
            accept_abs_tol=accept_abs_tol,
            significant_rel_tol=significant_rel_tol,
        )
        if decision["accepted"]:
            incumbent_j = cand
            incumbent_round = int(r["outer_iter"])
        if decision["significant"]:
            streak = 0
        elif before is not None:
            streak += 1
        r.setdefault("candidate_joint_J", cand)
        r["accepted"] = bool(decision["accepted"])
        r["significant_improvement"] = bool(decision["significant"])
        r["acceptance_reason"] = str(decision["reason"])
        r["relative_improvement_vs_incumbent"] = float(decision["relative_improvement"])
        r["incumbent_J_before"] = math.nan if before is None else float(before)
        r["incumbent_joint_J"] = float(incumbent_j)
        r["incumbent_round"] = int(incumbent_round)
        r["no_significant_improvement_streak"] = int(streak)
        out.append(r)
    return out, incumbent_round, incumbent_j, streak


def scheduled_sinr_margin_db(
    outer_round: int,
    *,
    init_db: float = 1.5,
    anneal_rounds: int = 15,
    hold_rounds: int = 0,
    explicit_schedule: list[float] | None = None,
) -> float:
    """Return annealed P1 SINR design margin delta_buf^(j) in dB (Paper 20 Section 3.4)."""
    r = max(0, int(outer_round))
    if explicit_schedule:
        idx = min(r, len(explicit_schedule) - 1)
        return max(0.0, float(explicit_schedule[idx]))
    init_val = max(0.0, float(init_db))
    if init_val <= 0.0 or int(anneal_rounds) <= 0:
        return 0.0
    h = max(0, int(hold_rounds))
    if r <= h:
        return init_val
    eff_r = r - h
    if eff_r >= int(anneal_rounds):
        return 0.0
    return float(init_val * (1.0 - float(eff_r) / float(anneal_rounds)))


def scheduled_robust_angle_deg(
    outer_round: int,
    *,
    init_deg: float = 0.0,
    anneal_rounds: int = 15,
    hold_rounds: int = 0,
) -> float:
    """Return annealed P1 broad-null perturbation radius in degrees."""
    return scheduled_sinr_margin_db(
        outer_round,
        init_db=init_deg,
        anneal_rounds=anneal_rounds,
        hold_rounds=hold_rounds,
    )


def refresh_incumbent_snapshot(
    joint_dir: Path,
    *,
    outer: int,
    p1_dir: Path,
    p2_dir: Path,
    incumbent_j: float,
    checkpoint_path: Path | None = None,
    plan_csv: Path | None = None,
    plan_json: Path | None = None,
    plan_npz: Path | None = None,
) -> dict[str, str]:
    """Atomically refresh the small set of artifacts needed for rollback/resume."""
    inc = joint_dir / "incumbent"
    inc.mkdir(parents=True, exist_ok=True)
    resolved_plan_csv = plan_csv if plan_csv is not None else p1_dir / "p1_plan_best.csv"
    resolved_plan_npz = (
        plan_npz if plan_npz is not None
        else resolved_plan_csv.with_suffix(".npz")
    )
    sources = {
        "ppo_final.pt": (checkpoint_path if checkpoint_path is not None else p1_dir / "checkpoints" / "ppo_final.pt"),
        "p1_plan_best.csv": resolved_plan_csv,
        "p1_plan_best.json": (plan_json if plan_json is not None else p1_dir / "p1_plan_best.json"),
        "p1_plan_best.npz": resolved_plan_npz,
        "p2_final_controls.csv": p2_dir / "p2_final_controls.csv",
        "p2_final_trajectory.csv": p2_dir / "p2_final_trajectory.csv",
        "p2_summary.json": p2_dir / "p2_summary.json",
    }
    missing = [str(v) for v in sources.values() if not v.exists()]
    if missing:
        raise RuntimeError(f"Cannot snapshot incumbent; missing artifacts: {missing}")
    for name, src in sources.items():
        atomic_copy(src, inc / name)
    state = {
        "incumbent_round": int(outer),
        "incumbent_joint_J": float(incumbent_j),
        "updated_at_local": datetime.now().astimezone().isoformat(),
        "source_p1_dir": str(p1_dir.resolve()),
        "source_p2_dir": str(p2_dir.resolve()),
        "checkpoint": str((inc / "ppo_final.pt").resolve()),
        "plan_csv": str((inc / "p1_plan_best.csv").resolve()),
        "plan_json": str((inc / "p1_plan_best.json").resolve()),
        "plan_npz": str((inc / "p1_plan_best.npz").resolve()),
        "p2_controls": str((inc / "p2_final_controls.csv").resolve()),
        "p2_trajectory": str((inc / "p2_final_trajectory.csv").resolve()),
        "p2_summary": str((inc / "p2_summary.json").resolve()),
    }
    save_json(joint_dir / "incumbent_state.json", state)
    return state


def _resolve_round_incumbent_sources(
    experiment: Path,
    outer: int,
    history: list[dict[str, Any]] | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Return (checkpoint_path, plan_csv, plan_json, plan_npz) for an accepted round.

    When the round was accepted via ``plan_carryover``, its accepted plan lives in
    ``p1_plan_carryover.{csv,json,npz}`` (not ``p1_plan_best.*``, which holds the
    rejected re-optimized P1 candidate) and its PPO policy checkpoint comes from
    the most recent accepted non-carryover round.
    """
    p1_dir = experiment / "P1" / f"iter_{int(outer):02d}"
    inc_row = None
    if history:
        for row in history:
            if int(row.get("outer_iter", -1)) == int(outer):
                inc_row = row
                break
    is_carryover = (
        inc_row is not None
        and str(inc_row.get("candidate_selection_source", "")).strip() == "plan_carryover"
    )
    carry_csv = p1_dir / "p1_plan_carryover.csv"
    carry_json = p1_dir / "p1_plan_carryover.json"
    carry_npz = p1_dir / "p1_plan_carryover.npz"
    if is_carryover and carry_csv.exists() and carry_json.exists() and carry_npz.exists():
        plan_csv = carry_csv
        plan_json = carry_json
        plan_npz = carry_npz
        checkpoint_path = p1_dir / "checkpoints" / "ppo_final.pt"
        if history:
            for row in reversed(history):
                r_iter = int(row.get("outer_iter", -1))
                if r_iter >= int(outer):
                    continue
                if bool(row.get("accepted", False)) and str(row.get("candidate_selection_source", "")).strip() != "plan_carryover":
                    cand_ckpt = experiment / "P1" / f"iter_{r_iter:02d}" / "checkpoints" / "ppo_final.pt"
                    if cand_ckpt.exists():
                        checkpoint_path = cand_ckpt
                        break
        return checkpoint_path, plan_csv, plan_json, plan_npz
    return (
        p1_dir / "checkpoints" / "ppo_final.pt",
        p1_dir / "p1_plan_best.csv",
        p1_dir / "p1_plan_best.json",
        p1_dir / "p1_plan_best.npz",
    )


def snapshot_incumbent_from_round(
    experiment: Path,
    joint_dir: Path,
    outer: int,
    incumbent_j: float,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    ckpt_path, plan_csv, plan_json, plan_npz = _resolve_round_incumbent_sources(
        experiment, int(outer), history=history
    )
    return refresh_incumbent_snapshot(
        joint_dir,
        outer=int(outer),
        p1_dir=experiment / "P1" / f"iter_{int(outer):02d}",
        p2_dir=experiment / "P2" / f"iter_{int(outer):02d}",
        incumbent_j=float(incumbent_j),
        checkpoint_path=ckpt_path,
        plan_csv=plan_csv,
        plan_json=plan_json,
        plan_npz=plan_npz,
    )


def save_history(
    history: list[dict[str, Any]],
    joint_dir: Path,
    settings: dict[str, Any],
    *,
    run_status: str | None = None,
) -> None:
    joint_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    atomic_to_csv(df, joint_dir / "joint_history.csv")

    target = int(settings["outer_iterations"])
    if history:
        last = history[-1]
        if "incumbent_joint_J" in last and pd.notna(last["incumbent_joint_J"]):
            inc_j = float(last["incumbent_joint_J"])
            inc_round = int(last["incumbent_round"])
        else:
            best = min(history, key=_candidate_j)
            inc_j = _candidate_j(best)
            inc_round = int(best["outer_iter"])
        if run_status is None:
            run_status = "RUNNING" if len(history) < target else "COMPLETED_MAX_ITERATIONS"
        summary = {
            "status": run_status,
            "settings": settings,
            "completed_outer_iterations": len(history),
            "incumbent_round": inc_round,
            "best_round": inc_round,
            "best_joint_J": inc_j,
            "incumbent_joint_J": inc_j,
            "latest_candidate_joint_J": _candidate_j(last),
            "latest_candidate_accepted": bool(last.get("accepted", True)),
            "no_significant_improvement_streak": int(last.get("no_significant_improvement_streak", 0)),
            "latest_row": last,
        }
    else:
        summary = {
            "status": run_status or "NOT_STARTED",
            "settings": settings,
            "completed_outer_iterations": 0,
        }
    save_json(joint_dir / "joint_summary.json", summary)

    if not history:
        return
    x = np.asarray([int(r["outer_iter"]) for r in history])
    y_candidate = np.asarray([_candidate_j(r) for r in history], dtype=float)
    y_p1 = np.asarray([float(r["p1_J_recomputed"]) for r in history], dtype=float)
    if all("incumbent_joint_J" in r and pd.notna(r["incumbent_joint_J"]) for r in history):
        y_inc = np.asarray([float(r["incumbent_joint_J"]) for r in history], dtype=float)
    else:
        y_inc = np.minimum.accumulate(y_candidate)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.plot(x, y_p1, marker="o", linewidth=1.0, alpha=0.55, label="After P1 candidate")
    ax.plot(x, y_candidate, marker="s", linewidth=1.2, alpha=0.70, label="After P2 candidate")
    ax.plot(x, y_inc, marker="D", linewidth=2.5, label="Accepted incumbent J")
    rejected_x = [int(r["outer_iter"]) for r in history if not bool(r.get("accepted", True))]
    rejected_y = [_candidate_j(r) for r in history if not bool(r.get("accepted", True))]
    if rejected_x:
        ax.scatter(rejected_x, rejected_y, marker="x", s=48, label="Rejected candidate")
    ax.set_xlabel("Outer candidate iteration")
    ax.set_ylabel("Joint objective J")
    ax.set_title("P1-P2 incumbent convergence")
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(joint_dir / "joint_J_convergence.png", dpi=200)
    plt.close(fig)

    # Dedicated clean plot for the monotone accepted outer state.
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(x, y_inc, marker="D", linewidth=2.3, label="Incumbent J")
    ax.set_xlabel("Outer candidate iteration")
    ax.set_ylabel("Accepted joint objective J")
    ax.set_title("Monotone incumbent objective")
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(joint_dir / "joint_incumbent_convergence.png", dpi=200)
    plt.close(fig)

    eprop = np.asarray([float(r["p2_E_prop_J"]) for r in history])
    erf = np.asarray([float(r["p2_E_RF_J"]) for r in history])
    etot = np.asarray([float(r["joint_E_total_J"]) for r in history])
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(x, eprop, marker="o", label="Candidate propulsion energy")
    ax.plot(x, etot, marker="s", label="Candidate total UAV energy")
    ax.set_xlabel("Outer candidate iteration")
    ax.set_ylabel("Energy (J)")
    ax.set_title("Outer-loop candidate energy")
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(joint_dir / "joint_energy_convergence.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(x, erf, marker="o", linewidth=1.5)
    ax.set_xlabel("Outer candidate iteration")
    ax.set_ylabel("RF recourse energy (J)")
    ax.set_title("P2 candidate RF recourse energy")
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(joint_dir / "joint_RF_convergence.png", dpi=200)
    plt.close(fig)

def trajectory_max_horizontal_speed(trajectory_csv: Path | None) -> float | None:
    """Return max horizontal speed sqrt(vx^2+vy^2) from a trajectory CSV (direct or finite-diff)."""
    if trajectory_csv is None or not Path(trajectory_csv).is_file():
        return None
    df = pd.read_csv(trajectory_csv)
    if df.empty:
        return None
    if "vx_m_s" in df.columns and "vy_m_s" in df.columns:
        vh = np.hypot(df["vx_m_s"].to_numpy(dtype=float), df["vy_m_s"].to_numpy(dtype=float))
        finite = vh[np.isfinite(vh)]
        return None if finite.size == 0 else float(np.max(finite))
    time_col = "t_s" if "t_s" in df.columns else ("time_s" if "time_s" in df.columns else None)
    if time_col is not None and "x_m" in df.columns and "y_m" in df.columns and len(df) >= 2:
        t = df[time_col].to_numpy(dtype=float)
        x = df["x_m"].to_numpy(dtype=float)
        y = df["y_m"].to_numpy(dtype=float)
        dt = np.diff(t)
        valid = np.isfinite(dt) & (dt > 0.0) & np.isfinite(x[:-1]) & np.isfinite(x[1:]) & np.isfinite(y[:-1]) & np.isfinite(y[1:])
        if not np.any(valid):
            return None
        vh = np.hypot(np.diff(x)[valid] / dt[valid], np.diff(y)[valid] / dt[valid])
        finite = vh[np.isfinite(vh)]
        return None if finite.size == 0 else float(np.max(finite))
    return None


def build_p1_command(
    *,
    p1_cfg_path: Path,
    trajectory: Path,
    metrics: Path,
    backend: str,
    updates: int,
    seed: int,
    device: str,
    output_dir: Path,
    episodes: int | None,
    warm_start_from: Path | None,
    quiet_table: bool,
    reserve_fallback: bool,
    sinr_margin_db: float | None = None,
    robust_angle_deg: float | None = None,
) -> list[str]:
    """Assemble CLI arguments for one P1 Hybrid-PPO + margined SOCP-table run."""
    cmd = [
        sys.executable, str(P1_ROOT / "run_p1.py"),
        "--config", str(p1_cfg_path),
        "--trajectory", str(trajectory),
        "--metrics", str(metrics),
        "--backend", backend,
        "--updates", str(int(updates)),
        "--seed", str(int(seed)),
        "--device", device,
        "--output", str(output_dir),
    ]
    if episodes is not None:
        cmd += ["--episodes-per-update", str(int(episodes))]
    if warm_start_from is not None:
        cmd += ["--warm-start-from", str(warm_start_from)]
    if sinr_margin_db is not None:
        cmd += ["--sinr-margin-db", f"{max(0.0, float(sinr_margin_db)):.6f}"]
    if robust_angle_deg is not None and float(robust_angle_deg) > 0.0:
        cmd += ["--robust-angle-deg", f"{float(robust_angle_deg):.6f}"]
    if quiet_table:
        cmd.append("--quiet-table")
    if reserve_fallback:
        cmd.append("--reserve-fallback")
    return cmd


def seed_round0_p2_dir(
    p2_00_dir: Path,
    *,
    controls_src: Path,
    p1_traj_csv: Path,
    p1m: dict[str, float],
) -> None:
    """Create round-0 P2 artifacts matching the Phase-I initial trajectory."""
    p2_00_dir.mkdir(parents=True, exist_ok=True)
    atomic_copy(controls_src, p2_00_dir / "p2_final_controls.csv")
    df = pd.read_csv(p1_traj_csv)
    if "time_s" not in df.columns and "t_s" in df.columns:
        df.insert(0, "time_s", df["t_s"].to_numpy(float))
    atomic_to_csv(df, p2_00_dir / "p2_final_trajectory.csv")
    save_json(p2_00_dir / "p2_summary.json", {
        "status": "INITIAL_PHASE1_BASELINE",
        "final": {
            "feasible": True,
            "E_prop_J": float(p1m["E_prop_J"]),
            "E_RF_J": float(p1m["E_RF_J"]),
            "E_cpu_J": float(p1m["E_U_cmp_J"]),
        },
    })


def resolve_round_p2_config_path(
    *,
    p2_cfg_path: Path,
    p2_cfg_effective: dict[str, Any],
    p2_dir: Path,
    outer_round: int,
    early_rounds: int,
    early_z_initial_m: float | None,
    early_z_max_m: float | None,
    unlocked: bool = False,
    xy_backoff_level: int = 0,
) -> Path:
    """Return per-round P2 config path with optional early z-trust cap and rollback xy-backoff."""
    early_z_active = (not unlocked) and early_rounds > 0 and outer_round <= early_rounds
    backoff_level = max(0, int(xy_backoff_level))
    if (not early_z_active) and backoff_level <= 0:
        return p2_cfg_path
    round_cfg = deepcopy(p2_cfg_effective)
    p2_sec = round_cfg.setdefault("p2", {})
    if early_z_active:
        init_m = float(early_z_initial_m if early_z_initial_m is not None else p2_sec.get("state_trust_initial_m", 1.0))
        max_m = float(early_z_max_m if early_z_max_m is not None else init_m)
        min_m = min(float(p2_sec.get("state_trust_min_m", 0.05)), init_m)
        if not (0.0 < min_m <= init_m <= max_m):
            raise ValueError(f"Invalid early z-trust bounds: min={min_m}, init={init_m}, max={max_m}")
        p2_sec["state_trust_min_m"] = min_m
        p2_sec["state_trust_initial_m"] = init_m
        p2_sec["state_trust_max_m"] = max_m
    if backoff_level > 0:
        orig_xy_min = float(p2_sec.get("v27_xy_min_m", 0.1))
        orig_xy_init = float(p2_sec.get("v25_xy_trust_initial_m", 2.0))
        orig_xy_max = float(p2_sec.get("v25_xy_trust_max_m", 5.0))
        # Cap backoff at level 2 (scale >= 0.04) and keep a safe XY floor (>= 0.08 m)
        # so small z-coupled XY motion does not shrink shared control trust down to 1e-5.
        scale = 0.20 ** min(backoff_level, 2)
        xy_floor = min(orig_xy_min, 0.08)
        new_xy_init = max(xy_floor, orig_xy_init * scale)
        new_xy_max = max(new_xy_init, min(orig_xy_max * scale, new_xy_init * 1.5))
        new_xy_min = min(orig_xy_min, max(xy_floor, new_xy_init * 0.5))
        p2_sec["v27_xy_min_m"] = float(new_xy_min)
        p2_sec["v25_xy_trust_initial_m"] = float(new_xy_init)
        p2_sec["v25_xy_trust_max_m"] = float(new_xy_max)
    round_cfg_path = (p2_dir / "p2_config_round.json").resolve()
    save_json(round_cfg_path, round_cfg)
    return round_cfg_path


def select_round_candidate(
    *,
    cand_j_p1: float,
    pre_reopt_j: float,
    incumbent_j: float,
    accept_abs_tol: float,
    used_xy_backoff_level: int,
    p2_feasible: bool,
    recourse_pmax_ok: bool,
    allow_unconditional_carryover: bool = True,
) -> str:
    """Choose between fresh P1 schedule and P2-verified incumbent plan carryover.

    In V34 (Exact Penalty + SQP), both feasible ``plan_carryover`` (pre) and
    ``p1_reoptimized`` (post) are evaluated uniformly under P0 in every outer round,
    selecting the strictly lower-J feasible candidate. For legacy SCP mode,
    carryover is gated by ``used_xy_backoff_level >= 2``.
    """
    p1_strictly_better_than_inc = float(cand_j_p1) < float(incumbent_j) - float(accept_abs_tol)
    carryover_eligible = (
        (bool(allow_unconditional_carryover) or int(used_xy_backoff_level) >= 2)
        and bool(p2_feasible)
        and bool(recourse_pmax_ok)
    )
    if p1_strictly_better_than_inc and (not carryover_eligible or float(cand_j_p1) <= float(pre_reopt_j)):
        return "p1_reoptimized"
    if (
        carryover_eligible
        and float(pre_reopt_j) < float(cand_j_p1)
        and float(pre_reopt_j) < float(incumbent_j) - float(accept_abs_tol)
    ):
        return "plan_carryover"
    return "p1_reoptimized"


def update_xy_backoff_state(
    *,
    current_level: int,
    p1_improve_streak: int,
    accepted: bool,
    candidate_source: str,
    new_t_bar_s: float,
    inc_t_bar_s: float,
) -> tuple[int, int]:
    """Update XY backoff level and early-relaxation streak for next outer round."""
    if not accepted:
        return int(current_level) + 1, 0
    if int(current_level) == 1 and str(candidate_source) == "p1_reoptimized":
        if float(new_t_bar_s) < float(inc_t_bar_s) - 1e-9:
            new_streak = int(p1_improve_streak) + 1
            if new_streak >= 2:
                return 0, 0
            return 1, new_streak
        return 1, 0
    return int(current_level), 0


def materialize_carryover_plan(
    *,
    p1_dir: Path,
    inc_plan_csv: Path,
    inc_plan_json: Path,
    inc_plan_npz: Path,
    p2_summary: dict[str, Any],
    pre_reopt_j: float,
    inc_p1m: dict[str, float],
    p1_cfg: dict[str, Any] | None = None,
    incumbent_j: float | None = None,
    accept_abs_tol: float = 1e-9,
) -> tuple[Path, Path, Path, dict[str, float]]:
    """Persist carried-over schedule & fixed beams W paired with P2-verified energies.

    When ``p1_dir / "socp_table.npz"`` exists (freshly solved on the new trajectory),
    refresh the complex beams ``(w_c, w_s)`` and ``P_tx_W`` for every active slot of the
    carried-over discrete schedule ``(c, kappa)`` where the new SOCP table is feasible
    and base-QoS compatible, subject to energy-budget and monotone-J safeguards.
    """
    carry_csv = (p1_dir / "p1_plan_carryover.csv").resolve()
    carry_json = (p1_dir / "p1_plan_carryover.json").resolve()
    carry_npz = (p1_dir / "p1_plan_carryover.npz").resolve()
    final = p2_summary["final"]
    e_prop = float(final["E_prop_J"])
    e_rf = float(final["E_RF_J"])
    e_cpu = float(inc_p1m["E_U_cmp_J"])
    avg_t = float(inc_p1m["avg_completion_time_s"])
    carry_j = float(pre_reopt_j)
    refreshed_slots = 0
    active_slots = 0

    socp_table_path = p1_dir / "socp_table.npz"
    beams_refreshed = False
    if p1_cfg is not None and socp_table_path.exists():
        plan_df = pd.read_csv(inc_plan_csv)
        with np.load(inc_plan_npz) as old_beams:
            new_wc = np.array(old_beams["w_c"], dtype=np.complex128, copy=True)
            new_ws = np.array(old_beams["w_s"], dtype=np.complex128, copy=True)
        with np.load(socp_table_path) as tbl:
            tbl_feas = np.asarray(tbl["feasible"], dtype=bool)
            ptx_key = "p_tx_w" if "p_tx_w" in tbl else "p_tx"
            cap_key = "capacity_bits" if "capacity_bits" in tbl else "capacity"
            sens_key = "sensing_bits" if "sensing_bits" in tbl else "sensing"
            tbl_ptx = np.asarray(tbl[ptx_key], dtype=float)
            tbl_cap = np.asarray(tbl[cap_key], dtype=float)
            tbl_sens = np.asarray(tbl[sens_key], dtype=float)
            tbl_wc = np.asarray(tbl["w_c"], dtype=np.complex128)
            tbl_ws = np.asarray(tbl["w_s"], dtype=np.complex128)

        n_slots = len(plan_df)
        K = int(tbl_sens.shape[2])
        sc = p1_cfg["scenario"]
        delta_s = float(sc["T_s"]) / float(max(1, n_slots))
        new_ptx = plan_df["P_tx_W"].to_numpy(dtype=float).copy()

        if tbl_feas.shape[0] == n_slots and new_wc.shape[0] == n_slots:
            for n in range(n_slots):
                c = int(plan_df.loc[n, "c"])
                kappa = int(plan_df.loc[n, "kappa"])
                if c == 0 and kappa == 0:
                    new_wc[n] = 0.0
                    new_ws[n] = 0.0
                    new_ptx[n] = 0.0
                    continue
                active_slots += 1
                a = c * (K + 1) + kappa
                if a >= tbl_feas.shape[1] or not bool(tbl_feas[n, a]):
                    continue
                if c == 1 and float(tbl_cap[n, a]) + 1e-6 < float(plan_df.loc[n, "C_offered_bits"]):
                    continue
                if kappa > 0:
                    scol = f"sensing_{kappa}_bits"
                    if scol in plan_df.columns and float(tbl_sens[n, a, kappa - 1]) + 1e-6 < float(plan_df.loc[n, scol]):
                        continue
                new_wc[n] = tbl_wc[n, a]
                new_ws[n] = tbl_ws[n, a]
                new_ptx[n] = float(tbl_ptx[n, a])
                refreshed_slots += 1

            e_rf_cand = float(np.sum(new_ptx) * delta_s)
            e_tot_cand = e_prop + e_rf_cand + e_cpu
            e_max = float(sc["Emax_J"])
            j_cand = (
                float(sc["mu_E"]) * e_tot_cand / e_max
                + float(sc["mu_T"]) * avg_t / float(sc["T_s"])
            )
            monotone_ok = (incumbent_j is None) or (j_cand <= float(incumbent_j) + float(accept_abs_tol))
            if refreshed_slots > 0 and e_tot_cand <= e_max + 1e-6 and monotone_ok:
                plan_df["P_tx_W"] = new_ptx
                plan_df.to_csv(carry_csv, index=False)
                np.savez_compressed(carry_npz, w_c=new_wc, w_s=new_ws)
                e_rf = e_rf_cand
                carry_j = float(j_cand)
                beams_refreshed = True

    if not beams_refreshed:
        shutil.copy2(inc_plan_csv, carry_csv)
        shutil.copy2(inc_plan_npz, carry_npz)

    d = load_json(inc_plan_json)
    d["status"] = "P1_PLAN_CARRYOVER_FROM_INCUMBENT"
    d["source"] = (
        f"Plan carryover with SOCP beam refresh ({refreshed_slots}/{active_slots} active slots refreshed on new trajectory)"
        if beams_refreshed
        else "Plan carryover (P2 fixed-beam SINR verified on new trajectory)"
    )
    d["carryover_beams_refreshed"] = bool(beams_refreshed)
    d["carryover_beams_refreshed_slots"] = int(refreshed_slots)
    d["carryover_active_slots"] = int(active_slots)
    d["raw_joint_cost"] = float(carry_j)
    d["E_prop_J"] = e_prop
    d["E_RF_J"] = e_rf
    d["E_total_J"] = e_prop + e_rf + e_cpu
    d["beam_npz_path"] = str(carry_npz)
    save_json(carry_json, d)
    metrics = {
        "p1_J_reported": float(carry_j),
        "p1_J_recomputed": float(carry_j),
        "avg_completion_time_s": avg_t,
        "E_prop_J": e_prop,
        "E_RF_J": e_rf,
        "E_U_cmp_J": e_cpu,
        "E_total_J": e_prop + e_rf + e_cpu,
    }
    return carry_csv, carry_json, carry_npz, metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-command outer alternating solver (Paper 20 V32): P1(Hybrid PPO + margined SOCP) -> P2(Fixed-Beam Pure-Propulsion SCP)."
    )
    parser.add_argument("--sinr-margin-init-db", type=float, default=None,
                        help="Initial P1 SINR design margin delta_buf^(0) in dB (default from global config, 1.5 dB).")
    parser.add_argument("--sinr-margin-anneal-rounds", type=int, default=None,
                        help="Outer rounds over which P1 SINR margin anneals linearly to 0 dB (default from global config, 15).")
    parser.add_argument("--sinr-margin-hold-rounds", type=int, default=None,
                        help="Early outer rounds to hold initial SINR margin before annealing begins (default 0).")
    parser.add_argument("--robust-angle-init-deg", type=float, default=None,
                        help="Initial broad-null angle perturbation radius in degrees for P1 joint SOCP (default 0.0).")
    parser.add_argument("--robust-angle-anneal-rounds", type=int, default=None,
                        help="Outer rounds over which broad-null angle anneals to 0 deg (default 15).")
    parser.add_argument("--outer-iterations", type=int, default=None,
                        help="Target TOTAL outer iterations. Default comes from config/global.yaml.")
    parser.add_argument("--p2-max-iterations", type=int, default=None,
                        help="P2 max outer iterations (penalty steps for exact_penalty_sqp, or SCP steps for legacy_scp).")
    parser.add_argument("--p2-solver", choices=["exact_penalty_sqp", "legacy_scp", "trust_region_sqp", "sparse_sqp", "sparse_sqp_v2"], default=None,
                        help="P2 solver backend (default: trust_region_sqp = continuous-adjoint exact-penalty trust-region SQP).")
    parser.add_argument("--p2-sqp-max-iter", type=int, default=None,
                        help="Inner SQP iterations per penalty step for sparse_sqp or exact_penalty_sqp.")
    parser.add_argument("--patience", type=int, default=None,
                        help="Outer patience. Default comes from config/global.yaml.")
    parser.add_argument("--significant-relative-improvement", type=float, default=None,
                        help="Relative incumbent-J improvement required to reset patience; default comes from global config.")
    parser.add_argument("--accept-absolute-tol", type=float, default=None,
                        help="Absolute incumbent acceptance tolerance; default comes from global config.")
    parser.add_argument("--p2-early-z-trust-rounds", type=int, default=None,
                        help="Early outer rounds during which P2 vertical state trust is capped (default 0 = disabled).")
    parser.add_argument("--p2-early-z-trust-initial-m", type=float, default=None,
                        help="Initial z state trust radius during early outer rounds, in meters.")
    parser.add_argument("--p2-early-z-trust-max-m", type=float, default=None,
                        help="Max z state trust radius during early outer rounds, in meters.")
    parser.add_argument("--p2-early-z-trust-unlock-max-vh", type=float, default=None,
                        help="Adaptive unlock threshold: unlock full z trust once incumbent max horizontal speed <= value (m/s).")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="New-run output root. Default is experiment.output_root in global config (result).")
    parser.add_argument("--resume-dir", type=Path, default=None,
                        help="Existing timestamp experiment directory to continue, e.g. result/20261119_154021. "
                             "Its joint_history.csv and iter_XX artifacts are preserved and extended in place.")
    parser.add_argument("--global-config", type=Path, default=ROOT / "config" / "global.yaml",
                        help="Global experiment config with Chinese comments and shared ablation parameters.")
    parser.add_argument("--p1-config", type=Path, default=P1_ROOT / "config" / "baseline_k3.yaml",
                        help="P1 module BASE config; shared fields are overwritten into an effective config per run.")
    parser.add_argument("--p2-config", type=Path, default=P2_ROOT / "config" / "p2_180.json",
                        help="P2 module BASE config; shared fields are overwritten into an effective config per run.")
    parser.add_argument("--phase1-config", type=Path, default=ROOT / "Phase12" / "config" / "baseline_k3.yaml",
                        help="Phase-I module BASE config.")
    parser.add_argument("--trajectory-cache-root", type=Path, default=None,
                        help="Initial-trajectory cache root. Default comes from global config.")
    parser.add_argument("--force-regenerate-initial-trajectory", action="store_true",
                        help="Ignore a matching initial-trajectory cache entry and regenerate Phase-I once.")
    parser.add_argument("--initial-p2-seed", type=Path, default=None,
                        help="Manual seed override. If omitted, the global trajectory manager finds/generates/validates a seed automatically.")
    parser.add_argument("--p1-backend", choices=["config", "auto", "clarabel", "mosek", "cplex", "ipopt"], default="auto")
    parser.add_argument("--p1-first-updates", type=int, default=None,
                        help="Default: ppo.initial_updates from effective config (V24: 200).")
    parser.add_argument("--p1-warm-updates", type=int, default=None,
                        help="PPO updates in each later outer round; default from effective config (V24: 100).")
    parser.add_argument("--p1-start-mode", choices=["warm_start", "cold_each_round"], default=None,
                        help="warm_start: round 1 cold, later rounds load incumbent policy only; cold_each_round: every outer round initializes a fresh policy. Optimizer/RNG are fresh in both modes.")
    parser.add_argument("--episodes-per-update", type=int, default=None)
    parser.add_argument("--p1-seed", type=int, default=None,
                        help="Base P1 seed. On resume, defaults to the base seed stored in the existing manifest.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--quiet-p1-table", action="store_true")
    parser.add_argument("--skip-p2-adjoint-check", action="store_true")
    parser.add_argument("--p1-reserve-fallback", action="store_true",
                        help="Pass --reserve-fallback to P1 so tight reserves automatically step down when P2 pushes near Pmax.")
    parser.add_argument("--threads", type=int, default=None, help="Pin BLAS/OMP/Torch threads in child P1/P2 processes.")
    parser.add_argument("--dry-run", action="store_true", help="Create/inspect the command chain without solving P1/P2.")
    args = parser.parse_args()

    # Preserve whether a value was explicitly supplied on the CLI.  On resume, an
    # omitted option must inherit the original experiment setting rather than a
    # possibly edited current global.yaml.  Explicit CLI values still override.
    cli_joint = {
        "outer_iterations": args.outer_iterations,
        "p2_max_iterations": args.p2_max_iterations,
        "patience": args.patience,
        "significant_relative_improvement": args.significant_relative_improvement,
        "accept_absolute_tol": args.accept_absolute_tol,
        "p2_early_z_trust_rounds": args.p2_early_z_trust_rounds,
        "p2_early_z_trust_initial_m": args.p2_early_z_trust_initial_m,
        "p2_early_z_trust_max_m": args.p2_early_z_trust_max_m,
        "p2_early_z_trust_unlock_max_vh_m_s": args.p2_early_z_trust_unlock_max_vh,
    }

    global_cfg_path = args.global_config.resolve()
    global_cfg = load_global_config(global_cfg_path)
    global_joint = global_cfg.get("algorithm", {}).get("joint", {})
    global_p2 = global_cfg.get("algorithm", {}).get("p2_scp", {})

    p1_base_cfg_path = args.p1_config.resolve()
    p2_base_cfg_path = args.p2_config.resolve()
    phase1_base_cfg_path = args.phase1_config.resolve()
    manual_initial_seed = None if args.initial_p2_seed is None else args.initial_p2_seed.resolve()

    # Existing settings are used as defaults for resume so the random-seed sequence and
    # PPO refinement length continue exactly from the original experiment.
    old_manifest: dict[str, Any] | None = None
    old_settings: dict[str, Any] = {}
    if args.resume_dir is not None:
        experiment = args.resume_dir.resolve()
        if not experiment.is_dir():
            raise SystemExit(f"--resume-dir does not exist or is not a directory: {experiment}")
        manifest_path = experiment / "joint_P1_P2" / "run_manifest.json"
        if not manifest_path.exists():
            raise SystemExit(f"Resume directory has no joint_P1_P2/run_manifest.json: {experiment}")
        old_manifest = load_json(manifest_path)
        old_settings = dict(old_manifest.get("settings", {}))
    else:
        output_root = args.output_root
        if output_root is None:
            configured = Path(str(global_cfg.get("experiment", {}).get("output_root", "result")))
            output_root = configured if configured.is_absolute() else ROOT / configured
        experiment = timestamp_dir(output_root.resolve())

    # Resolve joint-driver controls. For a resumed experiment, stored settings are
    # authoritative unless the user explicitly passes a CLI override. This keeps
    # patience/threshold/P2-iteration semantics reproducible even if global.yaml
    # has since been edited for another ablation.
    def _resume_or_global(cli_value, setting_key: str, global_value):
        if cli_value is not None:
            return cli_value
        if args.resume_dir is not None and setting_key in old_settings:
            return old_settings[setting_key]
        return global_value

    args.outer_iterations = int(_resume_or_global(
        cli_joint["outer_iterations"], "outer_iterations", global_joint.get("outer_iterations_max", 30)))
    args.p2_max_iterations = int(_resume_or_global(
        cli_joint["p2_max_iterations"], "p2_max_iterations", global_p2.get("max_iter", 30)))
    args.patience = int(_resume_or_global(
        cli_joint["patience"], "patience", global_joint.get("patience", 5)))
    args.significant_relative_improvement = float(_resume_or_global(
        cli_joint["significant_relative_improvement"], "significant_relative_improvement",
        global_joint.get("significant_relative_improvement", 1e-4)))
    args.accept_absolute_tol = float(_resume_or_global(
        cli_joint["accept_absolute_tol"], "accept_absolute_tol", global_joint.get("accept_absolute_tol", 1e-12)))
    args.p2_early_z_trust_rounds = int(_resume_or_global(
        cli_joint["p2_early_z_trust_rounds"], "p2_early_z_trust_rounds", global_joint.get("p2_early_z_trust_rounds", 0)))
    early_z_init_raw = _resume_or_global(
        cli_joint["p2_early_z_trust_initial_m"], "p2_early_z_trust_initial_m", global_joint.get("p2_early_z_trust_initial_m", None))
    early_z_max_raw = _resume_or_global(
        cli_joint["p2_early_z_trust_max_m"], "p2_early_z_trust_max_m", global_joint.get("p2_early_z_trust_max_m", None))
    early_z_unlock_raw = _resume_or_global(
        cli_joint["p2_early_z_trust_unlock_max_vh_m_s"],
        "p2_early_z_trust_unlock_max_vh_m_s",
        global_joint.get("p2_early_z_trust_unlock_max_vh_m_s", None),
    )
    args.p2_early_z_trust_initial_m = None if early_z_init_raw is None else float(early_z_init_raw)
    args.p2_early_z_trust_max_m = None if early_z_max_raw is None else float(early_z_max_raw)
    args.p2_early_z_trust_unlock_max_vh = None if early_z_unlock_raw is None else float(early_z_unlock_raw)

    if args.outer_iterations <= 0:
        raise SystemExit("--outer-iterations must be positive")
    if args.p2_max_iterations <= 0:
        raise SystemExit("--p2-max-iterations must be positive")
    if args.patience <= 0:
        raise SystemExit("--patience must be positive")
    if args.significant_relative_improvement < 0:
        raise SystemExit("--significant-relative-improvement must be non-negative")
    if args.accept_absolute_tol < 0:
        raise SystemExit("--accept-absolute-tol must be non-negative")
    if args.p2_early_z_trust_rounds < 0:
        raise SystemExit("--p2-early-z-trust-rounds must be non-negative")
    if args.p2_early_z_trust_rounds > 0:
        eff_init = float(args.p2_early_z_trust_initial_m if args.p2_early_z_trust_initial_m is not None else 0.12)
        eff_max = float(args.p2_early_z_trust_max_m if args.p2_early_z_trust_max_m is not None else eff_init)
        if not (0.0 < eff_init <= eff_max):
            raise SystemExit("--p2-early-z-trust-initial-m and --p2-early-z-trust-max-m must satisfy 0 < init <= max")

    # Freeze effective configs inside every experiment. Resume never silently mixes new parameters
    # with old checkpoints: it reuses the exact effective configs saved by the original run.
    config_dir = experiment / "config"
    if args.resume_dir is not None and (config_dir / "P1_effective.yaml").exists():
        p1_cfg_path = (config_dir / "P1_effective.yaml").resolve()
        p2_cfg_path = (config_dir / "P2_effective.json").resolve()
        phase1_cfg_path = (config_dir / "Phase1_effective.yaml").resolve()
        config_manifest_path = (config_dir / "config_manifest.json").resolve()
    else:
        effective_paths, _ = resolve_effective_configs(
            global_path=global_cfg_path, p1_base=p1_base_cfg_path, p2_base=p2_base_cfg_path,
            phase1_base=phase1_base_cfg_path, output_dir=config_dir,
        )
        p1_cfg_path = effective_paths.p1.resolve()
        p2_cfg_path = effective_paths.p2.resolve()
        phase1_cfg_path = effective_paths.phase1.resolve()
        config_manifest_path = effective_paths.manifest.resolve()
    p1_cfg = yaml.safe_load(p1_cfg_path.read_text(encoding="utf-8"))
    p2_cfg_effective = load_json(p2_cfg_path)
    p2_effective_alg = p2_cfg_effective.get("p2", {})

    first_updates = int(args.p1_first_updates if args.p1_first_updates is not None
                        else old_settings.get("p1_first_updates", p1_cfg["ppo"]["initial_updates"]))
    warm_updates = int(args.p1_warm_updates if args.p1_warm_updates is not None
                       else old_settings.get("p1_warm_updates_per_outer_round", p1_cfg["ppo"]["warmstart_updates_after_p2"]))
    p1_start_mode = str(args.p1_start_mode if args.p1_start_mode is not None
                        else old_settings.get("p1_start_mode", "warm_start"))
    if p1_start_mode not in {"warm_start", "cold_each_round"}:
        raise SystemExit(f"Unsupported p1_start_mode: {p1_start_mode}")
    episodes = args.episodes_per_update if args.episodes_per_update is not None else old_settings.get("episodes_per_update", None)
    p1_seed = int(args.p1_seed if args.p1_seed is not None
                  else old_settings.get("p1_seed_base", p1_cfg["ppo"].get("seed", 2026)))
    sinr_margin_init_db = float(
        args.sinr_margin_init_db if args.sinr_margin_init_db is not None
        else old_settings.get("sinr_margin_init_dB", global_cfg.get("isac", {}).get("sinr_margin_init_dB", 1.5))
    )
    sinr_margin_anneal_rounds = int(
        args.sinr_margin_anneal_rounds if args.sinr_margin_anneal_rounds is not None
        else old_settings.get("sinr_margin_anneal_rounds", global_cfg.get("algorithm", {}).get("joint", {}).get("sinr_margin_anneal_rounds", 15))
    )
    sinr_margin_hold_rounds = int(
        args.sinr_margin_hold_rounds if args.sinr_margin_hold_rounds is not None
        else old_settings.get("sinr_margin_hold_rounds", global_cfg.get("algorithm", {}).get("joint", {}).get("sinr_margin_hold_rounds", 0))
    )
    robust_angle_init_deg = float(
        args.robust_angle_init_deg if args.robust_angle_init_deg is not None
        else old_settings.get("robust_angle_init_deg", global_cfg.get("isac", {}).get("robust_angle_init_deg", 0.0))
    )
    robust_angle_anneal_rounds = int(
        args.robust_angle_anneal_rounds if args.robust_angle_anneal_rounds is not None
        else old_settings.get("robust_angle_anneal_rounds", global_cfg.get("algorithm", {}).get("joint", {}).get("robust_angle_anneal_rounds", 15))
    )
    sinr_margin_explicit_schedule = global_cfg.get("algorithm", {}).get("joint", {}).get("sinr_margin_schedule_dB", None)

    p1_base = experiment / "P1"
    p2_base = experiment / "P2"
    joint_dir = experiment / "joint_P1_P2"
    p1_base.mkdir(parents=True, exist_ok=True)
    p2_base.mkdir(parents=True, exist_ok=True)
    joint_dir.mkdir(parents=True, exist_ok=True)
    # Keep the immutable first P2 input trajectory so every later P2 round can
    # plot: previous-round input, current P2 result, and original initial path.
    initial_reference_trajectory = joint_dir / "initial_reference_trajectory.csv"
    if (args.resume_dir is not None and not initial_reference_trajectory.is_file()
            and (p2_base / "iter_01" / "baseline_trajectory.csv").is_file()):
        shutil.copy2(p2_base / "iter_01" / "baseline_trajectory.csv", initial_reference_trajectory)

    if args.p2_solver is None:
        args.p2_solver = old_settings.get("p2_solver", "trust_region_sqp")
    sparse_solver = args.p2_solver in ("sparse_sqp", "sparse_sqp_v2")
    if sparse_solver:
        # The legacy SCP trust schedule does not control the sparse QP.
        args.p2_early_z_trust_rounds = 0
        args.p2_early_z_trust_unlock_max_vh = None
        if args.p2_sqp_max_iter is None:
            args.p2_sqp_max_iter = old_settings.get("p2_sqp_max_iter") or int(p2_effective_alg.get("sparse_inner_iters", 10))
    settings = {
        "p2_solver": args.p2_solver,
        "p2_sqp_max_iter": args.p2_sqp_max_iter,
        "outer_iterations": int(args.outer_iterations),
        "p2_max_iterations": int(args.p2_max_iterations),
        "p2_hierarchical_coarse_to_fine": args.p2_solver == "legacy_scp" and bool(p2_effective_alg.get("hierarchical_coarse_to_fine_enabled", False)),
        "p2_coarse_control_groups": int(p2_effective_alg.get("coarse_control_groups", 0)),
        "p2_fine_control_groups": int(p2_effective_alg.get("fine_control_groups", p2_cfg_effective["p2"]["M"])),
        "p2_physical_control_intervals": int(p2_cfg_effective["p2"]["M"]),
        "p2_coarse_max_iterations": int(p2_effective_alg.get("coarse_max_iter", 0)),
        "p2_early_z_trust_rounds": int(args.p2_early_z_trust_rounds),
        "p2_early_z_trust_initial_m": args.p2_early_z_trust_initial_m,
        "p2_early_z_trust_max_m": args.p2_early_z_trust_max_m,
        "p2_early_z_trust_unlock_max_vh_m_s": args.p2_early_z_trust_unlock_max_vh,
        "outer_acceptance": "same_trajectory_consistent_p1_after_p2_strict_improve",
        "accept_absolute_tol": float(args.accept_absolute_tol),
        "patience": int(args.patience),
        "significant_relative_improvement": float(args.significant_relative_improvement),
        "rollback_on_reject": True,
        "p1_first_updates": first_updates,
        "p1_warm_updates_per_outer_round": warm_updates,
        "p1_updates_per_outer_round": {"round_1": first_updates, "round_2_plus": warm_updates},
        "p1_start_mode": p1_start_mode,
        "p1_initialization": ("round1_cold_then_policy_only_warm_start_from_incumbent"
                              if p1_start_mode == "warm_start" else "cold_start_every_outer_round"),
        "p1_optimizer_state_across_rounds": "fresh_optimizer_each_p1_invocation",
        "p1_rng_policy_across_rounds": "deterministic_seed_base_plus_round_minus_1",
        "episodes_per_update": episodes,
        "p1_seed_base": p1_seed,
        "device": args.device,
        "p1_backend": args.p1_backend,
        "global_config": str((config_dir / "global_used.yaml").resolve() if (config_dir / "global_used.yaml").exists() else global_cfg_path),
        "global_config_source_for_new_runs": str(global_cfg_path),
        "resume_uses_stored_effective_config": bool(args.resume_dir is not None and (config_dir / "P1_effective.yaml").exists()),
        "config_manifest": str(config_manifest_path),
        "p1_config": str(p1_cfg_path),
        "p2_config": str(p2_cfg_path),
        "phase1_config": str(phase1_cfg_path),
        "initial_p2_seed": None,
        "result_root": str(experiment),
        "layout": "result/<timestamp>/{config,initial_trajectory,P1,P2,joint_P1_P2}/",
        "joint_objective": "mu_E*(E_prop_P2 + E_RF_fixed_P1 + E_U_cmp_P1)/Emax + mu_T*Tbar_P1/T",
        "sinr_margin_init_dB": sinr_margin_init_db,
        "sinr_margin_anneal_rounds": sinr_margin_anneal_rounds,
        "resume_mode": bool(args.resume_dir is not None),
    }
    if manual_initial_seed is not None:
        settings["initial_p2_seed"] = str(manual_initial_seed)

    history: list[dict[str, Any]] = []
    previous_checkpoint: Path | None = None
    current_plan_csv: Path | None = None
    current_plan_json: Path | None = None
    current_plan_npz: Path | None = None
    current_p2_seed = manual_initial_seed
    previous_joint_j: float | None = None
    incumbent_joint_j: float | None = None
    incumbent_round: int | None = None
    no_significant_streak = 0
    xy_backoff_level = 0
    p1_improve_streak = 0
    incumbent_state: dict[str, str] | None = None
    start_outer = 1

    if args.resume_dir is not None:
        hist_path = joint_dir / "joint_history.csv"
        if not hist_path.exists():
            raise SystemExit(f"Resume directory has no joint history: {hist_path}")
        hdf = pd.read_csv(hist_path)
        if hdf.empty:
            raise SystemExit(f"Resume joint history is empty: {hist_path}")
        history = hdf.to_dict(orient="records")
        completed = int(max(int(r["outer_iter"]) for r in history))
        expected = list(range(1, completed + 1))
        got = sorted(int(r["outer_iter"]) for r in history)
        if got != expected:
            raise SystemExit(f"Resume history is not contiguous 1..{completed}: {got}")

        # Upgrade legacy histories in place.  Crucially, resume from the historical
        # incumbent, not from a worse last stochastic candidate.
        history, incumbent_round, incumbent_joint_j, no_significant_streak = annotate_legacy_history(
            history,
            accept_abs_tol=float(args.accept_absolute_tol),
            significant_rel_tol=float(args.significant_relative_improvement),
        )
        previous_joint_j = _candidate_j(history[-1])
        if "next_p2_xy_backoff_level" in history[-1] and pd.notna(history[-1]["next_p2_xy_backoff_level"]):
            xy_backoff_level = max(0, int(history[-1]["next_p2_xy_backoff_level"]))
        else:
            xy_backoff_level = sum(1 for r in history if not bool(r.get("accepted", True)))
        if incumbent_round is None or incumbent_joint_j is None:
            raise SystemExit("Cannot reconstruct an incumbent from resume history")
        if not args.dry_run:
            incumbent_state = snapshot_incumbent_from_round(
                experiment, joint_dir, incumbent_round, incumbent_joint_j, history=history
            )
        else:
            dry_ckpt, dry_csv, dry_json, dry_npz = _resolve_round_incumbent_sources(
                experiment, incumbent_round, history=history
            )
            incumbent_state = {
                "checkpoint": str(dry_ckpt.resolve()),
                "plan_csv": str(dry_csv.resolve()),
                "plan_json": str(dry_json.resolve()),
                "plan_npz": str(dry_npz.resolve()),
                "p2_controls": str((p2_base / f"iter_{incumbent_round:02d}" / "p2_final_controls.csv").resolve()),
                "p2_trajectory": str((p2_base / f"iter_{incumbent_round:02d}" / "p2_final_trajectory.csv").resolve()),
                "p2_summary": str((p2_base / f"iter_{incumbent_round:02d}" / "p2_summary.json").resolve()),
            }

        if args.outer_iterations <= completed or no_significant_streak >= int(args.patience):
            settings["outer_iterations"] = int(args.outer_iterations)
            status = "EARLY_STOPPED_PATIENCE" if no_significant_streak >= int(args.patience) else "COMPLETED_MAX_ITERATIONS"
            save_history(history, joint_dir, settings, run_status=status)
            print(f"[JOINT] resume directory already has {completed} candidate rounds; "
                  f"target={args.outer_iterations}, patience_streak={no_significant_streak}. Nothing to run.")
            return 0

        previous_checkpoint = Path(incumbent_state["checkpoint"])
        current_plan_csv = Path(incumbent_state["plan_csv"])
        current_plan_json = Path(incumbent_state["plan_json"])
        current_plan_npz = Path(incumbent_state.get("plan_npz", current_plan_csv.with_suffix(".npz")))
        current_p2_seed = Path(incumbent_state["p2_controls"])
        prev_p2_traj = Path(incumbent_state["p2_trajectory"])
        prev_p2_summary_path = Path(incumbent_state["p2_summary"])
        for required in (previous_checkpoint, current_plan_csv, current_plan_npz, current_p2_seed, prev_p2_traj, prev_p2_summary_path):
            if not required.exists():
                raise SystemExit(f"Resume incumbent artifact missing: {required}")

        start_outer = completed + 1
        current_p1_trajectory = prev_p2_traj

        manifest = old_manifest or {}
        resume_events = list(manifest.get("resume_events", []))
        resume_events.append({
            "resumed_at_local": datetime.now().astimezone().isoformat(),
            "completed_before_resume": completed,
            "target_outer_iterations": int(args.outer_iterations),
            "source_checkpoint": str(previous_checkpoint),
            "source_p2_controls": str(current_p2_seed),
        })
        manifest.update({
            "status": "RESUMED",
            "settings": settings,
            "python": sys.executable,
            "resume_events": resume_events,
        })
        save_json(joint_dir / "run_manifest.json", manifest)
        print(f"[JOINT] resuming experiment={experiment}", flush=True)
        print(f"[JOINT] completed={completed}; continuing rounds {start_outer}..{args.outer_iterations}", flush=True)
    else:
        save_json(joint_dir / "run_manifest.json", {
            "status": "STARTED",
            "created_at_local": datetime.now().astimezone().isoformat(),
            "settings": settings,
            "python": sys.executable,
        })
        print(f"[JOINT] experiment={experiment}", flush=True)

        # Round 0 uses the Phase-I initial trajectory to establish the initial consistent
        # incumbent (traj_0, plan_0) before alternating P2 -> P1 candidate rounds begin.
        p1_00_dir = p1_base / "iter_00"
        p1_00_dir.mkdir(parents=True, exist_ok=True)
        if args.dry_run:
            current_p1_trajectory = P1_ROOT / "data" / "trajectory_at_scheduler_grid.csv"
            current_p1_metrics = P1_ROOT / "docs" / "source" / "phase12_initial_trajectory_metrics.json"
            if current_p2_seed is None:
                current_p2_seed = P2_ROOT / "data" / "initial_control_seed_highres.csv"
        elif manual_initial_seed is not None:
            current_p2_seed = manual_initial_seed
            current_p1_trajectory, current_p1_metrics, _ = build_initial_p1_inputs(
                p2_cfg_path, current_p2_seed, p1_00_dir
            )
        else:
            cache_root_arg = args.trajectory_cache_root
            if cache_root_arg is None:
                configured_cache = Path(str(global_cfg.get("experiment", {}).get("trajectory_cache_root", "initial_trajectory_cache")))
                cache_root_arg = configured_cache if configured_cache.is_absolute() else ROOT / configured_cache
            initial_info = ensure_initial_trajectory(
                p1_cfg_path=p1_cfg_path, p2_cfg_path=p2_cfg_path, phase_cfg_path=phase1_cfg_path,
                config_manifest_path=config_manifest_path, global_config_path=(config_dir / "global_used.yaml"),
                cache_root=cache_root_arg, experiment_initial_dir=experiment / "initial_trajectory",
                force_regenerate=args.force_regenerate_initial_trajectory,
            )
            current_p2_seed = Path(initial_info["p2_seed"]).resolve()
            current_p1_trajectory = Path(initial_info["p1_trajectory"]).resolve()
            current_p1_metrics = Path(initial_info["p1_metrics"]).resolve()
            first_traj = p1_00_dir / "input_trajectory.csv"
            first_metrics = p1_00_dir / "input_trajectory_metrics.json"
            shutil.copy2(current_p1_trajectory, first_traj); shutil.copy2(current_p1_metrics, first_metrics)
            current_p1_trajectory, current_p1_metrics = first_traj, first_metrics
            settings["initial_p2_seed"] = str(current_p2_seed)
            settings["initial_trajectory_validation"] = str(Path(initial_info["validation_report"]).resolve())

        if not args.dry_run and sparse_solver:
            # Phase I may pass a repairability check with infeasible terminal states.
            # Repair before generating the initial P1 plan, never edit the shared seed.
            from P2.run_p2 import load_seed, save_trajectory
            from p2.tr_sqp import EndpointRestoration
            from p2.sparse_sqp import SparseSQP
            cfg0 = load_json(p2_cfg_path)
            repair = EndpointRestoration(cfg0)
            u0 = load_seed(current_p2_seed, cfg0)
            u0, rep0 = repair._endpoint_repair(u0, max_iters=15, tol_m=0.005)
            if rep0 is None or rep0.stats["terminal_pos_error"] > 0.05 or rep0.stats["terminal_speed"] > repair.v_T_max:
                raise RuntimeError("Phase I endpoint restoration failed before P1")
            save_trajectory(p1_00_dir, rep0, cfg0, "restored")
            current_p2_seed = p1_00_dir / "restored_controls.csv"
            current_p1_trajectory, current_p1_metrics, _ = build_initial_p1_inputs(
                p2_cfg_path, current_p2_seed, p1_00_dir
            )

        manifest_path = joint_dir / "run_manifest.json"
        manifest = load_json(manifest_path)
        manifest["settings"] = settings
        manifest["round0_input_trajectory"] = str(Path(current_p1_trajectory).resolve())
        manifest["round0_input_metrics"] = str(Path(current_p1_metrics).resolve())
        manifest["round0_p2_seed"] = str(Path(current_p2_seed).resolve()) if current_p2_seed is not None else None
        save_json(manifest_path, manifest)

        margin_0_db = scheduled_sinr_margin_db(
            0, init_db=sinr_margin_init_db, anneal_rounds=sinr_margin_anneal_rounds,
            hold_rounds=sinr_margin_hold_rounds,
            explicit_schedule=sinr_margin_explicit_schedule,
        )
        angle_0_deg = scheduled_robust_angle_deg(
            0, init_deg=robust_angle_init_deg, anneal_rounds=robust_angle_anneal_rounds,
            hold_rounds=sinr_margin_hold_rounds,
        )
        print(f"\n[JOINT] ===== initial P1 baseline iter_00 (sinr_margin={margin_0_db:.3f} dB, robust_angle={angle_0_deg:.2f} deg) =====", flush=True)
        p1_00_cmd = build_p1_command(
            p1_cfg_path=p1_cfg_path,
            trajectory=current_p1_trajectory,
            metrics=current_p1_metrics,
            backend=args.p1_backend,
            updates=first_updates,
            seed=p1_seed,
            device=args.device,
            output_dir=p1_00_dir,
            episodes=episodes,
            warm_start_from=None,
            quiet_table=args.quiet_p1_table,
            reserve_fallback=args.p1_reserve_fallback,
            sinr_margin_db=margin_0_db,
            robust_angle_deg=angle_0_deg,
        )
        run_and_tee(p1_00_cmd, P1_ROOT, p1_00_dir / "joint_driver_p1.log", "P1-00", args.dry_run, threads=args.threads)
        if args.dry_run:
            previous_checkpoint = p1_00_dir / "checkpoints" / "ppo_final.pt"
            current_plan_csv = p1_00_dir / "p1_plan_best.csv"
            current_plan_json = p1_00_dir / "p1_plan_best.json"
            current_plan_npz = p1_00_dir / "p1_plan_best.npz"
        else:
            p1_00_csv = p1_00_dir / "p1_plan_best.csv"
            p1_00_json = p1_00_dir / "p1_plan_best.json"
            p1_00_npz = p1_00_dir / "p1_plan_best.npz"
            if not p1_00_csv.exists() or not p1_00_json.exists() or not p1_00_npz.exists():
                raise RuntimeError("P1 round 0 produced no feasible p1_plan_best.csv/json/npz")
            p1m0 = p1_plan_metrics(p1_00_json, p1_cfg)
            incumbent_joint_j = float(p1m0["p1_J_recomputed"])
            incumbent_round = 0
            previous_joint_j = incumbent_joint_j
            p2_00_dir = p2_base / "iter_00"
            seed_round0_p2_dir(p2_00_dir, controls_src=current_p2_seed, p1_traj_csv=current_p1_trajectory, p1m=p1m0)
            if sparse_solver:
                solver0 = SparseSQP(cfg0, p1_00_csv, beams_npz=p1_00_npz)
                audit0 = solver0.audit(rep0)
                if not audit0["feasible"]:
                    raise RuntimeError(f"Initial P1/P2 pair failed P2 audit: {audit0}")
                save_trajectory(p2_00_dir, rep0, cfg0, "p2_final")
                save_json(p2_00_dir / "p2_summary.json", {"status": "AUDITED_BASELINE", "final": audit0})
            incumbent_state = refresh_incumbent_snapshot(
                joint_dir, outer=0, p1_dir=p1_00_dir, p2_dir=p2_00_dir, incumbent_j=incumbent_joint_j
            )
            previous_checkpoint = Path(incumbent_state["checkpoint"])
            current_plan_csv = Path(incumbent_state["plan_csv"])
            current_plan_json = Path(incumbent_state["plan_json"])
            current_plan_npz = Path(incumbent_state["plan_npz"])
            current_p2_seed = Path(incumbent_state["p2_controls"])
            settings["round0_consistent_J"] = incumbent_joint_j
            manifest = load_json(manifest_path)
            manifest["settings"] = settings
            manifest["round0_consistent_metrics"] = p1m0
            save_json(manifest_path, manifest)
            print(
                f"[JOINT] iter=00 baseline_J={incumbent_joint_j:.9f} "
                f"Eprop={p1m0['E_prop_J']:.3f}J ERF={p1m0['E_RF_J']:.3f}J "
                f"Tbar={p1m0['avg_completion_time_s']:.3f}s",
                flush=True,
            )

    try:
        z_trust_unlocked = (int(args.p2_early_z_trust_rounds) <= 0) or (start_outer > int(args.p2_early_z_trust_rounds))
        for outer in range(start_outer, args.outer_iterations + 1):
            print(f"\n[JOINT] ===== outer iteration {outer}/{args.outer_iterations} =====", flush=True)
            p1_dir = p1_base / f"iter_{outer:02d}"
            p2_dir = p2_base / f"iter_{outer:02d}"
            if p1_dir.exists() and any(p1_dir.iterdir()):
                raise RuntimeError(f"Refusing to overwrite non-empty P1 round directory: {p1_dir}")
            if p2_dir.exists() and any(p2_dir.iterdir()):
                raise RuntimeError(f"Refusing to overwrite non-empty P2 round directory: {p2_dir}")
            p1_dir.mkdir(parents=True, exist_ok=True)
            p2_dir.mkdir(parents=True, exist_ok=True)

            assert current_p2_seed is not None and current_plan_csv is not None and current_plan_npz is not None
            speed_source = (
                Path(incumbent_state["p2_trajectory"])
                if incumbent_state is not None and incumbent_state.get("p2_trajectory") and Path(incumbent_state["p2_trajectory"]).is_file()
                else current_p1_trajectory
            )
            cur_max_vh = trajectory_max_horizontal_speed(speed_source)
            if (not z_trust_unlocked
                    and args.p2_early_z_trust_unlock_max_vh is not None
                    and cur_max_vh is not None
                    and cur_max_vh <= float(args.p2_early_z_trust_unlock_max_vh)):
                z_trust_unlocked = True
                print(
                    f"[JOINT] P2-{outer:02d} adaptive z-trust unlocked: "
                    f"incumbent max_vh={cur_max_vh:.3f} m/s <= {float(args.p2_early_z_trust_unlock_max_vh):.3f} m/s",
                    flush=True,
                )

            round_p2_cfg_path = p2_cfg_path if sparse_solver else resolve_round_p2_config_path(
                p2_cfg_path=p2_cfg_path,
                p2_cfg_effective=p2_cfg_effective,
                p2_dir=p2_dir,
                outer_round=outer,
                early_rounds=int(args.p2_early_z_trust_rounds),
                early_z_initial_m=args.p2_early_z_trust_initial_m,
                early_z_max_m=args.p2_early_z_trust_max_m,
                unlocked=z_trust_unlocked,
                xy_backoff_level=xy_backoff_level,
            )
            if round_p2_cfg_path != p2_cfg_path:
                round_p2_sec = load_json(round_p2_cfg_path).get("p2", {})
                vh_note = "" if cur_max_vh is None else f", incumbent max_vh={cur_max_vh:.3f}m/s"
                early_note = (
                    f"staged z-trust (round {outer}<={args.p2_early_z_trust_rounds}{vh_note})"
                    if (not z_trust_unlocked and int(args.p2_early_z_trust_rounds) > 0 and outer <= int(args.p2_early_z_trust_rounds))
                    else f"rollback xy-backoff level={xy_backoff_level}"
                )
                print(
                    f"[JOINT] P2-{outer:02d} {early_note}: "
                    f"xy=[{round_p2_sec.get('v25_xy_trust_initial_m')},{round_p2_sec.get('v25_xy_trust_max_m')}]m, "
                    f"z=[{round_p2_sec.get('state_trust_initial_m')},{round_p2_sec.get('state_trust_max_m')}]m",
                    flush=True,
                )

            p2_cmd = [
                sys.executable, str(P2_ROOT / "run_p2.py"),
                "--config", str(round_p2_cfg_path),
                "--solver", str(args.p2_solver),
                "--seed", str(current_p2_seed),
                "--plan", str(current_plan_csv),
                "--beams", str(current_plan_npz),
                "--run-dir", str(p2_dir),
            ]
            if args.p2_solver == "legacy_scp":
                p2_cmd += ["--max-iterations", str(int(args.p2_max_iterations))]
            elif cli_joint["p2_max_iterations"] is not None:
                p2_cmd += ["--max-iterations", str(int(args.p2_max_iterations))]
            if args.p2_sqp_max_iter is not None:
                p2_cmd += ["--sqp-max-iter", str(int(args.p2_sqp_max_iter))]
            if outer > 1 and initial_reference_trajectory.is_file():
                p2_cmd += ["--reference-trajectory", str(initial_reference_trajectory)]
            if args.skip_p2_adjoint_check:
                p2_cmd.append("--skip-adjoint-check")
            run_and_tee(p2_cmd, P2_ROOT, p2_dir / "joint_driver_p2.log", f"P2-{outer:02d}", args.dry_run, threads=args.threads)

            if not args.dry_run and outer == 1 and not initial_reference_trajectory.is_file():
                first_p2_baseline = p2_dir / "baseline_trajectory.csv"
                if not first_p2_baseline.is_file():
                    raise RuntimeError(f"P2 round 1 did not save its baseline trajectory for persistent plotting: {first_p2_baseline}")
                shutil.copy2(first_p2_baseline, initial_reference_trajectory)

            cand_traj_for_p1 = p1_dir / "input_trajectory.csv"
            cand_metrics_for_p1 = p1_dir / "input_trajectory_metrics.json"
            if args.dry_run:
                cand_traj_for_p1 = current_p1_trajectory
                cand_metrics_for_p1 = current_p1_metrics
            else:
                p2_summary_path = p2_dir / "p2_summary.json"
                p2_traj = p2_dir / "p2_final_trajectory.csv"
                p2_controls = p2_dir / "p2_final_controls.csv"
                if not p2_summary_path.exists() or not p2_traj.exists() or not p2_controls.exists():
                    raise RuntimeError(f"P2 round {outer} did not produce final summary/trajectory/controls")
                p2_summary = load_json(p2_summary_path)
                if p2_summary.get("refined_grid_verified") is False:
                    raise RuntimeError(f"P2 round {outer} failed refined-grid verification")
                if not bool(p2_summary.get("final", {}).get("feasible", False)):
                    raise RuntimeError(f"P2 round {outer} final trajectory is not physically feasible")
                write_p1_trajectory_from_p2_csv(p2_traj, cand_traj_for_p1)
                write_metrics_from_p2_summary(p2_summary, cand_metrics_for_p1)

            round_updates = warm_updates
            round_seed = p1_seed + outer
            round_margin_db = scheduled_sinr_margin_db(
                outer,
                init_db=sinr_margin_init_db,
                anneal_rounds=sinr_margin_anneal_rounds,
                hold_rounds=sinr_margin_hold_rounds,
                explicit_schedule=sinr_margin_explicit_schedule,
            )
            round_angle_deg = scheduled_robust_angle_deg(
                outer,
                init_deg=robust_angle_init_deg,
                anneal_rounds=robust_angle_anneal_rounds,
                hold_rounds=sinr_margin_hold_rounds,
            )
            use_policy_warm_start = should_use_policy_warm_start(p1_start_mode, previous_checkpoint)
            p1_cmd = build_p1_command(
                p1_cfg_path=p1_cfg_path,
                trajectory=cand_traj_for_p1,
                metrics=cand_metrics_for_p1,
                backend=args.p1_backend,
                updates=round_updates,
                seed=round_seed,
                device=args.device,
                output_dir=p1_dir,
                episodes=episodes,
                warm_start_from=(previous_checkpoint if use_policy_warm_start else None),
                quiet_table=args.quiet_p1_table,
                reserve_fallback=args.p1_reserve_fallback,
                sinr_margin_db=round_margin_db,
                robust_angle_deg=round_angle_deg,
            )
            run_and_tee(p1_cmd, P1_ROOT, p1_dir / "joint_driver_p1.log", f"P1-{outer:02d}", args.dry_run, threads=args.threads)

            if args.dry_run:
                previous_checkpoint = p1_dir / "checkpoints" / "ppo_final.pt"
                current_plan_csv = p1_dir / "p1_plan_best.csv"
                current_plan_json = p1_dir / "p1_plan_best.json"
                current_plan_npz = p1_dir / "p1_plan_best.npz"
                current_p2_seed = p2_dir / "p2_final_controls.csv"
                continue

            plan_csv = p1_dir / "p1_plan_best.csv"
            p1_plan_json = p1_dir / "p1_plan_best.json"
            plan_npz = p1_dir / "p1_plan_best.npz"
            if not plan_csv.exists() or not p1_plan_json.exists() or not plan_npz.exists():
                raise RuntimeError(f"P1 round {outer} produced no feasible p1_plan_best.csv/json/npz")

            p1m = p1_plan_metrics(p1_plan_json, p1_cfg)
            inc_p1m = p1_plan_metrics(current_plan_json, p1_cfg)
            p2m = compute_joint_after_p2(inc_p1m, p2_summary, p1_cfg)
            pre_reopt_j = float(p2m["joint_J"])
            fixed_beam_erf = float(p2m["p2_E_RF_J"])
            cand_j_p1 = float(p1m["p1_J_recomputed"])
            used_xy_backoff_level = int(xy_backoff_level)
            p2_checks = p2_summary.get("final", {}).get("checks", {})
            p2_sinr_ok = bool(p2_checks.get("sinr_comm", False) and p2_checks.get("sinr_sense", False))

            selected_source = select_round_candidate(
                cand_j_p1=cand_j_p1,
                pre_reopt_j=pre_reopt_j,
                incumbent_j=float(incumbent_joint_j),
                accept_abs_tol=float(args.accept_absolute_tol),
                used_xy_backoff_level=used_xy_backoff_level,
                p2_feasible=bool(p2_summary.get("final", {}).get("feasible", False)),
                recourse_pmax_ok=p2_sinr_ok,
                allow_unconditional_carryover=True,
            )
            if selected_source == "plan_carryover":
                accepted_plan_csv, accepted_plan_json, accepted_plan_npz, selected_p1m = materialize_carryover_plan(
                    p1_dir=p1_dir,
                    inc_plan_csv=current_plan_csv,
                    inc_plan_json=current_plan_json,
                    inc_plan_npz=current_plan_npz,
                    p2_summary=p2_summary,
                    pre_reopt_j=pre_reopt_j,
                    inc_p1m=inc_p1m,
                    p1_cfg=p1_cfg,
                    incumbent_j=float(incumbent_joint_j),
                    accept_abs_tol=float(args.accept_absolute_tol),
                )
                accepted_ckpt = previous_checkpoint
                candidate_j = float(selected_p1m["p1_J_recomputed"])
            else:
                accepted_plan_csv = plan_csv
                accepted_plan_json = p1_plan_json
                accepted_plan_npz = plan_npz
                accepted_ckpt = p1_dir / "checkpoints" / "ppo_final.pt"
                selected_p1m = p1m
                candidate_j = cand_j_p1

            # Candidate objective is evaluated strictly on the SAME new trajectory traj_{outer}.
            p2m["p2_E_RF_J"] = float(selected_p1m["E_RF_J"])
            p2m["joint_E_total_J"] = float(selected_p1m["E_total_J"])
            p2m["joint_J"] = candidate_j

            incumbent_before = incumbent_joint_j
            decision = evaluate_candidate(
                incumbent_joint_j, candidate_j,
                accept_abs_tol=float(args.accept_absolute_tol),
                significant_rel_tol=float(args.significant_relative_improvement),
            )

            if decision["accepted"]:
                incumbent_joint_j = candidate_j
                incumbent_round = outer
                incumbent_state = refresh_incumbent_snapshot(
                    joint_dir,
                    outer=outer,
                    p1_dir=p1_dir,
                    p2_dir=p2_dir,
                    incumbent_j=incumbent_joint_j,
                    checkpoint_path=accepted_ckpt,
                    plan_csv=accepted_plan_csv,
                    plan_json=accepted_plan_json,
                    plan_npz=accepted_plan_npz,
                )
            elif incumbent_state is None:
                raise RuntimeError("Rejected candidate but no incumbent snapshot exists")

            if decision["significant"]:
                no_significant_streak = 0
            elif incumbent_before is not None:
                no_significant_streak += 1
            xy_backoff_level, p1_improve_streak = update_xy_backoff_state(
                current_level=used_xy_backoff_level,
                p1_improve_streak=p1_improve_streak,
                accepted=bool(decision["accepted"]),
                candidate_source=selected_source,
                new_t_bar_s=float(selected_p1m["avg_completion_time_s"]),
                inc_t_bar_s=float(inc_p1m["avg_completion_time_s"]),
            )

            row: dict[str, Any] = {
                "outer_iter": outer,
                **selected_p1m,
                **p2m,
                "p1_reopt_cand_J": cand_j_p1,
                "candidate_selection_source": selected_source,
                "p2_fixed_beam_E_RF_J": fixed_beam_erf,
                "p2_pre_reopt_joint_J": pre_reopt_j,
                "p1_sinr_margin_dB": float(round_margin_db),
                "candidate_joint_J": candidate_j,
                "joint_J_change_from_previous_candidate": (math.nan if previous_joint_j is None else candidate_j - previous_joint_j),
                "incumbent_J_before": (math.nan if incumbent_before is None else float(incumbent_before)),
                "incumbent_joint_J": float(incumbent_joint_j),
                "incumbent_round": int(incumbent_round),
                "accepted": bool(decision["accepted"]),
                "significant_improvement": bool(decision["significant"]),
                "relative_improvement_vs_incumbent": float(decision["relative_improvement"]),
                "acceptance_reason": (f"{decision['reason']}_{selected_source}" if decision["accepted"] and selected_source == "plan_carryover" else str(decision["reason"])),
                "no_significant_improvement_streak": int(no_significant_streak),
                "p2_xy_backoff_level": used_xy_backoff_level,
                "next_p2_xy_backoff_level": int(xy_backoff_level),
                "p1_updates_this_round": round_updates,
                "p1_seed_this_round": round_seed,
                "p1_start_mode": p1_start_mode,
                "p1_initialization_mode": ("policy_only_warm_start_from_incumbent" if use_policy_warm_start else "cold_start"),
                "p1_policy_weights_loaded_from_checkpoint": bool(use_policy_warm_start),
                "p1_optimizer_state_fresh": True,
                "p1_optimizer_reinitialized": bool(use_policy_warm_start),
                "p1_plan_csv": str(accepted_plan_csv),
                "p2_result_dir": str(p2_dir),
            }
            # Legacy-compatible name remains the raw candidate objective.
            row["joint_J_change_from_previous"] = row["joint_J_change_from_previous_candidate"]
            history.append(row)
            previous_joint_j = candidate_j
            save_history(history, joint_dir, settings)
            print(
                f"[JOINT] iter={outer:02d} src={selected_source} candidate_J={candidate_j:.9f} "
                f"accepted={bool(decision['accepted'])} incumbent_J={float(incumbent_joint_j):.9f} "
                f"significant={bool(decision['significant'])} patience={no_significant_streak}/{args.patience} "
                f"bkl={used_xy_backoff_level}->{xy_backoff_level} "
                f"Eprop={float(p2m['p2_E_prop_J']):.3f}J ERF={float(p2m['p2_E_RF_J']):.3f}J "
                f"Tbar={selected_p1m['avg_completion_time_s']:.3f}s",
                flush=True,
            )

            # Roll back outer state to the incumbent.  Rejected candidates remain on disk
            # for audit, but they do not seed the next alternating update.
            assert incumbent_state is not None
            previous_checkpoint = Path(incumbent_state["checkpoint"])
            current_plan_csv = Path(incumbent_state["plan_csv"])
            current_plan_json = Path(incumbent_state["plan_json"])
            current_plan_npz = Path(incumbent_state["plan_npz"])
            current_p2_seed = Path(incumbent_state["p2_controls"])

            if no_significant_streak >= int(args.patience):
                print(
                    f"[JOINT] patience stop: {no_significant_streak} consecutive candidate rounds "
                    f"without relative incumbent improvement >= {args.significant_relative_improvement:g}.",
                    flush=True,
                )
                break

        if args.dry_run:
            save_json(joint_dir / "dry_run_summary.json", {
                "status": "DRY_RUN_COMPLETED",
                "settings": settings,
                "note": "Commands and directory layout were generated; no optimizer was executed.",
            })
            print(f"[JOINT] dry-run completed: {experiment}")
            return 0

        stopped_by_patience = bool(history and int(history[-1].get("no_significant_improvement_streak", 0)) >= int(args.patience))
        final_status = "EARLY_STOPPED_PATIENCE" if stopped_by_patience else "COMPLETED_MAX_ITERATIONS"
        save_history(history, joint_dir, settings, run_status=final_status)
        final_manifest = load_json(joint_dir / "run_manifest.json")
        final_manifest.update({
            "status": final_status,
            "completed_at_local": datetime.now().astimezone().isoformat(),
            "completed_outer_iterations": len(history),
            "latest_candidate_joint_J": _candidate_j(history[-1]),
            "incumbent_joint_J": float(history[-1]["incumbent_joint_J"]),
            "best_joint_J": float(history[-1]["incumbent_joint_J"]),
            "best_round": int(history[-1]["incumbent_round"]),
            "no_significant_improvement_streak": int(history[-1].get("no_significant_improvement_streak", 0)),
            "settings": settings,
        })
        save_json(joint_dir / "run_manifest.json", final_manifest)
        print(f"[JOINT] finished after {len(history)} candidate rounds: {final_status}", flush=True)
        print(f"[JOINT] results: {experiment}", flush=True)
        print(f"[JOINT] convergence: {joint_dir / 'joint_J_convergence.png'}", flush=True)
        return 0

    except KeyboardInterrupt:
        save_history(history, joint_dir, settings)
        err = {"status": "INTERRUPTED", "completed_outer_iterations": len(history)}
        save_json(joint_dir / "joint_error.json", err)
        manifest_path = joint_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = load_json(manifest_path)
            manifest.update(err)
            save_json(manifest_path, manifest)
        return 130
    except Exception as exc:
        save_history(history, joint_dir, settings)
        err = {
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "completed_outer_iterations": len(history),
        }
        save_json(joint_dir / "joint_error.json", err)
        manifest_path = joint_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = load_json(manifest_path)
            manifest.update(err)
            save_json(manifest_path, manifest)
        print(f"[JOINT] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
