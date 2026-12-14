from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import yaml
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from isac.config import ISACConfig
from isac.trajectory import load_scheduler_trajectory
from isac.socp_table import build_socp_table
from rl.trainer import train
from utils.run_paths import create_timestamped_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the complete fixed-trajectory P1 pipeline in one command: "
            "build the base-QoS SOCP response table, then train Hybrid PPO."
        )
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "baseline_k3.yaml")
    parser.add_argument(
        "--trajectory", type=Path,
        default=ROOT / "data" / "trajectory_at_scheduler_grid.csv",
    )
    parser.add_argument(
        "--backend",
        choices=["config", "auto", "clarabel", "mosek", "cplex", "ipopt"],
        default="auto",
        help="SOCP backend. Default 'auto' prefers CLARABEL and falls back safely.",
    )
    parser.add_argument("--updates", type=int, default=None,
                        help="PPO updates; default comes from config (400 in baseline_k3.yaml).")
    parser.add_argument("--episodes-per-update", type=int, default=None,
                        help="Episodes per PPO update; default comes from config (32 in baseline).")
    parser.add_argument("--seed", type=int, default=None,
                        help="PPO random seed; default comes from config (2026 in baseline).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--metrics", type=Path, default=None,
                        help="Trajectory metrics JSON containing propulsion_energy_J.")
    init_group = parser.add_mutually_exclusive_group()
    init_group.add_argument("--resume-from", type=Path, default=None,
                            help="Full interrupted-run resume: restore policy, optimizer and RNG state.")
    init_group.add_argument("--warm-start-from", type=Path, default=None,
                            help="Policy-only warm start: load policy weights only; reset optimizer and RNG.")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Optional run directory. Default: create results/<YYYYMMDD_HHMMSS>/.",
    )
    parser.add_argument("--quiet-table", action="store_true",
                        help="Suppress per-slot SOCP-table progress output.")
    parser.add_argument("--reserve-fallback", action="store_true",
                        help="When reserve_fraction makes per-target sensing envelope or PPO infeasible, step down toward 0.0.")
    parser.add_argument("--sinr-margin-db", type=float, default=None,
                        help="SINR design margin delta_buf in dB for P1 precoding (overrides config).")
    parser.add_argument("--robust-angle-deg", type=float, default=None,
                        help="Broad-null angle perturbation radius in degrees for P1 joint SOCP (0=disabled).")
    parser.add_argument("--socp-workers", type=int, default=None,
                        help="Parallel worker processes for P1 SOCP table construction (default: auto).")
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    trajectory_path = args.trajectory if args.trajectory.is_absolute() else ROOT / args.trajectory
    metrics_path = None if args.metrics is None else (args.metrics if args.metrics.is_absolute() else ROOT / args.metrics)
    resume_from = None if args.resume_from is None else (args.resume_from if args.resume_from.is_absolute() else ROOT / args.resume_from)
    warm_start_from = None if args.warm_start_from is None else (args.warm_start_from if args.warm_start_from.is_absolute() else ROOT / args.warm_start_from)
    if args.output is None:
        run_dir = create_timestamped_run_dir(ROOT)
    else:
        run_dir = args.output if args.output.is_absolute() else ROOT / args.output
        run_dir.mkdir(parents=True, exist_ok=True)

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = ISACConfig.from_yaml(config_path)
    if args.sinr_margin_db is not None:
        cfg = replace(cfg, sinr_margin_db=max(0.0, float(args.sinr_margin_db)))
    if args.robust_angle_deg is not None:
        cfg = replace(cfg, robust_angle_deg=max(0.0, float(args.robust_angle_deg)))
    backend = cfg.solver_preference.lower() if args.backend == "config" else args.backend
    scenario = raw["scenario"]
    N = int(scenario["N"])
    delta = float(scenario["delta_s"])
    bs = scenario["bs_m"]
    targets = scenario["targets_m"]

    manifest_path = run_dir / "run_manifest.json"
    manifest = {
        "run_dir": str(run_dir),
        "stage": "P1_PIPELINE_STARTED",
        "config_path": str(config_path),
        "trajectory_path": str(trajectory_path),
        "metrics_path": None if metrics_path is None else str(metrics_path),
        "resume_from": None if resume_from is None else str(resume_from),
        "warm_start_from": None if warm_start_from is None else str(warm_start_from),
        "initialization_mode": (
            "full_resume" if resume_from is not None else
            "policy_only_warm_start" if warm_start_from is not None else
            "cold_start"
        ),
        "qos_policy": "fixed_base_qos_minimum_power",
        "empty_queue_communication_mask": True,
        "pipeline_entry": "run_p1.py",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    start_all = time.perf_counter()
    print(f"[P1] run_dir={run_dir}", flush=True)
    traj = load_scheduler_trajectory(trajectory_path, N, delta)
    task_bits = np.asarray(scenario["D_bits"], dtype=float)
    reserve_ladder = [cfg.reserve_fraction]
    if args.reserve_fallback:
        reserve_ladder += [r for r in (0.10, 0.05, 0.02, 0.0) if r < cfg.reserve_fraction - 1e-9]

    def _envelope_ok(tab) -> tuple[bool, list[float]]:
        envs = []
        K_tgt = tab.n_targets
        for k in range(K_tgt):
            cols = [k + 1, (K_tgt + 1) + k + 1]
            best = (tab.sensing_bits[:, cols, k] * tab.feasible[:, cols]).max(axis=1)
            envs.append(float(best.sum()))
        ok = all(envs[k] + 1e-6 >= float(task_bits[k]) for k in range(K_tgt))
        return ok, envs

    summary = None
    table = None
    active_cfg = cfg
    for rf in reserve_ladder:
        active_cfg = replace(cfg, reserve_fraction=float(rf))
        print(
            f"[P1] stage 1/2: building margined SOCP table (reserve_fraction={active_cfg.reserve_fraction:.2f}, "
            f"P_res={active_cfg.p_res_w:.4f} W, sinr_margin={active_cfg.sinr_margin_db:.3f} dB, "
            f"robust_angle={active_cfg.robust_angle_deg:.2f} deg)",
            flush=True,
        )
        t_socp0 = time.perf_counter()
        table = build_socp_table(
            traj, bs, targets, active_cfg, delta,
            backend=backend,
            progress=not args.quiet_table,
            workers=args.socp_workers,
        )
        t_socp_s = time.perf_counter() - t_socp0
        env_ok, envs = _envelope_ok(table)
        if not env_ok and rf != reserve_ladder[-1]:
            print(
                f"[P1] sensing envelope infeasible at reserve={rf:.2f} "
                f"({[round(v/1e6, 2) for v in envs]} Mbit vs {[round(float(x)/1e6, 2) for x in task_bits]} Mbit); "
                "trying smaller reserve_fraction",
                flush=True,
            )
            continue
        table.save(run_dir, active_cfg, delta, task_bits=task_bits)
        manifest.update({
            "stage": "P1A_SOCP_TABLE_BUILT",
            "socp_table_path": str(run_dir / "socp_table.npz"),
            "socp_backend": table.backend,
            "socp_feasible_entries": int(table.feasible.sum()),
            "socp_total_entries": int(table.feasible.size),
            "effective_reserve_fraction": float(active_cfg.reserve_fraction),
            "effective_p_res_w": float(active_cfg.p_res_w),
            "sinr_margin_db": float(active_cfg.sinr_margin_db),
            "sinr_margin_factor": float(active_cfg.sinr_margin_factor),
        })
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[P1] SOCP table complete: {int(table.feasible.sum())}/{table.feasible.size} "
            f"feasible; elapsed={t_socp_s:.1f}s; backend={table.backend}",
            flush=True,
        )

        print("[P1] stage 2/2: training Hybrid PPO", flush=True)
        summary = train(
            ROOT,
            updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            seed=args.seed,
            device=args.device,
            config_path=config_path,
            table_path=run_dir / "socp_table.npz",
            trajectory_path=trajectory_path,
            metrics_path=metrics_path,
            resume_from=resume_from,
            warm_start_from=warm_start_from,
            results_dir=run_dir,
        )
        if bool(summary.get("best_feasible_plan_found", False)) or rf == reserve_ladder[-1]:
            break
        print(
            f"[P1] PPO found no feasible plan at reserve={rf:.2f}; falling back to smaller reserve_fraction",
            flush=True,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({
        "stage": "P1_PIPELINE_COMPLETED",
        "pipeline_wall_time_s": time.perf_counter() - start_all,
        "best_feasible_plan_found": bool(summary.get("best_feasible_plan_found", False)),
        "best_feasible_raw_cost": summary.get("best_feasible_raw_cost"),
        "observation_dim": summary.get("observation_dim"),
        "best_plan_csv": str(run_dir / "p1_plan_best.csv"),
    })
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("[P1] complete", flush=True)
    print(f"[P1] results: {run_dir}", flush=True)
    if (run_dir / "p1_plan_best.csv").exists():
        print(f"[P1] best plan: {run_dir / 'p1_plan_best.csv'}", flush=True)


if __name__ == "__main__":
    main()
