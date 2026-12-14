from __future__ import annotations

import argparse
from pathlib import Path
import sys
import yaml
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isac.config import ISACConfig
from isac.trajectory import load_scheduler_trajectory
from isac.socp_table import build_socp_table
from utils.run_paths import create_timestamped_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the fixed-trajectory P1 ISAC SOCP table")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "baseline_k3.yaml")
    parser.add_argument("--trajectory", type=Path,
                        default=ROOT / "data" / "trajectory_at_scheduler_grid.csv")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Run directory. Default: create results/<YYYYMMDD_HHMMSS>/.",
    )
    parser.add_argument(
        "--backend",
        choices=["config", "auto", "clarabel", "mosek", "cplex", "ipopt"],
        default="auto",
        help="Solver backend. 'auto' prefers CLARABEL and falls back safely; 'config' forces socp.solver from YAML.",
    )
    parser.add_argument("--max-slots", type=int, default=None,
                        help="Build only the first N slots (useful for a quick smoke test)")
    parser.add_argument("--sinr-margin-db", type=float, default=None,
                        help="SINR design margin delta_buf in dB for P1 precoding.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = create_timestamped_run_dir(ROOT)
    elif not args.output.is_absolute():
        args.output = ROOT / args.output
    args.output.mkdir(parents=True, exist_ok=True)

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = ISACConfig.from_yaml(args.config)
    if args.sinr_margin_db is not None:
        from dataclasses import replace
        cfg = replace(cfg, sinr_margin_db=max(0.0, float(args.sinr_margin_db)))
    backend = cfg.solver_preference.lower() if args.backend == "config" else args.backend
    scenario = raw["scenario"]
    N = int(scenario["N"])
    delta = float(scenario["delta_s"])
    bs = scenario["bs_m"]
    targets = scenario["targets_m"]
    traj = load_scheduler_trajectory(args.trajectory, N, delta)
    table = build_socp_table(
        traj, bs, targets, cfg, delta,
        backend=backend, max_slots=args.max_slots,
        progress=not args.quiet,
    )
    table.save(args.output, cfg, delta, task_bits=np.asarray(scenario["D_bits"], dtype=float))
    manifest = {
        "run_dir": str(args.output),
        "stage": "P1A_SOCP_TABLE_BUILT",
        "config_path": str(args.config),
        "trajectory_path": str(args.trajectory),
        "socp_table_path": str(args.output / "socp_table.npz"),
        "backend": table.backend,
        "qos_policy": "fixed_base_qos_minimum_power",
        "empty_queue_communication_mask": True,
    }
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Run directory: {args.output}")
    print(f"Saved: {args.output / 'socp_table.npz'}")
    print(f"Backend: {table.backend}")
    print(f"Table shape: {table.feasible.shape}; features shape: {table.features().shape}")
    print(f"Feasible action entries: {int(table.feasible.sum())}/{table.feasible.size}")


if __name__ == "__main__":
    main()
