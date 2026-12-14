from __future__ import annotations

"""Cross-validate production P1-A SOCP backends on the same trajectory/table.

The production CVXPY path uses the validated dimensionless base-QoS SOCP and
a physical SINR/power post-check for every joint response. This script runs
the requested installed backends and compares their exported tables.

Examples:
    python scripts/cross_validate_socp_backends.py --backends clarabel cplex
    python scripts/cross_validate_socp_backends.py --backends clarabel mosek ipopt
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isac.channel import build_isac_channels
from isac.config import ISACConfig
from isac.rates import comm_sinr, sensing_sinr
from isac.socp_table import SocpTable, build_socp_table
from isac.trajectory import load_scheduler_trajectory
from utils.run_paths import create_timestamped_run_dir, latest_run_dir


def backend_availability(name: str) -> tuple[bool, str]:
    name = name.lower()
    if name == "ipopt":
        ok = importlib.util.find_spec("casadi") is not None
        return ok, "CasADi found" if ok else "CasADi not installed"
    if name in {"clarabel", "mosek", "cplex"}:
        if importlib.util.find_spec("cvxpy") is None:
            return False, "CVXPY not installed"
        import cvxpy as cp
        installed = set(cp.installed_solvers())
        return name.upper() in installed, f"CVXPY installed solvers={sorted(installed)}"
    return False, "unsupported backend"


def table_to_dict(t: SocpTable) -> dict[str, np.ndarray]:
    return {
        "feasible": t.feasible,
        "p_tx_w": t.p_tx_w,
        "capacity_bits": t.capacity_bits,
        "sensing_bits": t.sensing_bits,
        "gamma_c": t.gamma_c,
        "gamma_s": t.gamma_s,
        "w_c": t.w_c,
        "w_s": t.w_s,
        "status": t.status,
        "q_m": t.trajectory.q_m,
        "euler_rad": t.trajectory.euler_rad,
    }


def load_npz_table(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def safe_rel_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-15)
    return np.abs(a - b) / den


def compare_tables(ref: dict[str, np.ndarray], cand: dict[str, np.ndarray], k: int) -> dict:
    joint_idx = np.arange(k + 2, 2 * k + 2)
    ref_joint = ref["feasible"][:, joint_idx]
    cand_joint = cand["feasible"][:, joint_idx]
    common = ref_joint & cand_joint
    out = {
        "feasible_mismatch_all": int(np.sum(ref["feasible"] != cand["feasible"])),
        "feasible_mismatch_joint": int(np.sum(ref_joint != cand_joint)),
        "joint_common_feasible": int(np.sum(common)),
    }
    for field in ["p_tx_w", "capacity_bits", "gamma_c", "gamma_s"]:
        a, b = ref[field][:, joint_idx][common], cand[field][:, joint_idx][common]
        out[field] = None if a.size == 0 else {
            "max_abs": float(np.max(np.abs(a - b))),
            "mean_abs": float(np.mean(np.abs(a - b))),
            "max_rel": float(np.max(safe_rel_err(a, b))),
        }
    a = ref["sensing_bits"][:, joint_idx, :][common]
    b = cand["sensing_bits"][:, joint_idx, :][common]
    out["sensing_bits"] = None if a.size == 0 else {
        "max_abs": float(np.max(np.abs(a - b))),
        "mean_abs": float(np.mean(np.abs(a - b))),
        "max_rel": float(np.max(safe_rel_err(a, b))),
    }
    return out


def physical_postcheck(table: dict[str, np.ndarray], cfg: ISACConfig,
                       bs: np.ndarray, targets: np.ndarray) -> dict:
    k = len(targets)
    joint_indices = [(k + 1) + target for target in range(1, k + 1)]
    n_checked = 0
    violations = []
    min_comm_ratio = float("inf")
    min_sense_ratio = float("inf")
    max_power = 0.0
    for n in range(table["feasible"].shape[0]):
        ch = build_isac_channels(table["q_m"][n], table["euler_rad"][n], bs, targets, cfg)
        for target, a in enumerate(joint_indices, start=1):
            if not bool(table["feasible"][n, a]):
                continue
            wc, ws = table["w_c"][n, a], table["w_s"][n, a]
            p = float(np.vdot(wc, wc).real + np.vdot(ws, ws).real)
            gc = float(comm_sinr(ch.h_b, wc, ws, cfg.sigma_b2_w))
            gs = float(sensing_sinr(ch.g_targets[target - 1], ws, wc, cfg.sigma_s2_w, True))
            req_c = cfg.gamma_c_base
            req_s = cfg.gamma_s_base
            cr, sr = gc / req_c, gs / req_s
            min_comm_ratio = min(min_comm_ratio, cr)
            min_sense_ratio = min(min_sense_ratio, sr)
            max_power = max(max_power, p)
            if p > cfg.p_res_w * (1 + 2e-6) or cr < 1 - 2e-6 or sr < 1 - 2e-6:
                violations.append({
                    "slot_zero_based": n,
                    "target": target,
                    "power_w": p,
                    "comm_ratio": cr,
                    "sense_ratio": sr,
                })
            n_checked += 1
    return {
        "joint_feasible_checked": n_checked,
        "violations": len(violations),
        "violation_examples": violations[:10],
        "min_comm_sinr_to_required_ratio": None if not n_checked else min_comm_ratio,
        "min_sense_sinr_to_required_ratio": None if not n_checked else min_sense_ratio,
        "max_joint_power_w": max_power,
        "reserved_power_w": cfg.p_res_w,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Production P1-A solver cross-validation")
    p.add_argument("--config", type=Path, default=ROOT / "config" / "baseline_k3.yaml")
    p.add_argument("--trajectory", type=Path, default=ROOT / "data" / "trajectory_at_scheduler_grid.csv")
    p.add_argument("--backends", nargs="+", default=["clarabel", "cplex", "mosek", "ipopt"])
    p.add_argument("--max-slots", type=int, default=None)
    p.add_argument("--output", type=Path, default=None, help="Default: results/<timestamp>/solver_cross_validation")
    p.add_argument("--stored-reference", type=Path, default=None, help="Default: latest timestamped socp_table.npz")
    args = p.parse_args()
    if args.stored_reference is None:
        try:
            args.stored_reference = latest_run_dir(ROOT, "socp_table.npz") / "socp_table.npz"
        except FileNotFoundError:
            args.stored_reference = Path("__no_stored_reference__")
    elif not args.stored_reference.is_absolute():
        args.stored_reference = ROOT / args.stored_reference
    if args.output is None:
        args.output = create_timestamped_run_dir(ROOT) / "solver_cross_validation"
    elif not args.output.is_absolute():
        args.output = ROOT / args.output

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = ISACConfig.from_yaml(args.config)
    scenario = raw["scenario"]
    n_slots, delta = int(scenario["N"]), float(scenario["delta_s"])
    bs = np.asarray(scenario["bs_m"], dtype=float)
    targets = np.asarray(scenario["targets_m"], dtype=float)
    traj = load_scheduler_trajectory(args.trajectory, n_slots, delta)
    args.output.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "requested_backends": args.backends,
        "availability": {},
        "runs": {},
        "stored_reference": None,
        "comparisons": {},
    }
    tables: dict[str, dict[str, np.ndarray]] = {}

    for backend in args.backends:
        backend = backend.lower()
        ok, why = backend_availability(backend)
        report["availability"][backend] = {"available": ok, "detail": why}
        if not ok:
            print(f"[SKIP] {backend}: {why}")
            continue
        print(f"[RUN] {backend}")
        t0 = time.perf_counter()
        table = build_socp_table(
            traj, bs, targets, cfg, delta,
            backend=backend, max_slots=args.max_slots, progress=False,
        )
        elapsed = time.perf_counter() - t0
        outdir = args.output / backend
        table.save(outdir, cfg, delta, task_bits=np.asarray(raw["scenario"]["D_bits"], dtype=float))
        td = table_to_dict(table)
        tables[backend] = td
        post = physical_postcheck(td, cfg, bs, targets)
        report["runs"][backend] = {
            "backend_name": table.backend,
            "wall_seconds": elapsed,
            "feasible_entries": int(np.sum(table.feasible)),
            "joint_feasible_entries": post["joint_feasible_checked"],
            "physical_postcheck": post,
            "table_path": str(outdir / "socp_table.npz"),
        }

    stored = None
    if args.stored_reference.exists():
        stored = load_npz_table(args.stored_reference)
        if args.max_slots is not None:
            m = args.max_slots
            for key in [
                "feasible", "p_tx_w", "capacity_bits",
                "gamma_c", "gamma_s", "w_c", "w_s", "status", "q_m", "euler_rad",
            ]:
                if key in stored and stored[key].ndim >= 1:
                    stored[key] = stored[key][:m]
            stored["sensing_bits"] = stored["sensing_bits"][:m]
        report["stored_reference"] = {
            "path": str(args.stored_reference),
            "physical_postcheck": physical_postcheck(stored, cfg, bs, targets),
        }

    names = list(tables)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            report["comparisons"][f"{a}__vs__{b}"] = compare_tables(tables[a], tables[b], len(targets))
        if stored is not None:
            report["comparisons"][f"{a}__vs__stored_reference"] = compare_tables(stored, tables[a], len(targets))

    json_path = args.output / "cross_validation.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# P1-A production solver cross-validation", "", "## Runs", ""]
    for name, run in report["runs"].items():
        post = run["physical_postcheck"]
        lines += [
            f"### {name}",
            f"- backend: `{run['backend_name']}`",
            f"- wall time: {run['wall_seconds']:.3f} s",
            f"- feasible entries: {run['feasible_entries']}",
            f"- feasible joint entries checked: {run['joint_feasible_entries']}",
            f"- physical violations: {post['violations']}",
            "",
        ]
    lines += ["## Pairwise comparisons", ""]
    for name, cmp in report["comparisons"].items():
        lines += [
            f"### {name}",
            f"- feasible-mask mismatches (all): {cmp['feasible_mismatch_all']}",
            f"- feasible-mask mismatches (joint): {cmp['feasible_mismatch_joint']}",
            "",
        ]
    (args.output / "cross_validation.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
