from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from mec.queues import HybridMECEnv
from rl.model import HybridActorCritic
from rl.ppo import PPOTrainer
from rl.rollout import collect_rollout_batch
from utils.run_paths import latest_run_dir


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_plan(results_dir: Path, plan: dict, metrics: dict, batch_index: int,
              update: int, best_j: float, prefix: str = "p1_plan_best") -> None:
    out = results_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"{prefix}.npz",
        **{k: v for k, v in plan.items() if isinstance(v, np.ndarray)},
        update=np.asarray(update), batch_index=np.asarray(batch_index),
        raw_cost=np.asarray(best_j),
        E_prop_J=np.asarray(plan["E_prop_J"]),
        E_RF_J=np.asarray(plan["E_RF_J"]),
        E_U_cmp_J=np.asarray(plan["E_U_cmp_J"]),
        E_total_J=np.asarray(plan["E_total_J"]),
    )
    k = plan["sensing_bits"].shape[1]
    n_slots = plan["sensing_bits"].shape[0]
    fields = ["slot", "time_start_s", "c", "kappa", "uav_cpu_target", "bs_cpu_target",
              "P_tx_W", "C_offered_bits"]
    for target in range(k):
        fields += [f"sensing_{target+1}_bits", f"sensing_raw_offered_{target+1}_bits",
                   f"local_{target+1}_bits",
                   f"offload_{target+1}_bits", f"bs_{target+1}_bits",
                   f"Q_U_start_{target+1}_bits", f"Q_B_start_{target+1}_bits"]
    with (out / f"{prefix}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for n in range(n_slots):
            row = {
                "slot": n + 1,
                "time_start_s": n * float(metrics["slot_duration_s"]),
                "c": int(plan["c"][n]),
                "kappa": int(plan["kappa"][n]),
                "uav_cpu_target": int(plan["uav_cpu_target"][n]),
                "bs_cpu_target": int(plan["bs_cpu_target"][n]),
                "P_tx_W": float(plan["tx_power_w"][n]),
                "C_offered_bits": float(plan.get("offered_capacity_bits", np.zeros(n_slots))[n]),
            }
            for target in range(k):
                row[f"sensing_{target+1}_bits"] = float(plan["sensing_bits"][n, target])
                raw_sensing = plan.get("offered_sensing_raw_bits", np.zeros_like(plan["sensing_bits"]))
                row[f"sensing_raw_offered_{target+1}_bits"] = float(raw_sensing[n, target])
                row[f"local_{target+1}_bits"] = float(plan["local_bits"][n, target])
                row[f"offload_{target+1}_bits"] = float(plan["offload_bits"][n, target])
                row[f"bs_{target+1}_bits"] = float(plan["bs_bits"][n, target])
                row[f"Q_U_start_{target+1}_bits"] = float(plan["Q_U_start"][n, target])
                row[f"Q_B_start_{target+1}_bits"] = float(plan["Q_B_start"][n, target])
            writer.writerow(row)
    offload_total = float(np.sum(plan["offload_bits"]))
    offered_capacity_total = float(np.sum(plan.get("offered_capacity_bits", np.zeros(n_slots))))
    sensing_effective_total = float(np.sum(plan["sensing_bits"]))
    sensing_raw_total = float(np.sum(plan.get("offered_sensing_raw_bits", np.zeros_like(plan["sensing_bits"]))))
    comm_util = offload_total / offered_capacity_total if offered_capacity_total > 0.0 else 1.0
    sensing_util = sensing_effective_total / sensing_raw_total if sensing_raw_total > 0.0 else 1.0
    queue_empty_tol_bits = float(metrics.get("queue_empty_tol_bits", 1.0e-6))
    empty_queue_comm_slots = int(np.sum(
        (np.asarray(plan["c"]) == 1)
        & (np.sum(np.asarray(plan["Q_U_start"]), axis=1) <= queue_empty_tol_bits)
    ))
    summary = {
        "status": "P1_FEASIBLE_PLAN_FOUND",
        "source": ("deterministic policy rollout" if prefix == "p1_plan_deterministic" else "Hybrid PPO sampled rollout"),
        "update": int(update),
        "batch_index": int(batch_index),
        "raw_joint_cost": float(best_j),
        "completion_times_s": np.asarray(plan["completion_times_s"]).tolist(),
        "E_prop_J": float(plan["E_prop_J"]),
        "E_RF_J": float(plan["E_RF_J"]),
        "E_U_cmp_J": float(plan["E_U_cmp_J"]),
        "E_total_J": float(plan["E_total_J"]),
        "Emax_J": float(metrics["Emax_J"]),
        "sensing_total_bits": np.sum(plan["sensing_bits"], axis=0).tolist(),
        "offload_total_bits": offload_total,
        "communication_capacity_offered_bits": offered_capacity_total,
        "communication_capacity_utilization": comm_util,
        "sensing_effective_total_bits": sensing_effective_total,
        "sensing_raw_offered_bits": sensing_raw_total,
        "sensing_service_utilization": sensing_util,
        "empty_queue_communication_slots": empty_queue_comm_slots,
        "empty_queue_communication_mask": True,
        "terminal_queues_cleared": True,
        "all_tasks_completed": True,
        "hard_feasibility_checked": True,
        "fixed_beams_exported": bool("w_c" in plan and "w_s" in plan),
        "beam_npz_path": str((out / f"{prefix}.npz").resolve()),
    }
    (out / f"{prefix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def deterministic_evaluate(env: HybridMECEnv, policy: HybridActorCritic) -> dict:
    obs = env.reset(1)
    for _ in range(env.N):
        sample = policy.act(obs, env.action_context(), deterministic=True)
        _, done, _ = env.step(sample)
        if done:
            break
        obs = env.observe()
    m = env.episode_metrics()
    return {k: np.asarray(v).tolist() for k, v in m.items()}


def train(project_root: Path, *, updates: int | None = None,
          episodes_per_update: int | None = None, seed: int | None = None,
          device: str = "auto", resume_from: Path | None = None,
          warm_start_from: Path | None = None,
          config_path: Path | None = None, table_path: Path | None = None,
          trajectory_path: Path | None = None, metrics_path: Path | None = None,
          results_dir: Path | None = None) -> dict:
    project_root = Path(project_root)
    config_path = config_path or (project_root / "config/baseline_k3.yaml")
    if not config_path.is_absolute():
        config_path = project_root / config_path
    trajectory_path = trajectory_path or (project_root / "data/trajectory_at_scheduler_grid.csv")
    if not trajectory_path.is_absolute():
        trajectory_path = project_root / trajectory_path

    if resume_from is not None and not resume_from.is_absolute():
        resume_from = project_root / resume_from
    if warm_start_from is not None and not warm_start_from.is_absolute():
        warm_start_from = project_root / warm_start_from
    if resume_from is not None and warm_start_from is not None:
        raise ValueError("resume_from and warm_start_from are mutually exclusive")
    if metrics_path is not None and not metrics_path.is_absolute():
        metrics_path = project_root / metrics_path

    if table_path is None:
        if resume_from is not None and (resume_from.parent.parent / "socp_table.npz").exists():
            table_path = resume_from.parent.parent / "socp_table.npz"
        else:
            table_path = latest_run_dir(project_root, "socp_table.npz") / "socp_table.npz"
    elif not table_path.is_absolute():
        table_path = project_root / table_path

    # By default, keep all artifacts from one experiment in the same
    # results/<timestamp>/ directory as its SOCP table.
    if results_dir is None:
        results_dir = table_path.parent
    elif not results_dir.is_absolute():
        results_dir = project_root / results_dir
    raw = yaml.safe_load(config_path.read_text())
    p = raw["ppo"]
    n_updates = int(updates if updates is not None else p["initial_updates"])
    batch_size = int(episodes_per_update if episodes_per_update is not None else p["episodes_per_update"])
    run_seed = int(seed if seed is not None else p.get("seed", 2026))
    if device == "auto":
        # For small MLPs (<=512 hidden) with small rollout batches (<=128),
        # CPU avoids per-slot CUDA kernel launch & CPU<->GPU transfer latency (3-6x faster).
        max_hidden = max(int(x) for x in p["hidden"])
        if max_hidden <= 512 and batch_size <= 128:
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(p.get("torch_num_threads", 2 if device == "cpu" else 1)))
    set_seed(run_seed)

    env = HybridMECEnv(
        project_root, batch_size=batch_size, config_path=config_path,
        table_path=table_path, trajectory_path=trajectory_path, metrics_path=metrics_path,
    )
    initial_obs = env.reset(batch_size)
    obs_dim = int(initial_obs.shape[1])
    policy = HybridActorCritic(
        obs_dim=obs_dim, n_targets=env.K,
        hidden=tuple(int(x) for x in p["hidden"]),
    )
    algo = PPOTrainer(policy, raw, device=device)
    checkpoint_dir = results_dir / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = results_dir / "run_manifest.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest.update({
        "run_dir": str(results_dir),
        "socp_table_path": str(table_path),
        "trajectory_path": str(trajectory_path),
        "metrics_path": None if metrics_path is None else str(metrics_path),
        "config_path": str(config_path),
        "p1b_seed": run_seed,
        "p1b_updates": n_updates,
        "p1b_episodes_per_update": batch_size,
        "initialization_mode": (
            "full_resume" if resume_from is not None else
            "policy_only_warm_start" if warm_start_from is not None else
            "cold_start"
        ),
        "resume_from": None if resume_from is None else str(resume_from),
        "warm_start_from": None if warm_start_from is None else str(warm_start_from),
        "optimizer_reinitialized": bool(warm_start_from is not None),
        "optimizer_state_fresh": bool(resume_from is None),
        "policy_weights_loaded_from_checkpoint": bool(warm_start_from is not None),
        "round_rng_seed": run_seed,
        "rng_reseeded_for_round": bool(resume_from is None),
        "qos_policy": "fixed_base_qos_minimum_power",
        "empty_queue_communication_mask": True,
    })
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[P1-B] run_dir={results_dir}", flush=True)
    print(f"[P1-B] device={device}; updates={n_updates}; episodes/update={batch_size}; "
          f"episodes_total={n_updates*batch_size}; horizon={env.N}; obs_dim={obs_dim}", flush=True)
    print(f"[P1-B] E_prop={env.E_prop:.3f} J; E_rem_initial={env.E_rem0:.3f} J; "
          f"Emax={env.Emax:.3f} J", flush=True)

    rows = []
    episode_rows = []
    recent_returns: deque[float] = deque(maxlen=20)
    best_j = math.inf
    best_plan_found = False
    start_update = 1
    progress_path = results_dir / "ppo_training_progress.csv"
    if resume_from is not None:
        # Full resume is retained for ordinary interrupted-training recovery:
        # model, optimizer and RNG states are restored and update numbering continues.
        checkpoint = torch.load(resume_from, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint["model_state_dict"])
        algo.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        start_update = int(checkpoint["update"]) + 1
        if progress_path.exists():
            with progress_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for old in rows:
                recent_returns.append(float(old["episode_return_mean"]))
        plan_json = results_dir / "p1_plan_best.json"
        if plan_json.exists():
            old_best = json.loads(plan_json.read_text())
            best_j = float(old_best["raw_joint_cost"])
            best_plan_found = True
        print(f"[P1-B] full resume after update {start_update-1}", flush=True)
    elif warm_start_from is not None:
        # Outer P1-P2 alternating optimization uses policy-only warm start.
        # The previous policy is a good initializer for the new trajectory, but the
        # PPO optimizer and all RNG streams are intentionally fresh for this round.
        checkpoint = torch.load(warm_start_from, map_location=device, weights_only=False)
        policy.load_state_dict(checkpoint["model_state_dict"])
        # PPOTrainer was just constructed above, so its optimizer has fresh state.
        # The shared post-initialization reseed below makes the rollout/training
        # RNG stream identical for warm and cold modes at the same round seed.
        start_update = 1
        print(
            f"[P1-B] policy-only warm start from {warm_start_from}; "
            f"optimizer reset; round seed={run_seed}",
            flush=True,
        )
        with progress_path.open("w", newline="", encoding="utf-8") as f:
            pass
    else:
        with progress_path.open("w", newline="", encoding="utf-8") as f:
            pass
    if start_update == 1:
        with progress_path.open("w", newline="", encoding="utf-8") as f:
            pass
    # Fair warm-vs-cold comparison: after model initialization / optional policy
    # weight loading, reset the rollout RNG to the same declared round seed in
    # BOTH fresh-training modes. Full resume keeps the checkpoint RNG state.
    if resume_from is None:
        set_seed(run_seed)
    start_all = time.perf_counter()
    for update in range(start_update, n_updates + 1):
        start = time.perf_counter()
        rollout, metrics = collect_rollout_batch(env, policy, batch_size)
        ppo_metrics = algo.update(rollout)
        mean_return = float(np.mean(metrics["returns"]))
        recent_returns.append(mean_return)
        feasible = np.asarray(metrics["feasible"], dtype=bool)
        ep_returns_arr = np.asarray(metrics["returns"], dtype=float)
        ep_costs_arr = np.asarray(metrics["raw_cost"], dtype=float)
        ep_base = (update - 1) * batch_size
        for b_idx in range(len(ep_returns_arr)):
            episode_rows.append({
                "episode": ep_base + b_idx + 1,
                "update": update,
                "episode_in_batch": b_idx,
                "episode_return": float(ep_returns_arr[b_idx]),
                "feasible": int(bool(feasible[b_idx])),
                "raw_cost": float(ep_costs_arr[b_idx]),
            })
        feasible_rate = float(feasible.mean())
        feasible_costs = np.asarray(metrics["raw_cost"])[feasible]
        if feasible_costs.size:
            local_best = int(np.argmin(feasible_costs))
            candidate_j = float(feasible_costs[local_best])
            # Map local feasible index back to the batch index.
            batch_indices = np.flatnonzero(feasible)
            batch_index = int(batch_indices[local_best])
            if candidate_j < best_j:
                best_j = candidate_j
                best_plan_found = True
                plan = env.get_episode_plan(batch_index)
                plan["tx_power_w"] = env.state.tx_power_w[batch_index].copy()
                save_plan(results_dir, plan, {
                    "slot_duration_s": env.dt, "Emax_J": env.Emax,
                    "queue_empty_tol_bits": env.tol,
                }, batch_index, update, best_j)

        feasible_avg_completion = float(np.mean(np.asarray(metrics["avg_completion_time_s"])[feasible])) if feasible.any() else math.nan
        feasible_avg_energy = float(np.mean(np.asarray(metrics["E_total"])[feasible])) if feasible.any() else math.nan
        row = {
            "update": update,
            "episode_return_mean": mean_return,
            "return_ma20": float(np.mean(recent_returns)),
            "feasible_rate": feasible_rate,
            "feasible_episodes": int(feasible.sum()),
            "best_feasible_cost": best_j if best_plan_found else math.nan,
            "feasible_avg_completion_time_s": feasible_avg_completion,
            "feasible_avg_total_energy_J": feasible_avg_energy,
            "terminal_violation_mean": float(np.mean(metrics["terminal_violation"])),
            **ppo_metrics,
            "update_wall_s": time.perf_counter() - start,
        }
        rows.append(row)
        write_header = (not progress_path.exists()) or progress_path.stat().st_size == 0
        with progress_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        if update == 1 or update % 10 == 0 or update == n_updates:
            print(
                f"[P1-B] update {update:03d}/{n_updates} "
                f"return={mean_return:.5f} MA20={row['return_ma20']:.5f} "
                f"feasible={feasible_rate:.3f} bestJ={row['best_feasible_cost']:.6g} "
                f"KL={row['approx_kl']:.4g} steps={int(row['optimizer_steps'])} "
                f"time={row['update_wall_s']:.2f}s",
                flush=True,
            )
        if update % int(p.get("checkpoint_every_updates", 25)) == 0 or update == n_updates:
            torch.save({
                "update": update,
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": algo.optimizer.state_dict(),
                "seed": run_seed,
                "config": raw,
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "python_rng_state": random.getstate(),
            }, checkpoint_dir / f"ppo_update_{update:04d}.pt")

    total_wall = time.perf_counter() - start_all
    # Save training log and metrics.
    log_path = results_dir / "ppo_training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if episode_rows:
        ep_log_path = results_dir / "ppo_episode_returns.csv"
        with ep_log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(episode_rows[0].keys()))
            writer.writeheader()
            writer.writerows(episode_rows)
    torch.save({
        "update": n_updates,
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": algo.optimizer.state_dict(),
        "seed": run_seed,
        "config": raw,
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }, checkpoint_dir / "ppo_final.pt")

    eval_env = HybridMECEnv(
        project_root, batch_size=1, config_path=config_path,
        table_path=table_path, trajectory_path=trajectory_path, metrics_path=metrics_path,
    )
    deterministic_metrics = deterministic_evaluate(eval_env, policy)
    (results_dir / "deterministic_eval.json").write_text(
        json.dumps(deterministic_metrics, indent=2), encoding="utf-8"
    )
    deterministic_feasible = bool(deterministic_metrics["feasible"][0])
    deterministic_cost = float(deterministic_metrics["raw_cost"][0])
    if deterministic_feasible:
        deterministic_plan = eval_env.get_episode_plan(0)
        save_plan(
            results_dir, deterministic_plan,
            {"slot_duration_s": eval_env.dt, "Emax_J": eval_env.Emax,
             "queue_empty_tol_bits": eval_env.tol},
            0, n_updates, deterministic_cost,
            prefix="p1_plan_deterministic",
        )

    # Training diagnostics; no smoothing is applied to the raw reward trace.
    xs = np.asarray([int(r["update"]) for r in rows])
    raw_returns = np.asarray([float(r["episode_return_mean"]) for r in rows], dtype=float)
    ma_returns = np.asarray([float(r["return_ma20"]) for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs, raw_returns, alpha=0.35, linewidth=0.8, label="Mean episode return")
    ax.plot(xs, ma_returns, linewidth=1.8, label="Moving average (20 updates)")
    ax.set_xlabel("PPO update")
    ax.set_ylabel("Episode return")
    ax.set_title("P1-B Hybrid PPO training reward")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "ppo_reward_convergence.png", dpi=180)
    plt.close(fig)

    if episode_rows:
        ep_xs = np.asarray([int(r["episode"]) for r in episode_rows], dtype=int)
        ep_ret = np.asarray([float(r["episode_return"]) for r in episode_rows], dtype=float)
        # 100-episode trailing moving average (MA100), without plotting raw per-episode spikes.
        win = 100
        csum = np.cumsum(np.insert(ep_ret, 0, 0.0))
        counts = np.minimum(np.arange(1, len(ep_ret) + 1), win)
        starts = np.maximum(0, np.arange(len(ep_ret)) + 1 - win)
        ma100 = (csum[1:] - csum[starts]) / counts
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot(ep_xs, ma100, linewidth=1.8, color="#1f77b4", label="Episode return")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode return")
        ax.set_title("P1-B Hybrid PPO training reward")
        ax.set_xlim(1, int(ep_xs[-1]))
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(results_dir / "ppo_reward_vs_episode.png", dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(xs, [r["feasible_rate"] for r in rows], linewidth=1.3)
    ax.set_xlabel("PPO update")
    ax.set_ylabel("Hard-feasible episode fraction")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("P1-B terminal hard-feasibility rate")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "ppo_feasibility_rate.png", dpi=180)
    plt.close(fig)

    final = {
        "status": "P1B_TRAINING_COMPLETED",
        "updates_requested": n_updates,
        "updates_completed": len(rows),
        "episodes_per_update": batch_size,
        "episodes_total": n_updates * batch_size,
        "horizon_slots": env.N,
        "seed": run_seed,
        "initialization_mode": (
            "full_resume" if resume_from is not None else
            "policy_only_warm_start" if warm_start_from is not None else
            "cold_start"
        ),
        "warm_start_from": None if warm_start_from is None else str(warm_start_from),
        "optimizer_reinitialized": bool(warm_start_from is not None),
        "optimizer_state_fresh": bool(resume_from is None),
        "policy_weights_loaded_from_checkpoint": bool(warm_start_from is not None),
        "round_rng_seed": run_seed,
        "rng_reseeded_for_round": bool(resume_from is None),
        "device": device,
        "wall_time_s": total_wall,
        "best_feasible_plan_found": best_plan_found,
        "best_feasible_raw_cost": None if not best_plan_found else float(best_j),
        "final_update_return": float(rows[-1]["episode_return_mean"]),
        "final_return_ma20": float(rows[-1]["return_ma20"]),
        "final_update_feasible_rate": float(rows[-1]["feasible_rate"]),
        "deterministic_eval_feasible": deterministic_feasible,
        "deterministic_eval_raw_cost": deterministic_cost,
        "deterministic_plan_exported": deterministic_feasible,
        "deterministic_eval_return": float(deterministic_metrics["returns"][0]),
        "deterministic_eval_terminal_violation": float(deterministic_metrics["terminal_violation"][0]),
        "E_prop_J": env.E_prop,
        "Emax_J": env.Emax,
        "initial_nonprop_energy_budget_J": env.E_rem0,
        "config_path": str(config_path),
        "socp_table_path": str(table_path),
        "trajectory_path": str(trajectory_path),
        "metrics_path": None if metrics_path is None else str(metrics_path),
        "results_dir": str(results_dir),
        "qos_policy": "fixed_base_qos_minimum_power",
        "observation_dim": obs_dim,
        "deterministic_communication_capacity_utilization": float(deterministic_metrics["communication_capacity_utilization"][0]),
        "deterministic_sensing_service_utilization": float(deterministic_metrics["sensing_service_utilization"][0]),
        "deterministic_empty_queue_communication_slots": int(deterministic_metrics["empty_queue_communication_slots"][0]),
        "empty_queue_communication_mask": True,
        "note": "A completed training run is not by itself proof of convergence or P1 hard feasibility; inspect reward, feasibility, and plan artifacts.",
    }
    (results_dir / "p1b_training_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("[P1-B] training complete", json.dumps(final, ensure_ascii=False), flush=True)
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--episodes-per-update", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    init_group = parser.add_mutually_exclusive_group()
    init_group.add_argument("--resume-from", type=Path, default=None,
                            help="Full interrupted-run resume: restore model, optimizer and RNG state.")
    init_group.add_argument("--warm-start-from", type=Path, default=None,
                            help="Policy-only warm start: load model weights only; reset optimizer and RNG for this run.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--trajectory", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None,
                        help="Trajectory metrics JSON containing propulsion_energy_J.")
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()
    train(args.root, updates=args.updates,
          episodes_per_update=args.episodes_per_update,
          seed=args.seed, device=args.device, resume_from=args.resume_from,
          warm_start_from=args.warm_start_from,
          config_path=args.config, table_path=args.table,
          trajectory_path=args.trajectory, metrics_path=args.metrics,
          results_dir=args.results_dir)


if __name__ == "__main__":
    main()
