from pathlib import Path
import argparse
import sys
import json
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mec.queues import HybridMECEnv
from rl.model import HybridActorCritic
from rl.trainer import save_plan
from utils.run_paths import latest_run_dir


def main():
    parser = argparse.ArgumentParser(description="Export deterministic P1 plan from a timestamped run")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="Default: newest results/<timestamp>/ containing checkpoints/ppo_final.pt")
    args = parser.parse_args()
    run_dir = args.run_dir
    if run_dir is None:
        run_dir = latest_run_dir(ROOT, Path("checkpoints") / "ppo_final.pt")
    elif not run_dir.is_absolute():
        run_dir = ROOT / run_dir

    raw = yaml.safe_load((ROOT / "config/baseline_k3.yaml").read_text())
    torch.set_num_threads(int(raw["ppo"].get("torch_num_threads", 1)))
    env = HybridMECEnv(
        ROOT, batch_size=1,
        table_path=run_dir / "socp_table.npz",
        trajectory_path=ROOT / "data/trajectory_at_scheduler_grid.csv",
    )
    obs_dim = int(env.reset(1).shape[1])
    policy = HybridActorCritic(obs_dim, env.K, tuple(raw["ppo"]["hidden"]))
    checkpoint = torch.load(run_dir / "checkpoints/ppo_final.pt", map_location="cpu", weights_only=False)
    policy.load_state_dict(checkpoint["model_state_dict"])
    obs = env.reset(1)
    for _ in range(env.N):
        action = policy.act(obs, env.action_context(), deterministic=True)
        _, done, _ = env.step(action)
        if done:
            break
        obs = env.observe()
    metrics = env.episode_metrics()
    (run_dir / "deterministic_eval.json").write_text(
        json.dumps({k: v.tolist() for k, v in metrics.items()}, indent=2), encoding="utf-8"
    )
    if not bool(metrics["feasible"][0]):
        raise SystemExit("Final deterministic policy did not pass terminal hard feasibility")
    plan = env.get_episode_plan(0)
    save_plan(run_dir, plan,
              {"slot_duration_s": env.dt, "Emax_J": env.Emax, "queue_empty_tol_bits": env.tol},
              0, int(checkpoint["update"]), float(metrics["raw_cost"][0]),
              prefix="p1_plan_deterministic")
    print({
        "status": "DETERMINISTIC_P1_PLAN_EXPORTED",
        "run_dir": str(run_dir),
        "raw_cost": float(metrics["raw_cost"][0]),
        "completion_times_s": metrics["completion_times"][0].tolist(),
        "E_total_J": float(metrics["E_total"][0]),
        "terminal_violation": float(metrics["terminal_violation"][0]),
    })


if __name__ == "__main__":
    main()
