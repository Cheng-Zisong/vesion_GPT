from pathlib import Path
import argparse
import sys
import yaml
import numpy as np
import torch
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mec.queues import HybridMECEnv
from rl.model import HybridActorCritic
from rl.rollout import collect_rollout_batch
from rl.ppo import PPOTrainer
from utils.run_paths import latest_run_dir


def main():
    parser = argparse.ArgumentParser(description="P1-B smoke test using a timestamped SOCP-table run")
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    run_dir = args.run_dir
    if run_dir is None:
        run_dir = latest_run_dir(ROOT, "socp_table.npz")
    elif not run_dir.is_absolute():
        run_dir = ROOT / run_dir

    torch.set_num_threads(1)
    raw = yaml.safe_load((ROOT / "config/baseline_k3.yaml").read_text())
    raw["ppo"]["update_epochs"] = 1
    raw["ppo"]["minibatch_size"] = 256
    env = HybridMECEnv(
        ROOT, batch_size=2,
        table_path=run_dir / "socp_table.npz",
        trajectory_path=ROOT / "data/trajectory_at_scheduler_grid.csv",
    )
    policy = HybridActorCritic(obs_dim=env.reset(2).shape[1], n_targets=env.K, hidden=(256, 256))
    rollout, metrics = collect_rollout_batch(env, policy, batch_size=2)
    algo = PPOTrainer(policy, raw, device="cpu")
    update = algo.update(rollout)
    assert rollout["obs"].shape == (90, 2, env.obs_dim)
    assert np.all(np.isfinite(rollout["old_logp"]))
    assert np.all(np.isfinite(rollout["rewards"]))
    assert np.all(np.isfinite(list(update.values())))
    assert metrics["feasible"].shape == (2,)
    assert np.all(metrics["terminal_violation"] >= 0.0)
    result = {
        "status": "P1B_SMOKE_TEST_PASSED",
        "run_dir": str(run_dir),
        "episodes": 2,
        "horizon": 90,
        "observation_dim": env.obs_dim,
        "optimizer_steps": update["optimizer_steps"],
        "mean_return": float(np.mean(metrics["returns"])),
        "feasible_count": int(np.sum(metrics["feasible"])),
        "terminal_violation": metrics["terminal_violation"].tolist(),
    }
    (run_dir / "smoke_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
