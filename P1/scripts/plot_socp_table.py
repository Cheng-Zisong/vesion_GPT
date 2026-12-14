from __future__ import annotations

from pathlib import Path
import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.run_paths import latest_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot P1-A SOCP feasibility windows")
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.table is None:
        run_dir = latest_run_dir(ROOT, "socp_table.npz")
        args.table = run_dir / "socp_table.npz"
    elif not args.table.is_absolute():
        args.table = ROOT / args.table
        run_dir = args.table.parent
    else:
        run_dir = args.table.parent
    if args.output is None:
        args.output = run_dir / "socp_feasibility_timeline.png"
    elif not args.output.is_absolute():
        args.output = ROOT / args.output

    z = np.load(args.table, allow_pickle=False)
    feasible = z["feasible"]
    times = z["slot_start_time_s"]
    K = z["sensing_bits"].shape[-1]
    fig, axes = plt.subplots(K, 1, figsize=(12, 2.25 * K), sharex=True, constrained_layout=True)
    if K == 1:
        axes = [axes]
    for k, ax in enumerate(axes, start=1):
        a_sense = k
        a_joint = (K + 1) + k
        ax.scatter(times[feasible[:, a_sense]], np.ones(np.sum(feasible[:, a_sense])),
                   marker="s", s=45, label="sensing only", alpha=0.9)
        ax.scatter(times[feasible[:, a_joint]], np.zeros(np.sum(feasible[:, a_joint])),
                   marker="o", s=45, label="joint comm+sensing", alpha=0.9)
        ax.set_yticks([0, 1], ["Joint", "Sense-only"])
        ax.set_ylim(-0.5, 1.5)
        ax.set_ylabel(f"Target {k}")
        ax.grid(True, axis="x", alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Slot-start time (s)")
    axes[-1].set_xlim(times.min() - 1, times.max() + 1)
    fig.suptitle("P1-A: ISAC QoS-feasible sensing opportunities along the initial trajectory", fontsize=13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
