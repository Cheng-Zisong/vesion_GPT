from __future__ import annotations
import argparse
import json
from pathlib import Path

from p2.visualization import generate_comparison_plots


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Generate P2 initial-vs-final trajectory comparison figures")
    p.add_argument("--results", required=True, help="P2 results directory")
    p.add_argument("--config", default=str(root / "config" / "p2_360.json"))
    p.add_argument("--reference-trajectory", default=None,
                   help="Immutable first-round trajectory CSV; plotted as a dashed reference.")
    args = p.parse_args()
    results = Path(args.results)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    metrics = generate_comparison_plots(
        results / "baseline_trajectory.csv",
        results / "p2_final_trajectory.csv",
        results,
        cfg,
        reference_csv=args.reference_trajectory,
    )
    print("Generated comparison figures in", results)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
