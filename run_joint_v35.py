"""V35 joint AO wrapper. Select --p2-solver sparse_sqp for the revised P2."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    import run_joint_p1_p2

    args = list(sys.argv[1:] if argv is None else argv)
    if "--global-config" not in args:
        args = ["--global-config", str(ROOT / "config" / "global_k3_h80_60Mbit.yaml")] + args
    # The joint parser supplies the default or recovers the saved backend on resume.
    sys.argv = [str(ROOT / "run_joint_p1_p2.py")] + args
    return int(run_joint_p1_p2.main())


if __name__ == "__main__":
    raise SystemExit(main())
