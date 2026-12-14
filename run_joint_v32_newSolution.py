"""V32 New Solution launcher (Paper 20: P1 margined SOCP+HPPO <-> P2 fixed-beam pure-propulsion SCP)."""
from __future__ import annotations
from pathlib import Path
import sys

import run_joint_p1_p2

ROOT = Path(__file__).resolve().parent


def build_default_argv(extra: list[str]) -> list[str]:
    argv = list(extra)
    if "--global-config" not in argv:
        argv += ["--global-config", str(ROOT / "config" / "global_k3_h80_60Mbit.yaml")]
    if "--quiet-p1-table" not in argv:
        argv.append("--quiet-p1-table")
    if "--p1-reserve-fallback" not in argv:
        argv.append("--p1-reserve-fallback")
    if "--threads" not in argv:
        argv += ["--threads", "1"]
    return argv


def main(extra: list[str] | None = None) -> int:
    cli = sys.argv[1:] if extra is None else list(extra)
    saved = sys.argv
    try:
        sys.argv = [str(ROOT / "run_joint_v32_newSolution.py"), *build_default_argv(cli)]
        return run_joint_p1_p2.main()
    finally:
        sys.argv = saved


if __name__ == "__main__":
    raise SystemExit(main())
