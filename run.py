"""Entry point for the five-target continuous-time experiment."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import zipfile

from experiment import Experiment

ROOT = Path(__file__).resolve().parent


def select_run(args):
    if args.action == "replay":
        exp = Experiment.create("reference")
        with zipfile.ZipFile(ROOT / "data/reference.zip") as archive:
            exp.import_rounds(zipfile.Path(archive))
        return exp
    selected = args.resume or args.run_dir
    if selected is None:
        route = args.route or "original"
        return Experiment.create(route) if args.action == "train" else Experiment.latest(route)

    folder = selected.resolve()
    if not folder.is_dir():
        raise ValueError(f"Run directory not found: {folder}")
    if folder in (ROOT/"results/original", ROOT/"results/alt") and (folder/"history.csv").is_file():
        if args.route and args.route != folder.name:
            raise ValueError("The selected route does not match the old run.")
        exp = Experiment.create(folder.name, imported_from=str(folder))
        exp.import_rounds(folder)
        return exp
    exp = Experiment(folder)
    manifest = exp.joint / "run_manifest.json"
    if not manifest.is_file():
        raise ValueError(f"Expected a timestamped run directory containing {manifest.relative_to(folder)}")
    meta = json.loads(manifest.read_text(encoding="utf8"))
    if args.resume and meta.get("mode") != "train":
        raise ValueError("A reference replay has no PPO checkpoints and cannot be resumed.")
    if args.route and args.route != meta["route"]:
        raise ValueError("The selected route does not match the experiment.")
    return exp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "replay", "report"),
                        help="train or resume, replay the bundled run, or refresh a training report")
    parser.add_argument("--route", choices=("original", "alt"), help="default: original")
    parser.add_argument("--resume", type=Path, help="train only: resume a specific experiment")
    parser.add_argument("--run-dir", type=Path, help="report only: use a specific experiment")
    args = parser.parse_args()
    if args.resume and args.action != "train":
        parser.error("--resume requires train")
    if args.run_dir and args.action != "report":
        parser.error("--run-dir requires report")
    if args.action == "replay" and args.route == "alt":
        parser.error("The bundled reference uses the original route.")
    if not __debug__:
        parser.error("Run without -O so all validation checks are enabled.")
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        exp = select_run(args)
    except ValueError as exc:
        parser.error(str(exc))
    os.environ["CT_RUN_DIR"] = str(exp.root)
    print("Output directory:", exp.root, flush=True)
    if args.action == "train":
        from beams import controls, p1
        import joint
        initial = exp.p1(0)
        if not exp.history.exists():
            if not (initial / "p1b_training_summary.json").exists():
                p1(controls(), initial, 2.5)
            if not (initial / "p1_plan_best.csv").exists():
                raise RuntimeError("Initial PPO training found no feasible plan. Check " + str(initial))
        joint.main()
    if not exp.history.is_file():
        parser.error(f"No history found in {exp.root}. Run train first.")
    if args.action != "replay":
        from round_plots import render_history
        render_history(exp, refresh=args.action == "report")
    for name in ("verify", "refine", "plots", "profiles"):
        print(f"Running {name} ...", flush=True)
        runpy.run_path(str(ROOT / (name + ".py")), run_name="__main__")
    print("Final plan:", exp.final)
    print("Analysis:", exp.analysis)


if __name__ == "__main__":
    main()
