from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REQUIRED = [
    "time_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s", "Eprop_J"
]


def _load_trajectory(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Trajectory CSV {path} missing columns: {missing}")
    if len(df) < 2:
        raise ValueError(f"Trajectory CSV {path} must contain at least two samples")
    vals = df[_REQUIRED].to_numpy(float)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"Trajectory CSV {path} contains non-finite values")
    if np.any(np.diff(df["time_s"].to_numpy(float)) <= 0):
        raise ValueError(f"Trajectory CSV {path} time_s must be strictly increasing")
    return df


def _aligned(b: pd.DataFrame, f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tb = b["time_s"].to_numpy(float)
    tf = f["time_s"].to_numpy(float)
    if len(tb) != len(tf) or not np.allclose(tb, tf, atol=1e-10, rtol=0.0):
        raise ValueError("Baseline/final trajectory grids differ; comparison requires the same time grid")
    return b, f


def _speed(df: pd.DataFrame) -> np.ndarray:
    return np.linalg.norm(df[["vx_m_s", "vy_m_s", "vz_m_s"]].to_numpy(float), axis=1)


def _segment_power(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    t = df["time_s"].to_numpy(float)
    e = df["Eprop_J"].to_numpy(float)
    dt = np.diff(t)
    p = np.diff(e) / dt
    tm = 0.5 * (t[:-1] + t[1:])
    return tm, p


def _savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def comparison_metrics(b: pd.DataFrame, f: pd.DataFrame) -> dict:
    b, f = _aligned(b, f)
    qb = b[["x_m", "y_m", "z_m"]].to_numpy(float)
    qf = f[["x_m", "y_m", "z_m"]].to_numpy(float)
    d3 = np.linalg.norm(qf - qb, axis=1)
    d2 = np.linalg.norm(qf[:, :2] - qb[:, :2], axis=1)
    dz = qf[:, 2] - qb[:, 2]
    vb, vf = _speed(b), _speed(f)
    dv = vf - vb
    _, pb = _segment_power(b)
    _, pf = _segment_power(f)
    eb = float(b["Eprop_J"].iloc[-1])
    ef = float(f["Eprop_J"].iloc[-1])
    drop = eb - ef
    return {
        "baseline_Eprop_J": eb,
        "final_Eprop_J": ef,
        "Eprop_drop_J": drop,
        "Eprop_drop_percent": 100.0 * drop / eb if abs(eb) > 1e-12 else None,
        "max_3d_position_deviation_m": float(np.max(d3)),
        "rms_3d_position_deviation_m": float(np.sqrt(np.mean(d3**2))),
        "final_3d_position_deviation_from_baseline_m": float(d3[-1]),
        "max_planar_position_deviation_m": float(np.max(d2)),
        "max_abs_altitude_change_m": float(np.max(np.abs(dz))),
        "rms_altitude_change_m": float(np.sqrt(np.mean(dz**2))),
        "baseline_altitude_range_m": [float(b["z_m"].min()), float(b["z_m"].max())],
        "final_altitude_range_m": [float(f["z_m"].min()), float(f["z_m"].max())],
        "max_abs_speed_change_m_s": float(np.max(np.abs(dv))),
        "rms_speed_change_m_s": float(np.sqrt(np.mean(dv**2))),
        "baseline_speed_range_m_s": [float(np.min(vb)), float(np.max(vb))],
        "final_speed_range_m_s": [float(np.min(vf)), float(np.max(vf))],
        "baseline_mean_propulsion_power_W": float(np.mean(pb)),
        "final_mean_propulsion_power_W": float(np.mean(pf)),
        "max_abs_segment_power_change_W": float(np.max(np.abs(pf - pb))),
    }


def generate_comparison_plots(
    baseline_csv: str | Path,
    final_csv: str | Path,
    output_dir: str | Path,
    cfg: dict | None = None,
    reference_csv: str | Path | None = None,
) -> dict:
    """Generate per-round trajectory diagnostics with a persistent initial reference.

    ``baseline_csv`` is this P2 call's input (normally the previous outer-round
    incumbent); ``final_csv`` is this call's final candidate. ``reference_csv``
    is the immutable first-round trajectory. If omitted, the current input is
    treated as the initial trajectory. The initial reference is always drawn as
    a dashed line, so every later-round plot retains the original context.
    No interpolation is used: all curves must share the same time grid.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    b, f = _aligned(_load_trajectory(baseline_csv), _load_trajectory(final_csv))
    ref = b if reference_csv is None else _load_trajectory(reference_csv)
    ref, f = _aligned(ref, f)
    # A first-round input and its immutable reference are identical. Avoid
    # drawing the same line twice; later rounds show all three trajectories.
    same_ref_as_input = (
        len(ref) == len(b)
        and np.allclose(ref["time_s"].to_numpy(float), b["time_s"].to_numpy(float), atol=1e-10, rtol=0.0)
        and np.allclose(ref[["x_m", "y_m", "z_m"]].to_numpy(float),
                        b[["x_m", "y_m", "z_m"]].to_numpy(float), atol=1e-10, rtol=0.0)
    )
    t = b["time_s"].to_numpy(float)
    ref_t = ref["time_s"].to_numpy(float)
    if reference_csv is not None:
        import shutil
        shutil.copy2(reference_csv, out / "initial_reference_trajectory.csv")
    else:
        import shutil
        shutil.copy2(baseline_csv, out / "initial_reference_trajectory.csv")

    def _plot_triplet(ax, x_base, y_base, x_ref, y_ref, x_final, y_final,
                      base_label, ref_label, final_label):
        if not same_ref_as_input:
            ax.plot(x_base, y_base, color="0.55", linewidth=1.3, alpha=0.8, label=base_label)
        ax.plot(x_ref, y_ref, color="black", linestyle="--", linewidth=1.8, alpha=0.85, label=ref_label)
        ax.plot(x_final, y_final, linewidth=2.0, label=final_label)

    # 1) Altitude comparison.
    plt.figure(figsize=(9.2, 4.8))
    _plot_triplet(plt.gca(), t, b["z_m"], ref_t, ref["z_m"], t, f["z_m"],
                  "Previous-round input", "Original initial trajectory", "P2 final trajectory")
    plt.xlabel("Time (s)")
    plt.ylabel("Altitude z (m)")
    plt.title("Altitude Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    _savefig(out / "height_compare.png")

    # 2) 2-D XY trajectory comparison.
    plt.figure(figsize=(7.4, 7.0))
    _plot_triplet(plt.gca(), b["x_m"], b["y_m"], ref["x_m"], ref["y_m"],
                  f["x_m"], f["y_m"], "Previous-round input",
                  "Original initial trajectory", "P2 final trajectory")
    plt.scatter([b["x_m"].iloc[0]], [b["y_m"].iloc[0]], marker="o", s=55, label="Start")
    plt.scatter([b["x_m"].iloc[-1]], [b["y_m"].iloc[-1]], marker="x", s=70, label="Terminal target")
    if cfg is not None:
        scenario = cfg.get("scenario", {})
        if "bs" in scenario:
            bs = np.asarray(scenario["bs"], dtype=float)
            plt.scatter([bs[0]], [bs[1]], marker="s", s=55, label="BS")
        targets = np.asarray(scenario.get("targets", []), dtype=float)
        if targets.ndim == 2 and targets.shape[0] > 0 and targets.shape[1] >= 2:
            plt.scatter(targets[:, 0], targets[:, 1], marker="^", s=45, label="Targets")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("2-D Trajectory Comparison")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    _savefig(out / "trajectory2d_compare.png")

    # 3) Speed comparison.
    vb, vf = _speed(b), _speed(f)
    plt.figure(figsize=(9.2, 4.8))
    vr = _speed(ref)
    _plot_triplet(plt.gca(), t, vb, ref_t, vr, t, vf, "Previous-round input",
                  "Original initial trajectory", "P2 final trajectory")
    plt.xlabel("Time (s)")
    plt.ylabel("Speed |v| (m/s)")
    plt.title("Speed Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    _savefig(out / "speed_compare.png")

    # 4) Propulsion power comparison from cumulative Eprop.
    tm_b, pb = _segment_power(b)
    tm_f, pf = _segment_power(f)
    if not np.allclose(tm_b, tm_f, atol=1e-10, rtol=0.0):
        raise ValueError("Baseline/final power grids differ")
    plt.figure(figsize=(9.2, 4.8))
    tm_r, pr = _segment_power(ref)
    if not np.allclose(tm_r, tm_b, atol=1e-10, rtol=0.0):
        raise ValueError("Reference/baseline propulsion-power grids differ")
    if not same_ref_as_input:
        plt.plot(tm_b, pb, color="0.55", linewidth=1.3, alpha=0.8, label="Previous-round input")
    plt.plot(tm_r, pr, color="black", linestyle="--", linewidth=1.8, alpha=0.85,
             label="Original initial trajectory")
    plt.plot(tm_f, pf, linewidth=2.0, label="P2 final trajectory")
    plt.xlabel("Time (s)")
    plt.ylabel("Average propulsion power (W)")
    plt.title("Propulsion Power Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    _savefig(out / "power_compare.png")

    # 5) Position deviation from the initial trajectory.
    qb = b[["x_m", "y_m", "z_m"]].to_numpy(float)
    qf = f[["x_m", "y_m", "z_m"]].to_numpy(float)
    qr = ref[["x_m", "y_m", "z_m"]].to_numpy(float)
    d3 = np.linalg.norm(qf - qb, axis=1)
    d_input_ref = np.linalg.norm(qb - qr, axis=1)
    d_final_ref = np.linalg.norm(qf - qr, axis=1)
    plt.figure(figsize=(9.2, 4.8))
    if not same_ref_as_input:
        plt.plot(t, d_input_ref, color="0.55", linewidth=1.3, alpha=0.8,
                 label="Previous-round input vs original initial")
    plt.plot(t, d_final_ref, linewidth=2.0, label="P2 final vs original initial")
    plt.xlabel("Time (s)")
    plt.ylabel("Position deviation (m)")
    plt.title("Position Deviation from Original Initial Trajectory")
    plt.grid(True, alpha=0.3)
    _savefig(out / "position_deviation.png")

    metrics = comparison_metrics(b, f)
    metrics["reference_trajectory"] = str(Path(reference_csv).resolve()) if reference_csv is not None else str(Path(baseline_csv).resolve())
    metrics["reference_is_same_as_current_input"] = bool(same_ref_as_input)
    (out / "trajectory_comparison_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics
