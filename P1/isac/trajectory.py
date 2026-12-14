from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np


@dataclass(frozen=True)
class SchedulerTrajectory:
    slot_index: np.ndarray
    slot_start_time_s: np.ndarray
    q_m: np.ndarray
    euler_rad: np.ndarray


def load_scheduler_trajectory(
    csv_path: str | Path,
    n_slots: int,
    slot_duration_s: float,
) -> SchedulerTrajectory:
    """Load the Phase12 CSV and sample slot-start geometry.

    TeX uses a fixed geometry per slot. The implementation convention is
    t_n=(n-1)*Delta (start of slot n), so slot 1 uses the initial t=0 state.
    The t=180 terminal sample is not an additional scheduling slot.
    """
    path = Path(csv_path)
    rows: list[dict[str, str]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        rows.extend(csv.DictReader(f))
    if len(rows) < 2:
        raise ValueError(f"Trajectory CSV has insufficient rows: {path}")
    t = np.asarray([float(r["t_s"]) for r in rows])
    q = np.asarray([[float(r[k]) for k in ("x_m", "y_m", "z_m")] for r in rows])
    euler = np.asarray([[float(r[k]) for k in ("phi_rad", "theta_rad", "psi_rad")] for r in rows])
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("Trajectory timestamps must be strictly increasing")
    slot_time = np.arange(int(n_slots), dtype=float) * float(slot_duration_s)
    if slot_time[-1] > t[-1] + 1e-9:
        raise ValueError(
            f"Trajectory ends at {t[-1]:.3f}s but P1 needs slot-start sample "
            f"at {slot_time[-1]:.3f}s"
        )
    q_slot = np.column_stack([np.interp(slot_time, t, q[:, j]) for j in range(3)])
    # Euler angles are interpolated componentwise. The initializer uses a
    # continuous small-angle attitude trajectory, so no +/-pi wrap occurs.
    euler_slot = np.column_stack([
        np.interp(slot_time, t, euler[:, j]) for j in range(3)
    ])
    return SchedulerTrajectory(
        slot_index=np.arange(1, int(n_slots) + 1, dtype=int),
        slot_start_time_s=slot_time,
        q_m=q_slot,
        euler_rad=euler_slot,
    )
