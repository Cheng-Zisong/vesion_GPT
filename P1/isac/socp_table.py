from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import os
import time
import numpy as np

from .channel import build_isac_channels
from .config import ISACConfig
from .socp import ISACSOCPTableBuilder, SocpEntry
from .trajectory import SchedulerTrajectory


@dataclass
class SocpTable:
    feasible: np.ndarray
    p_tx_w: np.ndarray
    capacity_bits: np.ndarray
    sensing_bits: np.ndarray
    gamma_c: np.ndarray
    gamma_s: np.ndarray
    w_c: np.ndarray
    w_s: np.ndarray
    status: np.ndarray
    trajectory: SchedulerTrajectory
    backend: str

    @property
    def n_slots(self) -> int:
        return int(self.feasible.shape[0])

    @property
    def n_actions(self) -> int:
        return int(self.feasible.shape[1])

    @property
    def n_targets(self) -> int:
        return int(self.sensing_bits.shape[-1])

    def features(self) -> np.ndarray:
        """Per-action observation features [chi, Ptx, C, s_1,...,s_K]."""
        return np.concatenate([
            self.feasible[..., None].astype(float),
            self.p_tx_w[..., None],
            self.capacity_bits[..., None],
            self.sensing_bits,
        ], axis=-1)

    def save(self, output_dir: str | Path, cfg: ISACConfig,
             slot_duration_s: float, task_bits: np.ndarray | None = None) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if task_bits is not None:
            task_bits = np.asarray(task_bits, dtype=float).reshape(-1)
            if task_bits.size != self.n_targets:
                raise ValueError(
                    f"task_bits length {task_bits.size} does not match n_targets={self.n_targets}"
                )
            if np.any(task_bits < 0.0) or not np.all(np.isfinite(task_bits)):
                raise ValueError("task_bits must be finite and non-negative")
        np.savez_compressed(
            out / "socp_table.npz",
            feasible=self.feasible,
            p_tx_w=self.p_tx_w,
            capacity_bits=self.capacity_bits,
            sensing_bits=self.sensing_bits,
            gamma_c=self.gamma_c,
            gamma_s=self.gamma_s,
            w_c=self.w_c,
            w_s=self.w_s,
            status=self.status,
            features=self.features(),
            slot_index=self.trajectory.slot_index,
            slot_start_time_s=self.trajectory.slot_start_time_s,
            q_m=self.trajectory.q_m,
            euler_rad=self.trajectory.euler_rad,
            metadata_json=json.dumps({
                "schema_version": "base_qos_v2",
                "backend": self.backend,
                "slot_duration_s": slot_duration_s,
                "n_slots": self.n_slots,
                "n_actions": self.n_actions,
                "n_targets": self.n_targets,
                "action_feature_order": ["feasible", "p_tx_w", "capacity_bits", "sensing_bits..."],
                "action_index": "index = c*(K+1)+kappa; c in {0,1}; kappa in {0,...,K}",
                "trajectory_sampling": "slot starts t_n=(n-1)*Delta",
                "qos_policy": "margined_socp_base_rate_v32",
                "sinr_margin_db": float(cfg.sinr_margin_db),
                "sinr_margin_factor": float(cfg.sinr_margin_factor),
                "p_res_w": cfg.p_res_w,
                "pmax_w": cfg.pmax_w,
                "reserve_fraction": cfg.reserve_fraction,
                "gamma_c_base": cfg.gamma_c_base,
                "gamma_s_base": cfg.gamma_s_base,
                "gamma_c_design": cfg.gamma_c_design,
                "gamma_s_design": cfg.gamma_s_design,
                "sigma_b2_w": cfg.sigma_b2_w,
                "sigma_s2_w": cfg.sigma_s2_w,
            }, ensure_ascii=False),
        )

        csv_path = out / "socp_table_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            sensing_headers = [f"sensing_target_{k+1}_bits" for k in range(self.n_targets)]
            writer.writerow([
                "slot", "time_s", "c", "kappa", "feasible",
                "P_tx_W", "C_bits", *sensing_headers,
                "gamma_c", "gamma_s", "solver_status",
            ])
            for n in range(self.n_slots):
                for c in (0, 1):
                    for k in range(self.n_targets + 1):
                        a = c * (self.n_targets + 1) + k
                        writer.writerow([
                            int(self.trajectory.slot_index[n]),
                            float(self.trajectory.slot_start_time_s[n]),
                            c, k, int(self.feasible[n, a]),
                            float(self.p_tx_w[n, a]), float(self.capacity_bits[n, a]),
                            *[float(v) for v in self.sensing_bits[n, a]],
                            float(self.gamma_c[n, a]), float(self.gamma_s[n, a]),
                            str(self.status[n, a]),
                        ])

        feasible_non_silent = int(np.sum(self.feasible) - self.n_slots)
        non_silent = self.n_slots * (self.n_actions - 1)
        infeasible = non_silent - feasible_non_silent
        status_counts: dict[str, int] = {}
        for item in self.status.ravel():
            key = str(item).split(";")[0]
            status_counts[key] = status_counts.get(key, 0) + 1

        action_counts = []
        for c in (0, 1):
            for k in range(self.n_targets + 1):
                a = c * (self.n_targets + 1) + k
                action_counts.append(
                    f"- `(c={c}, kappa={k})`: {int(self.feasible[:, a].sum())}/{self.n_slots} feasible"
                )

        sensing_windows = []
        for k in range(self.n_targets):
            per_slot_joint = np.zeros(self.n_slots, dtype=float)
            for c in (0, 1):
                a = c * (self.n_targets + 1) + (k + 1)
                mask = self.feasible[:, a]
                times = self.trajectory.slot_start_time_s[mask]
                bits = self.sensing_bits[mask, a, k]
                time_span = "none" if len(times) == 0 else f"{times.min():.1f}–{times.max():.1f} s"
                sensing_windows.append(
                    f"- Target {k+1}, c={c}: {int(mask.sum())} feasible slots; "
                    f"window {time_span}; sum of per-slot table service {bits.sum()/1e6:.3f} Mbit"
                )
                if c == 1:
                    per_slot_joint[mask] = bits
            joint_total = float(per_slot_joint.sum())
            positive = np.sort(per_slot_joint[per_slot_joint > 0.0])[::-1]
            required = None
            target_task = None if task_bits is None else float(task_bits[k])
            cumulative = np.cumsum(positive)
            if target_task is not None and len(cumulative):
                hit = np.flatnonzero(cumulative >= target_task)
                if len(hit):
                    required = int(hit[0] + 1)
            if target_task is None:
                task_note = "task-size check omitted (task_bits not supplied)"
            else:
                task_note = (
                    f"minimum top-service opportunities to reach {target_task/1e6:.3f} Mbit: "
                    f"{'not reached' if required is None else required}"
                )
            sensing_windows.append(
                f"- Target {k+1}, joint-mode service envelope: {joint_total/1e6:.3f} Mbit; "
                f"{task_note}"
            )

        report = [
            "# P1-A base-QoS physical-layer table build report",
            "",
            f"- Solver backend: `{self.backend}`",
            f"- Slots: {self.n_slots}",
            f"- Actions per slot: {self.n_actions}",
            f"- Non-silent action entries: {non_silent}",
            f"- Feasible non-silent entries: {feasible_non_silent}",
            f"- Infeasible non-silent entries: {infeasible}",
            f"- Numerical joint-solver failures: {sum(v for k, v in status_counts.items() if 'NUMERICAL' in k or 'FAILURE' in k)}",
            f"- Reserved P1 transmit power: {cfg.p_res_w:.6g} W",
            f"- Full P2 transmit limit: {cfg.pmax_w:.6g} W",
            f"- Communication base SINR: {cfg.gamma_c_base:.9g}",
            f"- Sensing base SINR: {cfg.gamma_s_base:.9g}",
            f"- Thermal noise (comm): {cfg.sigma_b2_w:.9e} W",
            f"- Thermal noise (sensing): {cfg.sigma_s2_w:.9e} W",
            "",
            "## Feasible entries by action",
            "",
            *action_counts,
            "",
            "## Per-target sensing opportunity",
            "",
            *sensing_windows,
            "",
            "## Entry status counts",
            "",
            *[f"- `{key}`: {value}" for key, value in sorted(status_counts.items())],
            "",
            "## Interpretation",
            "",
            "The final P1 design no longer searches `xi_max` and no longer uses `kappa_xi`. "
            "Every active physical-layer response is evaluated directly at the fixed base communication/sensing QoS thresholds.",
            "",
            "The silent action is inserted analytically. Communication-only and sensing-only responses use the exact single-stream minimum-power closed form. Each joint communication+sensing candidate is solved exactly once as a two-beam minimum-power SOCP at the base QoS. An action is admitted only when the physical-unit post-check passes and the required transmit power does not exceed `P_res`.",
            "",
            "The P1-to-P2 robustness headroom is the explicit power reserve `P_res=(1-reserve_fraction)Pmax`; it is not a QoS multiplier.",
            "",
            "## Important scope note",
            "",
            "This is the P1-A physical-layer table only. It does not include PPO, queue scheduling, terminal task completion, or the full P1 reward-convergence acceptance test.",
        ]
        (out / "socp_table_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def _solve_slot_chunk(
    args: tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, ISACConfig, float, str]
):
    """Worker entry point for parallel SOCP table construction (Windows-spawn safe)."""
    slot_indices, q_chunk, euler_chunk, q_bs_m, targets_m, cfg, slot_duration_s, backend = args
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[var] = "1"
    K = len(targets_m)
    n_actions = 2 * (K + 1)
    m = len(slot_indices)
    builder = ISACSOCPTableBuilder(cfg, slot_duration_s, backend=backend)
    feasible = np.zeros((m, n_actions), dtype=bool)
    p_tx = np.zeros((m, n_actions))
    capacity = np.zeros((m, n_actions))
    sensing = np.zeros((m, n_actions, K))
    gamma_c = np.zeros((m, n_actions))
    gamma_s = np.zeros((m, n_actions))
    w_c = np.zeros((m, n_actions, cfg.mt), dtype=np.complex128)
    w_s = np.zeros((m, n_actions, cfg.mt), dtype=np.complex128)
    status = np.full((m, n_actions), "UNSET", dtype="U200")

    for i in range(m):
        channels = build_isac_channels(q_chunk[i], euler_chunk[i], q_bs_m, targets_m, cfg)
        slot_table = builder.solve_slot(channels)
        for c in (0, 1):
            for kappa in range(K + 1):
                a = c * (K + 1) + kappa
                entry: SocpEntry = slot_table[(c, kappa)]
                feasible[i, a] = entry.feasible
                p_tx[i, a] = entry.P_tx_W
                capacity[i, a] = entry.C_bits
                sensing[i, a] = entry.sensing_bits
                gamma_c[i, a] = entry.gamma_c
                gamma_s[i, a] = entry.gamma_s
                status[i, a] = entry.solver_status
                if entry.w_c is not None:
                    w_c[i, a] = entry.w_c
                if entry.w_s is not None:
                    w_s[i, a] = entry.w_s
    return (
        slot_indices, feasible, p_tx, capacity, sensing,
        gamma_c, gamma_s, w_c, w_s, status, builder.backend_name,
    )


def _resolve_socp_workers(n_slots: int, workers: int | None) -> int:
    if workers is not None:
        return max(1, min(int(workers), n_slots))
    env_val = os.environ.get("V33_SOCP_WORKERS")
    if env_val is not None and env_val.strip():
        return max(1, min(int(env_val), n_slots))
    if n_slots < 16:
        return 1
    cpu = os.cpu_count() or 1
    return max(1, min(12, cpu - 2, n_slots))


def build_socp_table(
    trajectory: SchedulerTrajectory,
    q_bs_m: np.ndarray,
    targets_m: np.ndarray,
    cfg: ISACConfig,
    slot_duration_s: float,
    *,
    backend: str = "auto",
    max_slots: int | None = None,
    progress: bool = True,
    workers: int | None = None,
) -> SocpTable:
    N = trajectory.q_m.shape[0]
    if max_slots is not None:
        N = min(N, int(max_slots))
        trajectory = SchedulerTrajectory(
            slot_index=trajectory.slot_index[:N],
            slot_start_time_s=trajectory.slot_start_time_s[:N],
            q_m=trajectory.q_m[:N],
            euler_rad=trajectory.euler_rad[:N],
        )
    K = len(targets_m)
    n_actions = 2 * (K + 1)
    shape = (N, n_actions)
    feasible = np.zeros(shape, dtype=bool)
    p_tx = np.zeros(shape)
    capacity = np.zeros(shape)
    sensing = np.zeros((N, n_actions, K))
    gamma_c = np.zeros(shape)
    gamma_s = np.zeros(shape)
    w_c = np.zeros((N, n_actions, cfg.mt), dtype=np.complex128)
    w_s = np.zeros((N, n_actions, cfg.mt), dtype=np.complex128)
    status = np.full(shape, "UNSET", dtype="U200")

    n_workers = _resolve_socp_workers(N, workers)
    start = time.perf_counter()
    backend_name = ""

    if n_workers <= 1:
        builder = ISACSOCPTableBuilder(cfg, slot_duration_s, backend=backend)
        backend_name = builder.backend_name
        for n in range(N):
            channels = build_isac_channels(
                trajectory.q_m[n], trajectory.euler_rad[n], q_bs_m, targets_m, cfg
            )
            slot_table = builder.solve_slot(channels)
            for c in (0, 1):
                for kappa in range(K + 1):
                    a = c * (K + 1) + kappa
                    entry: SocpEntry = slot_table[(c, kappa)]
                    feasible[n, a] = entry.feasible
                    p_tx[n, a] = entry.P_tx_W
                    capacity[n, a] = entry.C_bits
                    sensing[n, a] = entry.sensing_bits
                    gamma_c[n, a] = entry.gamma_c
                    gamma_s[n, a] = entry.gamma_s
                    status[n, a] = entry.solver_status
                    if entry.w_c is not None:
                        w_c[n, a] = entry.w_c
                    if entry.w_s is not None:
                        w_s[n, a] = entry.w_s
            if progress and ((n + 1) % 5 == 0 or n == N - 1):
                elapsed = time.perf_counter() - start
                n_joint = (n + 1) * K
                print(
                    f"[P1-A] slots {n+1}/{N}; base-QoS joint SOCPs solved {n_joint}; "
                    f"elapsed {elapsed:.1f}s; backend={backend_name}",
                    flush=True,
                )
    else:
        q_bs_arr = np.asarray(q_bs_m, dtype=float)
        tgt_arr = np.asarray(targets_m, dtype=float)
        n_chunks = min(N, max(n_workers, n_workers * 2))
        index_splits = [list(map(int, arr)) for arr in np.array_split(np.arange(N), n_chunks) if len(arr) > 0]
        tasks = [
            (idxs, trajectory.q_m[idxs], trajectory.euler_rad[idxs], q_bs_arr, tgt_arr, cfg, slot_duration_s, backend)
            for idxs in index_splits
        ]
        done_slots = 0
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_solve_slot_chunk, t) for t in tasks]
            for fut in as_completed(futures):
                (
                    idxs, f_c, p_c, cap_c, s_c, gc_c, gs_c, wc_c, ws_c, st_c, bname
                ) = fut.result()
                backend_name = bname
                feasible[idxs] = f_c
                p_tx[idxs] = p_c
                capacity[idxs] = cap_c
                sensing[idxs] = s_c
                gamma_c[idxs] = gc_c
                gamma_s[idxs] = gs_c
                w_c[idxs] = wc_c
                w_s[idxs] = ws_c
                status[idxs] = st_c
                done_slots += len(idxs)
                if progress:
                    elapsed = time.perf_counter() - start
                    print(
                        f"[P1-A] slots {done_slots}/{N}; workers={n_workers}; "
                        f"elapsed {elapsed:.1f}s; backend={backend_name}",
                        flush=True,
                    )
    return SocpTable(
        feasible, p_tx, capacity, sensing, gamma_c, gamma_s,
        w_c, w_s, status, trajectory, backend_name,
    )
