from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import yaml

from utils.run_paths import latest_run_dir

from .service_mapping import (
    local_service_cap,
    map_local_service,
    map_shared_offload,
    map_bs_service,
)


@dataclass
class EpisodeBatchState:
    A: np.ndarray
    Q_U: np.ndarray
    Q_B: np.ndarray
    p_done: np.ndarray
    E_rem: np.ndarray
    E_RF: np.ndarray
    E_U_cmp: np.ndarray
    completion_times: np.ndarray
    returns: np.ndarray
    sensing_bits: np.ndarray
    local_bits: np.ndarray
    offload_bits: np.ndarray
    bs_bits: np.ndarray
    q_u_start: np.ndarray
    q_b_start: np.ndarray
    isac_actions: np.ndarray
    uav_cpu_actions: np.ndarray
    bs_cpu_actions: np.ndarray
    tx_power_w: np.ndarray
    terminal_violation: np.ndarray | None = None
    feasible: np.ndarray | None = None


class HybridMECEnv:
    """Vectorized fixed-trajectory P1 environment; one batch is 32 full episodes."""

    def __init__(
        self, project_root: str | Path, *, batch_size: int = 32,
        config_path: str | Path | None = None,
        table_path: str | Path | None = None,
        trajectory_path: str | Path | None = None,
        metrics_path: str | Path | None = None,
    ):
        self.root = Path(project_root)
        self.batch_size = int(batch_size)

        def resolve(path: str | Path | None, default: Path) -> Path:
            p = default if path is None else Path(path)
            return p if p.is_absolute() else self.root / p

        self.config_path = resolve(config_path, Path("config/baseline_k3.yaml"))
        if table_path is None:
            try:
                default_table = latest_run_dir(self.root, "socp_table.npz") / "socp_table.npz"
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    "No timestamped SOCP table was found. Run scripts/build_socp_table.py first, "
                    "or pass table_path explicitly."
                ) from exc
            self.table_path = default_table
        else:
            self.table_path = resolve(table_path, Path("socp_table.npz"))
        self.trajectory_path = resolve(trajectory_path, Path("data/trajectory_at_scheduler_grid.csv"))
        self.raw = yaml.safe_load(self.config_path.read_text())
        sc, mec, ppo = self.raw["scenario"], self.raw["mec"], self.raw["ppo"]
        self.K = int(sc["K"])
        self.N = int(sc["N"])
        self.dt = float(sc["delta_s"])
        self.T = float(sc["T_s"])
        self.D = np.asarray(sc["D_bits"], dtype=np.float64)
        self.nu = np.asarray(sc["nu_cycles_per_bit"], dtype=np.float64)
        self.Emax = float(sc["Emax_J"])
        self.mu_E = float(sc["mu_E"])
        self.mu_T = float(sc["mu_T"])
        self.FU = float(mec["FU_Hz"])
        self.FB = float(mec["FB_Hz"])
        self.kappa_U = float(mec["kappa_U"])
        self.e_u_bit = self.kappa_U * self.FU**2 * self.nu
        self.tol = float(ppo["feasibility_tol"])
        self.bit_tol = self.tol * np.maximum(1.0, self.D)
        self.fail_penalty = float(ppo["terminal_fail_penalty"])
        self.deficit_weight = float(ppo["terminal_deficit_weight"])

        z = np.load(self.table_path, allow_pickle=False)
        self.feasible = z["feasible"].astype(bool)
        self.p_tx = z["p_tx_w"].astype(float)
        self.capacity = z["capacity_bits"].astype(float)
        self.sensing_raw = z["sensing_bits"].astype(float)
        self.table_features_raw = z["features"].astype(float)
        self.w_c = np.asarray(z["w_c"], dtype=np.complex128) if "w_c" in z.files else None
        self.w_s = np.asarray(z["w_s"], dtype=np.complex128) if "w_s" in z.files else None
        if self.feasible.shape != (self.N, 2 * (self.K + 1)):
            raise ValueError("SOCP table shape does not match K/N in the selected config")
        if "metadata_json" in z.files:
            table_meta = json.loads(str(z["metadata_json"].item()))
            schema = str(table_meta.get("schema_version", ""))
            qos_policy = str(table_meta.get("qos_policy", ""))
            if schema != "base_qos_v2" or qos_policy not in {
                "fixed_base_qos_minimum_power",
                "margined_socp_base_rate_v32",
            }:
                raise ValueError(
                    "Selected SOCP table is not the final base-QoS schema. "
                    "Rebuild it with scripts/build_socp_table.py before training."
                )
        expected_feature_dim = self.K + 3
        if self.table_features_raw.shape != (self.N, 2 * (self.K + 1), expected_feature_dim):
            raise ValueError(
                f"SOCP action-feature schema mismatch: expected (...,{expected_feature_dim}) "
                f"=[chi,Ptx,C,s_1..s_K], got {self.table_features_raw.shape}. "
                "Old xi_max/xi_hat tables are intentionally incompatible."
            )

        if metrics_path is None:
            resolved_metrics_path = self.root / "docs/source/phase12_initial_trajectory_metrics.json"
            if not resolved_metrics_path.exists():
                resolved_metrics_path = self.root.parent / "UAV_ISAC_MEC_HPPO_Phase12/results/initial_trajectory_metrics.json"
        else:
            resolved_metrics_path = resolve(metrics_path, Path("docs/source/phase12_initial_trajectory_metrics.json"))
        self.metrics_path = resolved_metrics_path
        metrics = json.loads(self.metrics_path.read_text())
        self.E_prop = float(metrics["propulsion_energy_J"])
        self.E_rem0 = self.Emax - self.E_prop
        if self.E_rem0 <= 0.0:
            raise ValueError("The fixed trajectory propulsion energy already exceeds Emax")

        self.n_actions_isac = 2 * (self.K + 1)
        self._build_geometry_features(z)
        self._build_action_features()
        self.state: EpisodeBatchState | None = None
        self.n = 0

    def _build_geometry_features(self, table_npz) -> None:
        from isac.config import ISACConfig
        from isac.trajectory import load_scheduler_trajectory
        from isac.channel import build_isac_channels

        cfg = ISACConfig.from_yaml(self.config_path)
        traj = load_scheduler_trajectory(self.trajectory_path, self.N, self.dt)
        bs = np.asarray(self.raw["scenario"]["bs_m"], dtype=float)
        targets = np.asarray(self.raw["scenario"]["targets_m"], dtype=float)
        channels = [
            build_isac_channels(traj.q_m[n], traj.euler_rad[n], bs, targets, cfg)
            for n in range(self.N)
        ]
        beta_ref = max(ch.beta_b for ch in channels)
        eta_ref = max(float(np.max(ch.eta_targets)) for ch in channels)
        q_ref = np.asarray(self.raw.get("observation_normalization", {}).get(
            "q_ref_m", [300.0, 300.0, 100.0]), dtype=float)
        q_scale = np.asarray(self.raw.get("observation_normalization", {}).get(
            "q_scale_m", [300.0, 300.0, 100.0]), dtype=float)
        q_norm = (traj.q_m - q_ref[None, :]) / q_scale[None, :]
        sin_phi = np.sin(traj.euler_rad)
        cos_phi = np.cos(traj.euler_rad)
        geom = []
        beta_values = []
        eta_values = []
        for n, ch in enumerate(channels):
            beta_values.append(ch.beta_b)
            eta_values.extend(ch.eta_targets.tolist())
            g = [*q_norm[n], *sin_phi[n], *cos_phi[n], ch.beta_b / beta_ref,
                 np.sin(ch.bs_geometry.elevation_rad), np.cos(ch.bs_geometry.elevation_rad),
                 np.sin(ch.bs_geometry.azimuth_rad), np.cos(ch.bs_geometry.azimuth_rad)]
            for tg in ch.target_geometry:
                g.extend([
                    # Shared eta reference is used for all targets and slots.
                    0.0,
                    np.sin(tg.elevation_rad), np.cos(tg.elevation_rad),
                    np.sin(tg.azimuth_rad), np.cos(tg.azimuth_rad),
                ])
            geom.append(g)
        # Fill target eta ratios after the common reference has been determined.
        eta_ref = max(eta_values)
        for n, ch in enumerate(channels):
            for k in range(self.K):
                geom[n][3 + 6 + 5 + 5 * k] = ch.eta_targets[k] / eta_ref
        self.geometry_features = np.asarray(geom, dtype=np.float32)
        self.beta_ref = float(beta_ref)
        self.eta_ref = float(eta_ref)
        self.q_ref = q_ref
        self.q_scale = q_scale
        expected_geometry_dim = 14 + 5 * self.K
        if self.geometry_features.shape != (self.N, expected_geometry_dim):
            raise RuntimeError(
                f"Expected {expected_geometry_dim} geometry features for K={self.K}, "
                f"got {self.geometry_features.shape}"
            )

    def _build_action_features(self) -> None:
        # Fixed dimensionless scales. Raw physical quantities remain in the
        # SOCP table; only neural-network observations are normalized.
        isac = self.raw["isac"]
        dt = self.dt
        bc = float(isac["Bc_Hz"])
        zeta = float(isac["zeta_r"])
        gamma_s = 10.0 ** (float(isac["gamma_s_base_dB"]) / 10.0)
        radar_duty = float(isac["radar_duty"])
        radar_pulse = float(isac["radar_pulse_s"])
        radar_ref_bits = radar_duty / (2.0 * radar_pulse) * np.log2(1.0 + zeta * gamma_s) * dt
        c_ref_bits = bc * dt  # one bit/s/Hz over the slot
        pmax = float(isac["Pmax_W"])

        out = np.zeros_like(self.table_features_raw, dtype=np.float32)
        for n in range(self.N):
            for a in range(self.n_actions_isac):
                if not self.feasible[n, a]:
                    continue
                # Final feature order: [chi, Ptx, C, s_1,...,s_K].
                out[n, a, 0] = 1.0
                if a == 0:  # static silent action
                    continue
                raw = self.table_features_raw[n, a]
                out[n, a, 1] = raw[1] / pmax
                out[n, a, 2] = raw[2] / c_ref_bits
                out[n, a, 3:] = raw[3:] / radar_ref_bits
        self.action_features = out
        self.action_feature_dim = int(out.shape[-1])
        self.obs_dim = int(
            2 + 3 * self.K + self.geometry_features.shape[1]
            + self.n_actions_isac * self.action_feature_dim
        )

    def reset(self, batch_size: int | None = None) -> np.ndarray:
        if batch_size is not None:
            self.batch_size = int(batch_size)
        b, k, n = self.batch_size, self.K, self.N
        self.n = 0
        self.state = EpisodeBatchState(
            A=np.zeros((b, k)), Q_U=np.zeros((b, k)), Q_B=np.zeros((b, k)),
            p_done=np.zeros((b, k)), E_rem=np.full(b, self.E_rem0),
            E_RF=np.zeros(b), E_U_cmp=np.zeros(b),
            completion_times=np.full((b, k), np.nan), returns=np.zeros(b),
            sensing_bits=np.zeros((b, n, k)), local_bits=np.zeros((b, n, k)),
            offload_bits=np.zeros((b, n, k)), bs_bits=np.zeros((b, n, k)),
            q_u_start=np.zeros((b, n, k)), q_b_start=np.zeros((b, n, k)),
            isac_actions=np.zeros((b, n), dtype=np.int64),
            uav_cpu_actions=np.zeros((b, n), dtype=np.int64),
            bs_cpu_actions=np.zeros((b, n), dtype=np.int64),
            tx_power_w=np.zeros((b, n)),
        )
        return self.observe()

    def observe(self) -> np.ndarray:
        assert self.state is not None
        s = self.state
        n = self.n
        t_feature = np.full((self.batch_size, 1), (n + 1) / self.N, dtype=float)
        rem = np.maximum(self.D[None, :] - s.A, 0.0) / self.D[None, :]
        qu = s.Q_U / self.D[None, :]
        qb = s.Q_B / self.D[None, :]
        er = (s.E_rem / self.Emax)[:, None]
        geom = np.broadcast_to(self.geometry_features[n][None, :], (self.batch_size, self.geometry_features.shape[1]))
        act_flat_dim = self.n_actions_isac * self.action_feature_dim
        act = np.broadcast_to(self.action_features[n].reshape(1, -1),
                              (self.batch_size, act_flat_dim))
        obs = np.concatenate([t_feature, rem, qu, qb, er, geom, act], axis=1)
        expected = self.obs_dim
        if obs.shape[1] != expected:
            raise RuntimeError(f"Observation dimension mismatch: expected {expected}, got {obs.shape[1]}")
        return obs.astype(np.float32)

    def action_context(self) -> dict[str, np.ndarray]:
        assert self.state is not None
        s = self.state
        n = self.n
        b = self.batch_size
        isac_mask = self.feasible[n][None, :].repeat(b, axis=0)
        # Completed targets cannot be sensed again.
        for a in range(self.n_actions_isac):
            kappa = a % (self.K + 1)
            if kappa > 0:
                done = s.A[:, kappa - 1] >= self.D[kappa - 1] - self.tol
                isac_mask[done, a] = False
            rf_too_large = self.p_tx[n, a] * self.dt > s.E_rem + self.tol * self.Emax
            isac_mask[rf_too_large, a] = False

        # Same-slot causality: newly sensed bits arrive only after the current
        # slot's local/offload service. If the UAV queue is empty at slot start,
        # every c=1 action is strictly dominated by its c=0 counterpart because
        # no positive offload can occur in this slot. Remove those redundant
        # communication actions from the policy action space.
        empty_uav_queue = np.sum(s.Q_U, axis=1) <= self.tol
        communication_actions = np.arange(self.K + 1, self.n_actions_isac)
        empty_rows = np.flatnonzero(empty_uav_queue)
        if empty_rows.size:
            isac_mask[np.ix_(empty_rows, communication_actions)] = False

        if n == self.N - 1:
            isac_mask[:, :] = False
            isac_mask[:, 0] = True
        isac_mask[:, 0] = True

        # Local service caps and CPU masks for every possible ISAC action.
        ptx_slot = self.p_tx[n]
        local_cap = np.zeros((b, self.n_actions_isac, self.K), dtype=float)
        uav_mask_by_isac = np.zeros((b, self.n_actions_isac, self.K + 1), dtype=bool)
        uav_mask_by_isac[:, :, 0] = True
        for a in range(self.n_actions_isac):
            local_cap[:, a, :] = local_service_cap(
                s.Q_U, s.E_rem, np.full(b, ptx_slot[a]),
                slot_duration_s=self.dt, f_u_hz=self.FU,
                nu_cycles_per_bit=self.nu, kappa_u=self.kappa_U,
            )
            uav_mask_by_isac[:, a, 1:] = (
                (s.Q_U > self.tol)
                & (local_cap[:, a, :] > self.tol)
            )
        bs_mask = np.ones((b, self.K + 1), dtype=bool)
        bs_mask[:, 1:] = s.Q_B > self.tol
        return {
            "isac_mask": isac_mask,
            "uav_mask_by_isac": uav_mask_by_isac,
            "bs_mask": bs_mask,
            "local_cap_by_isac": local_cap,
            "capacity_by_action": np.broadcast_to(self.capacity[n][None, :], (b, self.n_actions_isac)),
            "p_tx_by_action": np.broadcast_to(self.p_tx[n][None, :], (b, self.n_actions_isac)),
            "q_u": s.Q_U.copy(),
            "q_b": s.Q_B.copy(),
            "e_rem": s.E_rem.copy(),
        }

    def step(self, actions: dict[str, np.ndarray]) -> tuple[np.ndarray, bool, dict]:
        assert self.state is not None
        s = self.state
        n, b, k = self.n, self.batch_size, self.K
        ai = np.asarray(actions["isac"], dtype=int).reshape(b)
        ju = np.asarray(actions["uav_cpu"], dtype=int).reshape(b)
        jb = np.asarray(actions["bs_cpu"], dtype=int).reshape(b)
        zu = np.asarray(actions["z_u"], dtype=float).reshape(b)
        zo = np.asarray(actions["z_o"], dtype=float).reshape(b, k)
        zb = np.asarray(actions["z_b"], dtype=float).reshape(b)
        rows = np.arange(b)
        selected_comm = ai >= (self.K + 1)
        empty_uav_queue = np.sum(s.Q_U, axis=1) <= self.tol
        if np.any(selected_comm & empty_uav_queue):
            raise AssertionError(
                "Communication action selected with an empty UAV queue; "
                "action_context() must mask all c=1 actions in this state."
            )
        ptx = self.p_tx[n, ai]
        cap = self.capacity[n, ai]
        s_raw = self.sensing_raw[n, ai, :]
        A_next = np.minimum(self.D[None, :], s.A + s_raw)
        sensing = A_next - s.A

        lcap = local_service_cap(
            s.Q_U, s.E_rem, ptx,
            slot_duration_s=self.dt, f_u_hz=self.FU,
            nu_cycles_per_bit=self.nu, kappa_u=self.kappa_U,
        )
        local = map_local_service(s.Q_U, ju, zu, lcap)
        offload, offload_scale = map_shared_offload(s.Q_U, local, zo, cap)
        bs = map_bs_service(
            s.Q_B, jb, zb, slot_duration_s=self.dt,
            f_b_hz=self.FB, nu_cycles_per_bit=self.nu,
        )

        q_u_next = s.Q_U - local - offload + sensing
        q_b_next = s.Q_B + offload - bs
        p_next = s.p_done + local + bs
        e_rf = ptx * self.dt
        e_cpu = np.sum(local * self.e_u_bit[None, :], axis=1)
        e_step = e_rf + e_cpu
        e_rem_next = s.E_rem - e_step

        unfinished_before = np.sum(s.p_done < (self.D[None, :] - self.bit_tol[None, :]), axis=1)
        reward = (
            -self.mu_E * e_step / self.Emax
            -self.mu_T * self.dt / (k * self.T) * unfinished_before
        )

        # Exact per-slot task/queue and energy assertions; numerical tolerance is in bits/J.
        if np.min(q_u_next) < -np.max(self.bit_tol) * 1e-5 or np.min(q_b_next) < -np.max(self.bit_tol) * 1e-5:
            raise AssertionError("Queue became negative")
        if np.any(np.sum(offload, axis=1) > cap + 1e-6):
            raise AssertionError("Shared offload capacity violated")
        if np.any(local + offload > s.Q_U + 1e-6):
            raise AssertionError("UAV queue service causality violated")
        if np.any(bs > s.Q_B + 1e-6):
            raise AssertionError("BS same-slot causality violated")
        conservation = p_next + q_u_next + q_b_next - A_next
        if np.max(np.abs(conservation)) > 1e-6 * max(1.0, float(np.max(self.D))):
            raise AssertionError("Task conservation identity violated")
        if np.min(e_rem_next) < -1e-7 * self.Emax:
            raise AssertionError("Energy became negative")

        s.sensing_bits[:, n, :] = sensing
        s.local_bits[:, n, :] = local
        s.offload_bits[:, n, :] = offload
        s.bs_bits[:, n, :] = bs
        s.q_u_start[:, n, :] = s.Q_U
        s.q_b_start[:, n, :] = s.Q_B
        s.isac_actions[:, n] = ai
        s.uav_cpu_actions[:, n] = ju
        s.bs_cpu_actions[:, n] = jb
        s.tx_power_w[:, n] = ptx
        s.E_RF += e_rf
        s.E_U_cmp += e_cpu

        newly_done = (s.p_done < (self.D[None, :] - self.bit_tol[None, :])) & (
            p_next >= self.D[None, :] - self.bit_tol[None, :]
        )
        s.completion_times[newly_done] = (n + 1) * self.dt
        s.A = A_next
        s.Q_U = np.maximum(q_u_next, 0.0)
        s.Q_B = np.maximum(q_b_next, 0.0)
        s.p_done = p_next
        s.E_rem = e_rem_next

        done = (n == self.N - 1)
        if done:
            terminal_violation = (
                np.sum(np.maximum(self.D[None, :] - s.A, 0.0) / self.D[None, :]
                       + (s.Q_U + s.Q_B) / self.D[None, :], axis=1)
                + np.maximum(-s.E_rem, 0.0) / self.Emax
            )
            reward -= self.deficit_weight * terminal_violation
            reward -= self.fail_penalty * (terminal_violation > self.tol).astype(float)
            s.terminal_violation = terminal_violation
            s.feasible = self.hard_feasibility()
        # Accumulate the final reward exactly once.  On the terminal slot this
        # includes the terminal deficit/failure penalty; on other slots it is
        # the ordinary dense reward.
        s.returns += reward
        self.n += 1
        info = {
            "ptx_w": ptx,
            "capacity_bits": cap,
            "sensing_bits": sensing,
            "local_bits": local,
            "offload_bits": offload,
            "bs_bits": bs,
            "offload_scale": offload_scale,
            "energy_step_j": e_step,
            "terminal_violation": getattr(s, "terminal_violation", np.full(b, np.nan)),
        }
        return reward.astype(np.float32), done, info

    def hard_feasibility(self) -> np.ndarray:
        assert self.state is not None
        s = self.state
        terminal_violation = (
            np.sum(
                np.maximum(self.D[None, :] - s.A, 0.0) / self.D[None, :]
                + (s.Q_U + s.Q_B) / self.D[None, :], axis=1
            )
            + np.maximum(-s.E_rem, 0.0) / self.Emax
        )
        # Use exactly the same normalized aggregate epsilon as the TeX terminal
        # penalty; this prevents a per-target tolerance from contradicting V_N.
        sensing_ok = np.all(s.A >= self.D[None, :] - self.tol * self.D[None, :], axis=1)
        queues_ok = np.all(s.Q_U <= self.tol * self.D[None, :], axis=1) & np.all(
            s.Q_B <= self.tol * self.D[None, :], axis=1
        )
        completed_ok = np.all(s.p_done >= self.D[None, :] - self.tol * self.D[None, :], axis=1)
        energy_ok = s.E_rem >= -self.tol * self.Emax
        return (terminal_violation <= self.tol) & sensing_ok & queues_ok & completed_ok & energy_ok

    def episode_metrics(self) -> dict[str, np.ndarray]:
        assert self.state is not None and self.n == self.N
        s = self.state
        feasible = self.hard_feasibility()
        completion_sum = np.nansum(s.completion_times, axis=1)
        avg_completion = completion_sum / self.K
        raw_cost = (
            self.mu_E * (self.E_prop + s.E_RF + s.E_U_cmp) / self.Emax
            + self.mu_T * avg_completion / self.T
        )
        slot_idx = np.arange(self.N)[None, :]
        offered_capacity = self.capacity[slot_idx, s.isac_actions]
        offered_sensing = self.sensing_raw[slot_idx, s.isac_actions, :]
        offload_total = np.sum(s.offload_bits, axis=(1, 2))
        sensing_effective_total = np.sum(s.sensing_bits, axis=(1, 2))
        capacity_offered_total = np.sum(offered_capacity, axis=1)
        sensing_raw_offered_total = np.sum(offered_sensing, axis=(1, 2))
        comm_util = np.divide(
            offload_total, capacity_offered_total,
            out=np.ones_like(offload_total), where=capacity_offered_total > 0.0,
        )
        sensing_util = np.divide(
            sensing_effective_total, sensing_raw_offered_total,
            out=np.ones_like(sensing_effective_total), where=sensing_raw_offered_total > 0.0,
        )
        selected_comm = s.isac_actions >= (self.K + 1)
        empty_queue_start = np.sum(s.q_u_start, axis=2) <= self.tol
        empty_queue_comm_slots = np.sum(selected_comm & empty_queue_start, axis=1)
        return {
            "returns": s.returns.copy(),
            "feasible": feasible,
            "terminal_violation": s.terminal_violation.copy(),
            "E_RF": s.E_RF.copy(),
            "E_U_cmp": s.E_U_cmp.copy(),
            "E_prop": np.full(self.batch_size, self.E_prop),
            "E_total": self.E_prop + s.E_RF + s.E_U_cmp,
            "avg_completion_time_s": avg_completion,
            "raw_cost": raw_cost,
            "completion_times": s.completion_times.copy(),
            "sensing_total": s.A.copy(),
            "Q_U_terminal": s.Q_U.copy(),
            "Q_B_terminal": s.Q_B.copy(),
            "offload_total_bits": offload_total,
            "communication_capacity_offered_bits": capacity_offered_total,
            "communication_capacity_utilization": comm_util,
            "sensing_effective_total_bits": sensing_effective_total,
            "sensing_raw_offered_bits": sensing_raw_offered_total,
            "sensing_service_utilization": sensing_util,
            "empty_queue_communication_slots": empty_queue_comm_slots,
        }

    def get_episode_plan(self, batch_index: int) -> dict[str, np.ndarray | float]:
        assert self.state is not None and self.n == self.N
        i = int(batch_index)
        s = self.state
        slot_idx = np.arange(self.N)
        offered_capacity = self.capacity[slot_idx, s.isac_actions[i]]
        offered_sensing = self.sensing_raw[slot_idx, s.isac_actions[i], :]
        plan: dict[str, np.ndarray | float] = {
            "isac_action_index": s.isac_actions[i].copy(),
            "c": (s.isac_actions[i] // (self.K + 1)).astype(int),
            "kappa": (s.isac_actions[i] % (self.K + 1)).astype(int),
            "uav_cpu_target": s.uav_cpu_actions[i].copy(),
            "bs_cpu_target": s.bs_cpu_actions[i].copy(),
            "sensing_bits": s.sensing_bits[i].copy(),
            "local_bits": s.local_bits[i].copy(),
            "offload_bits": s.offload_bits[i].copy(),
            "bs_bits": s.bs_bits[i].copy(),
            "Q_U_start": s.q_u_start[i].copy(),
            "Q_B_start": s.q_b_start[i].copy(),
            "completion_times_s": s.completion_times[i].copy(),
            "E_RF_J": float(s.E_RF[i]),
            "E_U_cmp_J": float(s.E_U_cmp[i]),
            "E_prop_J": self.E_prop,
            "E_total_J": float(self.E_prop + s.E_RF[i] + s.E_U_cmp[i]),
            "tx_power_w": s.tx_power_w[i].copy(),
            "offered_capacity_bits": offered_capacity.copy(),
            "offered_sensing_raw_bits": offered_sensing.copy(),
        }
        if self.w_c is not None and self.w_s is not None:
            plan["w_c"] = self.w_c[slot_idx, s.isac_actions[i]].copy()
            plan["w_s"] = self.w_s[slot_idx, s.isac_actions[i]].copy()
        return plan
