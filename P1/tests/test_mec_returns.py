from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mec.queues import HybridMECEnv


def _write_minimal_base_qos_table(path: Path) -> None:
    N, K = 90, 3
    A = 2 * (K + 1)
    feasible = np.zeros((N, A), dtype=bool)
    feasible[:, 0] = True
    p_tx = np.zeros((N, A), dtype=float)
    capacity = np.zeros((N, A), dtype=float)
    sensing = np.zeros((N, A, K), dtype=float)
    features = np.zeros((N, A, K + 3), dtype=float)
    features[:, 0, 0] = 1.0
    meta = {
        "schema_version": "base_qos_v2",
        "qos_policy": "fixed_base_qos_minimum_power",
    }
    np.savez_compressed(
        path,
        feasible=feasible,
        p_tx_w=p_tx,
        capacity_bits=capacity,
        sensing_bits=sensing,
        features=features,
        metadata_json=json.dumps(meta),
    )


def test_terminal_slot_reward_is_accumulated_exactly_once(tmp_path: Path):
    table_path = tmp_path / "socp_table.npz"
    _write_minimal_base_qos_table(table_path)
    env = HybridMECEnv(ROOT, batch_size=1, table_path=table_path)
    env.reset()
    env.n = env.N - 1

    actions = {
        "isac": np.array([0], dtype=int),
        "uav_cpu": np.array([0], dtype=int),
        "bs_cpu": np.array([0], dtype=int),
        "z_u": np.array([0.0]),
        "z_o": np.zeros((1, env.K)),
        "z_b": np.array([0.0]),
    }
    reward, done, _ = env.step(actions)
    assert done
    assert env.state is not None
    np.testing.assert_allclose(env.state.returns, reward.astype(float), rtol=0.0, atol=1e-6)


def _write_comm_enabled_base_qos_table(path: Path) -> None:
    N, K = 90, 3
    A = 2 * (K + 1)
    feasible = np.zeros((N, A), dtype=bool)
    feasible[:, 0] = True
    feasible[:, K + 1] = True  # communication-only
    feasible[:, K + 2] = True  # joint communication+sensing target 1
    feasible[:, 1] = True      # sensing-only target 1
    p_tx = np.zeros((N, A), dtype=float)
    p_tx[:, K + 1] = 1.0e-3
    p_tx[:, K + 2] = 0.1
    p_tx[:, 1] = 0.1
    capacity = np.zeros((N, A), dtype=float)
    capacity[:, K + 1] = 1.0e6
    capacity[:, K + 2] = 1.0e6
    sensing = np.zeros((N, A, K), dtype=float)
    sensing[:, 1, 0] = 1.0e6
    sensing[:, K + 2, 0] = 1.0e6
    features = np.zeros((N, A, K + 3), dtype=float)
    features[..., 0] = feasible.astype(float)
    features[..., 1] = p_tx
    features[..., 2] = capacity
    features[..., 3:] = sensing
    meta = {
        "schema_version": "base_qos_v2",
        "qos_policy": "fixed_base_qos_minimum_power",
    }
    np.savez_compressed(
        path,
        feasible=feasible,
        p_tx_w=p_tx,
        capacity_bits=capacity,
        sensing_bits=sensing,
        features=features,
        metadata_json=json.dumps(meta),
    )


def test_empty_uav_queue_masks_all_communication_actions(tmp_path: Path):
    table_path = tmp_path / "socp_table.npz"
    _write_comm_enabled_base_qos_table(table_path)
    env = HybridMECEnv(ROOT, batch_size=2, table_path=table_path)
    env.reset()
    ctx = env.action_context()
    comm_start = env.K + 1
    assert not np.any(ctx["isac_mask"][:, comm_start:])
    assert np.all(ctx["isac_mask"][:, 0])
    assert np.all(ctx["isac_mask"][:, 1])

    assert env.state is not None
    env.state.Q_U[0, 0] = 100.0
    ctx = env.action_context()
    assert ctx["isac_mask"][0, comm_start]
    assert not np.any(ctx["isac_mask"][1, comm_start:])


def test_step_rejects_communication_when_uav_queue_is_empty(tmp_path: Path):
    table_path = tmp_path / "socp_table.npz"
    _write_comm_enabled_base_qos_table(table_path)
    env = HybridMECEnv(ROOT, batch_size=1, table_path=table_path)
    env.reset()
    actions = {
        "isac": np.array([env.K + 1], dtype=int),
        "uav_cpu": np.array([0], dtype=int),
        "bs_cpu": np.array([0], dtype=int),
        "z_u": np.array([0.0]),
        "z_o": np.zeros((1, env.K)),
        "z_b": np.array([0.0]),
    }
    import pytest
    with pytest.raises(AssertionError, match="empty UAV queue"):
        env.step(actions)
