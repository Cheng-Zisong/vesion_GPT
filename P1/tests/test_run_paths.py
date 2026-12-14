from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.run_paths import timestamp_label, create_timestamped_run_dir, latest_run_dir


def test_timestamp_label_format():
    assert timestamp_label(datetime(2026, 11, 17, 22, 18, 7)) == "20261117_221807"


def test_timestamped_run_dir_and_latest(tmp_path: Path):
    root = tmp_path
    first = create_timestamped_run_dir(root)
    (first / "socp_table.npz").write_bytes(b"x")
    second = create_timestamped_run_dir(root)
    assert first.parent == root / "results"
    assert second.parent == root / "results"
    assert first != second
    # required artifact filters out the newer directory if it does not contain it
    assert latest_run_dir(root, "socp_table.npz") == first
