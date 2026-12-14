from __future__ import annotations

from datetime import datetime
from pathlib import Path


def timestamp_label(now: datetime | None = None) -> str:
    """Return a filesystem-friendly local timestamp at one-second resolution."""
    now = datetime.now() if now is None else now
    return now.strftime("%Y%m%d_%H%M%S")


def create_timestamped_run_dir(project_root: str | Path, base_dir: str | Path | None = None) -> Path:
    """Create results/<timestamp>/, adding a numeric suffix on a rare collision."""
    root = Path(project_root)
    base = Path(base_dir) if base_dir is not None else root / "results"
    if not base.is_absolute():
        base = root / base
    base.mkdir(parents=True, exist_ok=True)
    stem = timestamp_label()
    candidate = base / stem
    suffix = 1
    while candidate.exists():
        candidate = base / f"{stem}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def latest_run_dir(project_root: str | Path, required_relative: str | Path | None = None) -> Path:
    """Find the newest timestamp-style run directory, optionally requiring an artifact."""
    root = Path(project_root)
    base = root / "results"
    if not base.exists():
        raise FileNotFoundError("No results directory exists yet. Run the table builder first.")
    candidates: list[Path] = []
    for p in base.iterdir():
        if not p.is_dir():
            continue
        if required_relative is not None and not (p / required_relative).exists():
            continue
        candidates.append(p)
    if not candidates:
        req = "" if required_relative is None else f" containing {required_relative}"
        raise FileNotFoundError(f"No timestamped result run{req} was found under {base}")
    return max(candidates, key=lambda p: p.stat().st_mtime_ns)


def resolve_run_dir(project_root: str | Path, run_dir: str | Path | None, *, create: bool) -> Path:
    root = Path(project_root)
    if run_dir is None:
        return create_timestamped_run_dir(root) if create else latest_run_dir(root)
    p = Path(run_dir)
    if not p.is_absolute():
        p = root / p
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p
