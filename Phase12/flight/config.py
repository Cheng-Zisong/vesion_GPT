from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class ModelConfig:
    raw: dict[str, Any]

    @property
    def scenario(self): return self.raw["scenario"]
    @property
    def flight(self): return self.raw["flight"]
    @property
    def bemt(self): return self.raw["bemt"]
    @property
    def motor(self): return self.raw["motor"]
    @property
    def phase1(self): return self.raw["phase1"]


def load_config(path: str | Path) -> ModelConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if abs(raw["scenario"]["T_s"] / raw["scenario"]["delta_s"] - raw["scenario"]["N"]) > 1e-12:
        raise ValueError("TeX consistency check failed: N must equal T_s / delta_s")
    return ModelConfig(raw=raw)
