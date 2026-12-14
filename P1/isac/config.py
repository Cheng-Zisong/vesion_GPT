from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class ISACConfig:
    fc_hz: float
    bc_hz: float
    bs_hz: float
    mt_x: int
    mt_y: int
    mr_x: int
    mr_y: int
    element_spacing_lambda: float
    gt_element_linear: float
    gr_element_linear: float
    gb_linear: float
    pathloss_exp_comm: float
    d0_m: float
    rcs_m2: tuple[float, ...]
    t0_k: float
    pmax_w: float
    gamma_c_base: float
    gamma_s_base: float
    reserve_fraction: float
    radar_duty: float
    radar_pulse_s: float
    zeta_r: float
    sinr_margin_db: float = 0.0
    robust_angle_deg: float = 0.0
    boltzmann: float = 1.380649e-23
    speed_of_light: float = 299792458.0
    solver_preference: str = "CLARABEL"
    solver_verbose: bool = False

    @property
    def wavelength_m(self) -> float:
        return self.speed_of_light / self.fc_hz

    @property
    def mt(self) -> int:
        return self.mt_x * self.mt_y

    @property
    def mr(self) -> int:
        return self.mr_x * self.mr_y

    @property
    def dx_m(self) -> float:
        return self.element_spacing_lambda * self.wavelength_m

    @property
    def dy_m(self) -> float:
        return self.element_spacing_lambda * self.wavelength_m

    @property
    def sigma_b2_w(self) -> float:
        return self.boltzmann * self.t0_k * self.bc_hz

    @property
    def sigma_s2_w(self) -> float:
        return self.boltzmann * self.t0_k * self.bs_hz

    @property
    def p_res_w(self) -> float:
        """P1 reserved RF budget P_res = (1 - reserve_fraction) * P_max."""
        return (1.0 - self.reserve_fraction) * self.pmax_w

    @property
    def sinr_margin_factor(self) -> float:
        """Linear SINR design margin factor (1 + delta_buf) = 10^(margin_dB/10)."""
        return float(10.0 ** (max(0.0, float(self.sinr_margin_db)) / 10.0))

    @property
    def gamma_c_design(self) -> float:
        """Margined communication SINR target for P1 precoding."""
        return float(self.gamma_c_base * self.sinr_margin_factor)

    @property
    def gamma_s_design(self) -> float:
        """Margined sensing SINR target for P1 precoding."""
        return float(self.gamma_s_base * self.sinr_margin_factor)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ISACConfig":
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        s = raw["isac"]
        upa_tx = s["upa_tx"]
        upa_rx = s["upa_rx"]
        return cls(
            fc_hz=float(s["fc_Hz"]),
            bc_hz=float(s["Bc_Hz"]),
            bs_hz=float(s["Bs_Hz"]),
            mt_x=int(upa_tx[0]), mt_y=int(upa_tx[1]),
            mr_x=int(upa_rx[0]), mr_y=int(upa_rx[1]),
            element_spacing_lambda=float(s["element_spacing_lambda"]),
            gt_element_linear=float(s["Gt_element_linear"]),
            gr_element_linear=float(s["Gr_element_linear"]),
            gb_linear=float(s["Gb_linear"]),
            pathloss_exp_comm=float(s["pathloss_exp_comm"]),
            d0_m=float(s["d0_m"]),
            rcs_m2=tuple(float(v) for v in s["rcs_m2"]),
            t0_k=float(s["T0_K"]),
            pmax_w=float(s["Pmax_W"]),
            gamma_c_base=10.0 ** (float(s["gamma_c_base_dB"]) / 10.0),
            gamma_s_base=10.0 ** (float(s["gamma_s_base_dB"]) / 10.0),
            reserve_fraction=float(s["reserve_fraction"]),
            radar_duty=float(s["radar_duty"]),
            radar_pulse_s=float(s["radar_pulse_s"]),
            zeta_r=float(s["zeta_r"]),
            sinr_margin_db=float(s.get("sinr_margin_db", 0.0)),
            robust_angle_deg=float(s.get("robust_angle_deg", 0.0)),
            solver_preference=str(raw.get("socp", {}).get("solver", "CLARABEL")),
            solver_verbose=bool(raw.get("socp", {}).get("verbose", False)),
        )
