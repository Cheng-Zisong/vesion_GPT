from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class EffectiveConfigPaths:
    global_used: Path
    global_resolved: Path
    p1: Path
    p2: Path
    phase1: Path
    manifest: Path


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def load_global_config(path: str | Path) -> dict[str, Any]:
    return _read_yaml(Path(path).expanduser().resolve())


def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], value)
        else:
            dst[key] = deepcopy(value)
    return dst


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(payload)


def _as_float_list(x: Any, n: int, name: str) -> list[float]:
    if not isinstance(x, (list, tuple)) or len(x) != n:
        raise ValueError(f"{name} must contain exactly {n} values")
    out = [float(v) for v in x]
    if not all(__import__("math").isfinite(v) for v in out):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _validate_global(g: dict[str, Any]) -> dict[str, Any]:
    required = ["experiment", "mission", "objective", "targets", "isac", "mec", "initial_conditions",
                "flight", "bemt", "motor", "solver", "algorithm", "trajectory_validation"]
    missing = [k for k in required if k not in g]
    if missing:
        raise ValueError(f"global config missing sections: {missing}")

    mission = g["mission"]
    T = float(mission["T_s"])
    delta = float(mission["scheduler_slot_s"])
    if T <= 0 or delta <= 0:
        raise ValueError("mission.T_s and scheduler_slot_s must be positive")
    n_float = T / delta
    N = int(round(n_float))
    if abs(n_float - N) > 1e-10:
        raise ValueError(f"T_s/scheduler_slot_s must be integer; got {n_float}")

    targets = g["targets"]
    if not isinstance(targets, list) or len(targets) < 1:
        raise ValueError("targets must be a non-empty list")
    ids = [int(t["id"]) for t in targets]
    if len(set(ids)) != len(ids):
        raise ValueError("target ids must be unique")
    for i, t in enumerate(targets, 1):
        _as_float_list(t["position_m"], 3, f"targets[{i}].position_m")
        if float(t["data_bits"]) <= 0:
            raise ValueError(f"targets[{i}].data_bits must be positive")
        if float(t["cycles_per_bit"]) <= 0:
            raise ValueError(f"targets[{i}].cycles_per_bit must be positive")
        if float(t["rcs_m2"]) <= 0:
            raise ValueError(f"targets[{i}].rcs_m2 must be positive")

    _as_float_list(mission["q0_m"], 3, "mission.q0_m")
    _as_float_list(mission["qe_m"], 3, "mission.qe_m")
    _as_float_list(mission["bs_m"], 3, "mission.bs_m")
    _as_float_list(mission["area_xy_m"], 2, "mission.area_xy_m")
    _as_float_list(g["initial_conditions"]["velocity_m_s"], 3, "initial_conditions.velocity_m_s")
    _as_float_list(g["initial_conditions"]["euler_attitude_rad"], 3, "initial_conditions.euler_attitude_rad")
    _as_float_list(g["initial_conditions"]["euler_rates_rad_s"], 3, "initial_conditions.euler_rates_rad_s")

    tx = [int(v) for v in g["isac"]["upa_tx"]]
    rx = [int(v) for v in g["isac"]["upa_rx"]]
    if len(tx) != 2 or len(rx) != 2 or min(tx + rx) <= 0:
        raise ValueError("isac.upa_tx and isac.upa_rx must be two positive integers")

    if float(g["objective"]["Emax_J"]) <= 0:
        raise ValueError("objective.Emax_J must be positive")
    if float(g["objective"]["mu_E"]) < 0 or float(g["objective"]["mu_T"]) < 0:
        raise ValueError("objective weights must be non-negative")
    if float(g["objective"]["mu_E"]) + float(g["objective"]["mu_T"]) <= 0:
        raise ValueError("at least one objective weight must be positive")

    p2alg = g["algorithm"]["p2_scp"]
    dt_control = float(p2alg["dt_control_s"])
    dt_integrate = float(p2alg["dt_integrate_s"])
    if dt_control <= 0 or dt_integrate <= 0:
        raise ValueError("P2 time steps must be positive")
    M_float = T / dt_control
    M = int(round(M_float))
    if abs(M_float - M) > 1e-10:
        raise ValueError(f"T_s/dt_control_s must be integer; got {M_float}")
    ratio = delta / dt_control
    if abs(ratio - round(ratio)) > 1e-10:
        raise ValueError(
            "scheduler_slot_s must be an integer multiple of P2 dt_control_s so scheduler geometry lies on P2 boundaries"
        )
    iratio = dt_control / dt_integrate
    if abs(iratio - round(iratio)) > 1e-10:
        raise ValueError("P2 dt_control_s/dt_integrate_s must be integer")

    hierarchical = bool(p2alg.get("hierarchical_coarse_to_fine_enabled", False))
    coarse_groups = int(p2alg.get("coarse_control_groups", M))
    fine_groups = int(p2alg.get("fine_control_groups", M))
    if fine_groups <= 0 or fine_groups > M:
        raise ValueError(f"fine_control_groups must be in [1,{M}]")
    if M % fine_groups != 0:
        raise ValueError(f"P2_M={M} must be divisible by fine_control_groups={fine_groups}")
    if hierarchical:
        if coarse_groups <= 0 or coarse_groups > fine_groups:
            raise ValueError(f"coarse_control_groups must be in [1,{fine_groups}]")
        if M % coarse_groups != 0:
            raise ValueError(f"P2_M={M} must be divisible by coarse_control_groups={coarse_groups}")
        if fine_groups % coarse_groups != 0:
            raise ValueError(
                f"fine_control_groups={fine_groups} must be divisible by coarse_control_groups={coarse_groups}"
            )
        if int(p2alg.get("coarse_max_iter", 0)) <= 0:
            raise ValueError("coarse_max_iter must be positive when hierarchical coarse-to-fine P2 is enabled")

    return {
        "K": len(targets),
        "N": N,
        "Mt": tx[0] * tx[1],
        "Mr": rx[0] * rx[1],
        "P2_M": M,
        "scheduler_boundaries_per_slot": int(round(ratio)),
        "P2_hierarchical": hierarchical,
        "P2_coarse_groups": coarse_groups if hierarchical else fine_groups,
        "P2_fine_groups": fine_groups,
        "P2_coarse_group_width": (M // coarse_groups) if hierarchical else (M // fine_groups),
        "P2_fine_group_width": M // fine_groups,
    }


def _forbid_shared_overrides(g: dict[str, Any]) -> None:
    ovs = g.get("overrides", {}) or {}
    forbidden = {
        "p1": {"scenario", "isac", "mec", "initial_conditions", "flight", "bemt", "motor"},
        "p2": {"scenario", "isac", "mec", "flight", "bemt", "motor"},
        "phase1": {"scenario", "isac", "mec", "initial_conditions", "flight", "bemt", "motor"},
    }
    for module, bad in forbidden.items():
        block = ovs.get(module, {}) or {}
        overlap = sorted(set(block) & bad)
        if overlap:
            raise ValueError(
                f"overrides.{module} attempts to override shared sections {overlap}. "
                "Change the corresponding top-level global section instead."
            )


def _apply_shared_to_p1(cfg: dict[str, Any], g: dict[str, Any], d: dict[str, Any]) -> None:
    mission, obj, isac, mec = g["mission"], g["objective"], g["isac"], g["mec"]
    targets = g["targets"]
    sc = cfg.setdefault("scenario", {})
    sc.update({
        "K": d["K"], "T_s": float(mission["T_s"]), "delta_s": float(mission["scheduler_slot_s"]),
        "N": d["N"], "area_xy_m": list(map(float, mission["area_xy_m"])),
        "q0_m": list(map(float, mission["q0_m"])), "qe_m": list(map(float, mission["qe_m"])),
        "bs_m": list(map(float, mission["bs_m"])),
        "targets_m": [list(map(float, t["position_m"])) for t in targets],
        "D_bits": [float(t["data_bits"]) for t in targets],
        "nu_cycles_per_bit": [float(t["cycles_per_bit"]) for t in targets],
        "Emax_J": float(obj["Emax_J"]), "mu_E": float(obj["mu_E"]), "mu_T": float(obj["mu_T"]),
    })
    si = cfg.setdefault("isac", {})
    si.update({
        "fc_Hz": float(isac["fc_Hz"]), "Bc_Hz": float(isac["Bc_Hz"]), "Bs_Hz": float(isac["Bs_Hz"]),
        "Mt": d["Mt"], "Mr": d["Mr"], "upa_tx": [int(v) for v in isac["upa_tx"]],
        "upa_rx": [int(v) for v in isac["upa_rx"]], "element_spacing_lambda": float(isac["element_spacing_lambda"]),
        "Gt_element_linear": float(isac["Gt_element_linear"]), "Gr_element_linear": float(isac["Gr_element_linear"]),
        "Gb_linear": float(isac["Gb_linear"]), "pathloss_exp_comm": float(isac["pathloss_exp_comm"]),
        "d0_m": float(isac["d0_m"]), "rcs_m2": [float(t["rcs_m2"]) for t in targets],
        "T0_K": float(isac["T0_K"]), "Pmax_W": float(isac["Pmax_W"]),
        "gamma_c_base_dB": float(isac["gamma_c_base_dB"]), "gamma_s_base_dB": float(isac["gamma_s_base_dB"]),
        "reserve_fraction": float(isac["reserve_fraction"]), "radar_duty": float(isac["radar_duty"]),
        "radar_pulse_s": float(isac["radar_pulse_s"]), "zeta_r": float(isac["zeta_r"]),
        "sinr_margin_db": float(isac.get("sinr_margin_db", 0.0)),
        "robust_angle_deg": float(isac.get("robust_angle_deg", 0.0)),
    })
    cfg.setdefault("mec", {}).update({"FU_Hz": float(mec["FU_Hz"]), "FB_Hz": float(mec["FB_Hz"]), "kappa_U": float(mec["kappa_U"])})
    cfg["initial_conditions"] = deepcopy(g["initial_conditions"])
    cfg.setdefault("flight", {}).update(deepcopy(g["flight"]))
    # P1 key names already match the global BEMT/motor names.
    p1_bemt = {k: v for k, v in g["bemt"].items() if k not in {"vi_max_m_s", "root_scan_points", "quadrature_order", "root_tol"}}
    cfg.setdefault("bemt", {}).update(deepcopy(p1_bemt))
    cfg.setdefault("motor", {}).update(deepcopy(g["motor"]))
    cfg.setdefault("socp", {}).update({
        "solver": str(g["solver"]["socp_backend"]),
        "fallback_backend": str(g["solver"]["socp_fallback_backend"]),
        "verbose": bool(g["solver"]["socp_verbose"]),
    })
    cfg.setdefault("ppo", {}).update(deepcopy(g["algorithm"]["p1_ppo"]))
    cfg.setdefault("phase1", {}).update(deepcopy(g["algorithm"]["phase1"]))
    # Preserve legacy P1 p2 numerical keys, but synchronize finite-difference increments.
    cfg.setdefault("p2", {}).update({
        "fd_position_m": float(isac["fd_position_m"]),
        "fd_attitude_rad": float(isac["fd_attitude_rad"]),
    })


def _apply_shared_to_p2(cfg: dict[str, Any], g: dict[str, Any], d: dict[str, Any]) -> None:
    mission, obj, isac, mec = g["mission"], g["objective"], g["isac"], g["mec"]
    targets = g["targets"]
    sc = cfg.setdefault("scenario", {})
    sc.update({
        "T": float(mission["T_s"]), "delta": float(mission["scheduler_slot_s"]), "N": d["N"],
        "q0": list(map(float, mission["q0_m"])), "qe": list(map(float, mission["qe_m"])),
        "bs": list(map(float, mission["bs_m"])),
        "targets": [list(map(float, t["position_m"])) for t in targets], "Emax": float(obj["Emax_J"]),
        "initial_velocity": list(map(float, g["initial_conditions"]["velocity_m_s"])),
        "initial_euler": list(map(float, g["initial_conditions"]["euler_attitude_rad"])),
        "initial_euler_rates": list(map(float, g["initial_conditions"]["euler_rates_rad_s"])),
    })
    f, gf = cfg.setdefault("flight", {}), g["flight"]
    f.update({
        "mass": float(gf["mass_kg"]), "g": float(gf["g"]), "arm": float(gf["arm_m"]),
        "J": list(map(float, gf["Jxyz"])), "Jm": float(gf["Jm"]), "Cr": list(map(float, gf["Crxyz"])),
        "Ctau": list(map(float, gf["C_txyz"])), "Ct_hover": float(gf["Ct"]), "Ctau_hover": float(gf["Ctau"]),
        "omega_max": float(gf["omega_max_rad_s"]), "Hmin": float(gf["Hmin_m"]),
        "phi_max": float(gf["phi_max_rad"]), "theta_max": float(gf["theta_max_rad"]),
        "terminal_speed_max": float(gf["terminal_speed_max_m_s"]),
    })
    b, gb = cfg.setdefault("bemt", {}), g["bemt"]
    b.update({
        "rho": float(gb["rho_air"]), "R": float(gb["rotor_R_m"]), "pitch": float(gb["prop_pitch_m"]),
        "blades": int(gb["blades"]), "kappa_root": float(gb["kappa_root"]), "kappa_eff": float(gb["kappa_eff"]),
        "kappa_chord": float(gb["kappa_chord"]), "lift_slope": float(gb["lift_slope_per_rad"]), "Cd0": float(gb["Cd0"]),
        "vi_max": float(gb["vi_max_m_s"]), "scan_n": int(gb["root_scan_points"]),
        "quad_n": int(gb["quadrature_order"]), "root_tol": float(gb["root_tol"]),
    })
    m, gm = cfg.setdefault("motor", {}), g["motor"]
    m.update({"I0": float(gm["I0_A"]), "Rm": float(gm["Rm_ohm"]), "KV": float(gm["KV_rpm_per_V"]), "Ktau": float(gm["Ktau_Nm_per_A"])})
    si = cfg.setdefault("isac", {})
    si.update({
        "fc": float(isac["fc_Hz"]), "Bc": float(isac["Bc_Hz"]), "Bs": float(isac["Bs_Hz"]),
        "Mt_xy": [int(v) for v in isac["upa_tx"]], "Mr_xy": [int(v) for v in isac["upa_rx"]],
        "spacing": float(isac["element_spacing_lambda"]), "Gt": float(isac["Gt_element_linear"]),
        "Gr": float(isac["Gr_element_linear"]), "Gb": float(isac["Gb_linear"]),
        "alpha": float(isac["pathloss_exp_comm"]), "d0": float(isac["d0_m"]),
        "rcs": [float(t["rcs_m2"]) for t in targets], "T0": float(isac["T0_K"]), "Pmax": float(isac["Pmax_W"]),
        "radar_duty": float(isac["radar_duty"]), "radar_pulse": float(isac["radar_pulse_s"]),
        "zeta_r": float(isac["zeta_r"]), "h_q": float(isac["fd_position_m"]), "h_phi": float(isac["fd_attitude_rad"]),
        "gamma_c_base_dB": float(isac["gamma_c_base_dB"]), "gamma_s_base_dB": float(isac["gamma_s_base_dB"]),
    })
    cfg.setdefault("mec", {}).update({
        "FU": float(mec["FU_Hz"]), "kappa_U": float(mec["kappa_U"]),
        "nu": [float(t["cycles_per_bit"]) for t in targets],
    })
    p2 = cfg.setdefault("p2", {})
    a = g["algorithm"]["p2_scp"]
    p2.update({
        "objective_mode": "PROPULSION",
        "M": d["P2_M"], "dt_control": float(a["dt_control_s"]), "dt_integrate": float(a["dt_integrate_s"]),
        "max_iter": int(a["max_iter"]), "trust_initial": float(a["trust_initial"]), "trust_min": float(a["trust_min"]),
        "trust_max": float(a["trust_max"]), "shrink": float(a["shrink"]), "expand": float(a["expand"]),
        "epsilon_prop_J": float(a["epsilon_prop_J"]), "qp_regularization": float(a["qp_regularization"]),
        "endpoint_tol_m": float(a["endpoint_tol_m"]), "state_tube_position_m": float(a["state_tube_position_m"]),
        "state_tube_attitude_rad": float(a["state_tube_attitude_rad"]), "state_tube_slot_stride": int(a["state_tube_slot_stride"]),
        "true_endpoint_repair_enabled": bool(a["true_endpoint_repair_enabled"]),
        "convergence_patience": int(a["convergence_patience"]),
        "hierarchical_coarse_to_fine_enabled": bool(a.get("hierarchical_coarse_to_fine_enabled", False)),
        "coarse_control_groups": int(a.get("coarse_control_groups", d["P2_M"])),
        "fine_control_groups": int(a.get("fine_control_groups", d["P2_M"])),
        "coarse_max_iter": int(a.get("coarse_max_iter", 0)),
        "coarse_skip_adjoint_check": bool(a.get("coarse_skip_adjoint_check", True)),
        "coarse_convergence_patience": int(a.get("coarse_convergence_patience", 2)),
    })


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def resolve_effective_configs(
    *, global_path: str | Path, p1_base: str | Path, p2_base: str | Path,
    phase1_base: str | Path, output_dir: str | Path,
) -> tuple[EffectiveConfigPaths, dict[str, Any]]:
    global_path = Path(global_path).expanduser().resolve()
    p1_base = Path(p1_base).expanduser().resolve()
    p2_base = Path(p2_base).expanduser().resolve()
    phase1_base = Path(phase1_base).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    g = _read_yaml(global_path)
    derived = _validate_global(g)
    _forbid_shared_overrides(g)

    p1 = deepcopy(_read_yaml(p1_base))
    p2 = deepcopy(_read_json(p2_base))
    phase = deepcopy(_read_yaml(phase1_base))

    _apply_shared_to_p1(p1, g, derived)
    _apply_shared_to_p2(p2, g, derived)
    # Phase-I uses the same physical schema as P1. Apply the same shared map, then its own algorithm block.
    _apply_shared_to_p1(phase, g, derived)
    phase.setdefault("phase1", {}).update(deepcopy(g["algorithm"]["phase1"]))

    ovs = g.get("overrides", {}) or {}
    _deep_merge(p1, deepcopy(ovs.get("p1", {}) or {}))
    _deep_merge(p2, deepcopy(ovs.get("p2", {}) or {}))
    _deep_merge(phase, deepcopy(ovs.get("phase1", {}) or {}))

    global_used = out / "global_used.yaml"
    global_used.write_bytes(global_path.read_bytes())  # preserve all Chinese comments exactly
    global_resolved = out / "global_resolved.yaml"
    resolved_snapshot = deepcopy(g)
    resolved_snapshot["derived"] = deepcopy(derived)
    _write_yaml(global_resolved, resolved_snapshot)

    p1_path = out / "P1_effective.yaml"
    p2_path = out / "P2_effective.json"
    phase_path = out / "Phase1_effective.yaml"
    _write_yaml(p1_path, p1)
    p2_path.write_text(json.dumps(p2, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_yaml(phase_path, phase)

    # Signatures deliberately separate flight-generation, service, and scheduler dependencies.
    generation_obj = {
        "q0": g["mission"]["q0_m"], "qe": g["mission"]["qe_m"], "T": g["mission"]["T_s"],
        "target_positions": [t["position_m"] for t in g["targets"]],
        "initial_conditions": g["initial_conditions"], "flight": g["flight"],
        "bemt": g["bemt"], "motor": g["motor"], "phase1": g["algorithm"]["phase1"],
    }
    service_obj = {
        "generation_signature": _canonical_hash(generation_obj),
        "target_tasks": [{"data_bits": t["data_bits"], "cycles_per_bit": t["cycles_per_bit"], "rcs_m2": t["rcs_m2"]} for t in g["targets"]],
        "isac": g["isac"], "mec": g["mec"], "objective_Emax": g["objective"]["Emax_J"],
    }
    scheduler_obj = {
        "generation_signature": _canonical_hash(generation_obj),
        "T": g["mission"]["T_s"], "delta": g["mission"]["scheduler_slot_s"], "N": derived["N"],
        "p2_dt_control": g["algorithm"]["p2_scp"]["dt_control_s"], "P2_M": derived["P2_M"],
    }
    signatures = {
        "trajectory_generation_signature": _canonical_hash(generation_obj),
        "service_signature": _canonical_hash(service_obj),
        "scheduler_signature": _canonical_hash(scheduler_obj),
    }

    manifest = {
        "schema": "global-config-effective-v1",
        "sources": {
            "global": str(global_path), "p1_base": str(p1_base), "p2_base": str(p2_base), "phase1_base": str(phase1_base),
        },
        "sha256": {
            "global": _sha256_file(global_path), "p1_base": _sha256_file(p1_base), "p2_base": _sha256_file(p2_base),
            "phase1_base": _sha256_file(phase1_base), "p1_effective": _sha256_file(p1_path),
            "p2_effective": _sha256_file(p2_path), "phase1_effective": _sha256_file(phase_path),
        },
        "derived": derived,
        "signatures": signatures,
        "effective_paths": {"p1": str(p1_path), "p2": str(p2_path), "phase1": str(phase_path)},
        "rules": {
            "K": "len(targets)", "N": "T_s/scheduler_slot_s", "Mt": "prod(upa_tx)", "Mr": "prod(upa_rx)",
            "P2_M": "T_s/dt_control_s",
        },
    }
    manifest_path = out / "config_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    paths = EffectiveConfigPaths(global_used, global_resolved, p1_path, p2_path, phase_path, manifest_path)
    return paths, manifest
