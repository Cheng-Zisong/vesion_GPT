from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
import math
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flight.config import load_config
from flight.bemt import AxialBEMT, BEMTParams
from flight.dynamics import FlightParams, FlightDynamics, hover_initial_state, hover_control, control_to_rotor_speeds
from flight.trajectory_initializer import generate_phase1_trajectory
from flight.validation import validate_phase1_result


def build_model(cfg):
    f = cfg.flight; b = cfg.bemt; m = cfg.motor
    fp = FlightParams(
        mass=float(f["mass_kg"]), gravity=float(f["g"]), arm=float(f["arm_m"]),
        Jx=float(f["Jxyz"][0]), Jy=float(f["Jxyz"][1]), Jz=float(f["Jxyz"][2]),
        Jm=float(f["Jm"]),
        Crx=float(f["Crxyz"][0]), Cry=float(f["Crxyz"][1]), Crz=float(f["Crxyz"][2]),
        Ctx=float(f["C_txyz"][0]), Cty=float(f["C_txyz"][1]), Ctz=float(f["C_txyz"][2]),
        omega_max=float(f["omega_max_rad_s"]), Hmin=float(f["Hmin_m"]),
        phi_max=float(f["phi_max_rad"]), theta_max=float(f["theta_max_rad"]),
        terminal_speed_max=float(f["terminal_speed_max_m_s"]),
        I0=float(m["I0_A"]), Rm=float(m["Rm_ohm"]), KV=float(m["KV_rpm_per_V"]),
        Ktau=float(m["Ktau_Nm_per_A"]),
    )
    bp = BEMTParams(
        rho=float(b["rho_air"]), rotor_radius=float(b["rotor_R_m"]),
        pitch=float(b["prop_pitch_m"]), blades=int(b["blades"]),
        kappa_root=float(b["kappa_root"]), kappa_eff=float(b["kappa_eff"]),
        kappa_chord=float(b["kappa_chord"]), lift_slope=float(b["lift_slope_per_rad"]),
        cd0=float(b["Cd0"]), quadrature_order=64,
    )
    bemt = AxialBEMT(bp)
    cal = bemt.calibrate_hover(fp.mass, fp.gravity, float(f["Ct"]), float(f["Ctau"]))
    return FlightDynamics(fp, bemt), cal


def write_csv(path: Path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)



def _candidate_violation_score(metrics: dict, flight_cfg: dict, scenario_cfg: dict) -> float:
    """Rank infeasible Phase-I candidates without weakening any hard constraint."""
    score = 0.0
    score += max(0.0, float(metrics["terminal_position_error_m"]) / 0.05 - 1.0)
    score += max(0.0, float(metrics["terminal_speed_m_s"]) / max(float(flight_cfg["terminal_speed_max_m_s"]), 1e-9) - 1.0)
    score += max(0.0, (float(flight_cfg["Hmin_m"]) - float(metrics["minimum_altitude_m"])) / max(float(flight_cfg["Hmin_m"]), 1.0))
    score += max(0.0, float(metrics["maximum_abs_roll_rad"]) / max(float(flight_cfg["phi_max_rad"]), 1e-9) - 1.0)
    score += max(0.0, float(metrics["maximum_abs_pitch_rad"]) / max(float(flight_cfg["theta_max_rad"]), 1e-9) - 1.0)
    score += max(0.0, float(metrics["maximum_rotor_speed_rad_s"]) / max(float(flight_cfg["omega_max_rad_s"]), 1e-9) - 1.0)
    score += max(0.0, float(metrics["propulsion_energy_J"]) / max(float(scenario_cfg["Emax_J"]), 1e-9) - 1.0)
    return float(score)


def _phase1_service_requirements(cfg) -> dict:
    """Convert the current sensing task/QoS configuration into Phase-I dwell targets.

    This uses the same base-QoS radar information-rate expression as P1.  It is
    only a reference-path design requirement; the joint trajectory manager later
    performs the exact channel/SOCP power-envelope precheck on the replayed path.
    """
    sc = cfg.scenario
    isac = cfg.raw["isac"]
    delta = float(sc["delta_s"])
    D = np.asarray(sc["D_bits"], dtype=float)
    gamma_s = 10.0 ** (float(isac["gamma_s_base_dB"]) / 10.0)
    rate = float(isac["radar_duty"]) / (2.0 * float(isac["radar_pulse_s"])) * np.log2(
        1.0 + float(isac["zeta_r"]) * gamma_s
    )
    slot_bits = float(rate * delta)
    if slot_bits <= 0.0 or not np.isfinite(slot_bits):
        raise ValueError("Invalid base-QoS sensing service per slot in Phase-I configuration")
    required_slots = np.ceil(np.maximum(D, 0.0) / slot_bits - 1e-12).astype(int)
    margin_slots = max(0, int(cfg.phase1.get("service_time_margin_slots", 0)))
    planned_slots = required_slots + margin_slots
    return {
        "base_qos_sensing_rate_bps": float(rate),
        "base_qos_sensing_bits_per_slot": float(slot_bits),
        "required_sensing_slots_per_target": required_slots.tolist(),
        "planned_sensing_slots_per_target": planned_slots.tolist(),
        "required_sensing_time_s_per_target": (planned_slots.astype(float) * delta).tolist(),
        "service_time_margin_slots": int(margin_slots),
    }


def _attempt_schedule(phase_cfg: dict) -> list[tuple[int, float]]:
    routes = max(1, int(phase_cfg.get("route_candidate_count", 3)))
    scales = [float(v) for v in phase_cfg.get("candidate_speed_scales", [1.0, 0.9, 0.8])]
    if not scales:
        scales = [1.0]
    combos = [(r, i, sc) for r in range(routes) for i, sc in enumerate(scales)]
    combos.sort(key=lambda x: (x[0] + x[1], x[0], x[1]))
    limit = max(1, int(phase_cfg.get("dynamic_attempts_max", 3)))
    return [(r, sc) for r, _, sc in combos[:limit]]

def main():
    ap = argparse.ArgumentParser(description="Generate a TRUE-BEMT Phase-I initial flight trajectory")
    ap.add_argument("--config", default=str(ROOT / "config" / "baseline_k3.yaml"))
    ap.add_argument("--output", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    dynamics, cal = build_model(cfg)
    s = cfg.scenario; f = cfg.flight
    p1 = deepcopy(cfg.phase1)
    if bool(p1.get("low_altitude_seed_enabled", False)):
        hmin = float(f["Hmin_m"])
        margin = max(0.0, float(p1.get("low_altitude_margin_above_Hmin_m", 5.0)))
        explicit = p1.get("low_altitude_cruise_altitude_m", None)
        cruise_alt = hmin + margin if explicit is None else float(explicit)
        if cruise_alt < hmin + 1e-9:
            raise ValueError(
                f"low_altitude_cruise_altitude_m={cruise_alt:.3f} m is below Hmin={hmin:.3f} m"
            )
        endpoint_floor = min(float(cfg.scenario["q0_m"][2]), float(cfg.scenario["qe_m"][2]))
        if cruise_alt > endpoint_floor + 1e-9:
            raise ValueError(
                f"Low-altitude seed cruise altitude {cruise_alt:.3f} m exceeds the lower endpoint "
                f"altitude {endpoint_floor:.3f} m; disable low_altitude_seed_enabled for this scenario."
            )
        p1["_low_altitude_cruise_altitude_m"] = float(cruise_alt)
    service_requirements = _phase1_service_requirements(cfg)
    p1["_required_sensing_time_s_per_target"] = service_requirements["required_sensing_time_s_per_target"]
    p1["_required_sensing_slots_per_target"] = service_requirements["required_sensing_slots_per_target"]
    p1["_base_qos_sensing_bits_per_slot"] = service_requirements["base_qos_sensing_bits_per_slot"]
    q0 = np.asarray(s["q0_m"], dtype=float)
    qe = np.asarray(s["qe_m"], dtype=float)
    targets = np.asarray(s["targets_m"], dtype=float)

    ic = cfg.raw["initial_conditions"]
    x0 = hover_initial_state(
        q0,
        velocity=np.asarray(ic["velocity_m_s"], dtype=float),
        euler_attitude=np.asarray(ic["euler_attitude_rad"], dtype=float),
        euler_rates=np.asarray(ic["euler_rates_rad_s"], dtype=float),
    )
    u0 = hover_control(cal.omega_hover)
    # Exact hover-equilibrium audit applies only to the stationary-level initial condition.
    # Nonzero initial states are legitimate global-ablation inputs and are tracked directly.
    dx0 = dynamics.rhs(0.0, x0, u0)
    stationary_level = np.linalg.norm(x0[3:12]) <= 1e-12
    if stationary_level and np.linalg.norm(dx0[3:12]) > 1e-7:
        raise RuntimeError(f"Initial hover calibration failed: nonzero acceleration/rates {dx0[3:12]}")

    # Multi-candidate Phase-I: geometric route/pass-point alternatives plus conservative
    # speed scales are screened under TRUE-BEMT.  Hard constraints are never relaxed.
    attempts = []
    feasible_candidates = []
    infeasible_candidates = []
    for attempt_index, (route_rank, speed_scale) in enumerate(_attempt_schedule(p1), start=1):
        rec = {
            "attempt": int(attempt_index), "route_rank": int(route_rank),
            "speed_scale": float(speed_scale),
        }
        try:
            candidate = generate_phase1_trajectory(
                dynamics, q0, qe, targets, horizon=float(s["T_s"]), phase_cfg=p1,
                initial_state=x0, route_rank=route_rank, speed_scale=speed_scale,
            )
            quick = validate_phase1_result(
                candidate, dynamics, q0, qe, targets,
                Hmin=float(f["Hmin_m"]), phi_max=float(f["phi_max_rad"]),
                theta_max=float(f["theta_max_rad"]),
                terminal_speed_max=float(f["terminal_speed_max_m_s"]),
                omega_max=float(f["omega_max_rad_s"]), Emax=float(s["Emax_J"]),
                coverage_radius_reference=float(p1["target_coverage_radius_reference_m"]),
                expected_initial_state=x0, perform_root_audit=False,
                repairable_terminal_position_m=float(p1.get("terminal_position_repairable_m", 3.0)),
                repairable_terminal_speed_m_s=float(p1.get("terminal_speed_repairable_m_s", f["terminal_speed_max_m_s"])),
                target_visit_tolerance_m=float(p1.get("target_visit_tracking_tolerance_m", 5.0))
                    if bool(p1.get("require_actual_target_hit_for_seed", False)) else None,
            )
            rec.update({
                "generation_status": "OK",
                "flight_phase1_feasible_without_root_audit": bool(quick["flight_phase1_feasible"]),
                "phase1_seed_usable_for_p2_without_root_audit": bool(quick.get("phase1_seed_usable_for_p2", quick["flight_phase1_feasible"])),
                "violation_score": _candidate_violation_score(quick, f, s),
                "propulsion_energy_J": float(quick["propulsion_energy_J"]),
                "terminal_position_error_m": float(quick["terminal_position_error_m"]),
                "terminal_speed_m_s": float(quick["terminal_speed_m_s"]),
                "minimum_altitude_m": float(quick["minimum_altitude_m"]),
                "maximum_abs_roll_rad": float(quick["maximum_abs_roll_rad"]),
                "maximum_abs_pitch_rad": float(quick["maximum_abs_pitch_rad"]),
                "maximum_rotor_speed_rad_s": float(quick["maximum_rotor_speed_rad_s"]),
                "target_order_1_based": quick["target_visit_order_1_based"],
                "path_reference": getattr(candidate.reference, "planner_metadata", {}),
            })
            if quick.get("phase1_seed_usable_for_p2", quick["flight_phase1_feasible"]):
                feasible_candidates.append((candidate, quick, rec))
                if not bool(p1.get("select_best_feasible_candidate", True)):
                    attempts.append(rec)
                    break
            else:
                infeasible_candidates.append((candidate, quick, rec))
        except Exception as exc:
            rec.update({"generation_status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
        attempts.append(rec)

    if feasible_candidates:
        if bool(p1.get("select_best_feasible_candidate", True)):
            repair_pos = max(float(p1.get("terminal_position_repairable_m", 3.0)), 1e-9)
            strict_speed = float(f["terminal_speed_max_m_s"])
            repair_speed = max(strict_speed, float(p1.get("terminal_speed_repairable_m_s", strict_speed)))
            speed_span = max(repair_speed - strict_speed, 1e-9)
            def seed_rank(item):
                m = item[1]
                strict_rank = 0 if bool(m.get("flight_phase1_feasible", False)) else 1
                # Phase-I is an initializer, not the final energy optimizer:
                # among repairable seeds, prefer the smallest endpoint repair
                # burden before comparing propulsion energy.
                repair_burden = (
                    float(m["terminal_position_error_m"]) / repair_pos
                    + max(0.0, float(m["terminal_speed_m_s"]) - strict_speed) / speed_span
                )
                return (strict_rank, repair_burden, float(m["propulsion_energy_J"]), item[2]["attempt"])
            candidate, _, selected_rec = min(feasible_candidates, key=seed_rank)
        else:
            candidate, _, selected_rec = feasible_candidates[0]
        result = candidate
    elif infeasible_candidates:
        result, _, selected_rec = min(
            infeasible_candidates, key=lambda item: (float(item[2]["violation_score"]), float(item[1]["propulsion_energy_J"]))
        )
    else:
        (out / "phase1_candidate_attempts.json").write_text(
            json.dumps({"selected_attempt": None, "attempts": attempts}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise RuntimeError("All Phase-I candidate generations failed before a trajectory could be integrated; inspect phase1_candidate_attempts.json")

    # Authoritative validation of the selected seed includes the expensive BEMT root audit.
    metrics = validate_phase1_result(
        result, dynamics, q0, qe, targets,
        Hmin=float(f["Hmin_m"]), phi_max=float(f["phi_max_rad"]),
        theta_max=float(f["theta_max_rad"]),
        terminal_speed_max=float(f["terminal_speed_max_m_s"]),
        omega_max=float(f["omega_max_rad_s"]), Emax=float(s["Emax_J"]),
        coverage_radius_reference=float(p1["target_coverage_radius_reference_m"]),
        expected_initial_state=x0, perform_root_audit=True,
        repairable_terminal_position_m=float(p1.get("terminal_position_repairable_m", 3.0)),
        repairable_terminal_speed_m_s=float(p1.get("terminal_speed_repairable_m_s", f["terminal_speed_max_m_s"])),
        target_visit_tolerance_m=float(p1.get("target_visit_tracking_tolerance_m", 5.0))
            if bool(p1.get("require_actual_target_hit_for_seed", False)) else None,
    )
    selected_attempt = int(selected_rec["attempt"])
    for rec in attempts:
        rec["selected"] = bool(int(rec.get("attempt", -1)) == selected_attempt)
    (out / "phase1_candidate_attempts.json").write_text(
        json.dumps({"selected_attempt": selected_attempt, "attempts": attempts}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics["phase1_candidate_selection"] = {
        "selected_attempt": selected_attempt,
        "attempt_count": len(attempts),
        "selected_route_rank": int(selected_rec["route_rank"]),
        "selected_speed_scale": float(selected_rec["speed_scale"]),
        "selection_rule": ("strict-feasible first; otherwise minimum normalized endpoint-repair burden, then propulsion energy"
                           if feasible_candidates else "minimum normalized hard-constraint violation among infeasible candidates"),
    }
    metrics["phase1_service_reference_requirements"] = service_requirements
    metrics["hover_calibration"] = {
        "omega_hover_rad_s": cal.omega_hover,
        "induced_velocity_hover_m_s": cal.vi_hover,
        "raw_BEMT_hover_thrust_N": cal.raw_thrust_hover,
        "raw_BEMT_hover_torque_Nm": cal.raw_torque_hover,
        "reference_hover_thrust_per_rotor_N": cal.thrust_reference,
        "reference_hover_torque_per_rotor_Nm": cal.torque_reference,
        "kF": cal.kF,
        "kQ": cal.kQ,
        "initial_control_u": u0.tolist(),
    }
    metrics["path_reference"] = {
        "waypoints_m": result.waypoints.tolist(),
        "move_time_s": result.reference.total_time,
        "cruise_speed_setting_m_s": result.reference.cruise_speed,
        "acceleration_ramp_setting_s": result.reference.accel_ramp,
        "planner_metadata": getattr(result.reference, "planner_metadata", {}),
    }

    # Flight-state trajectory table.
    traj_rows = []
    for ti, xi in zip(result.times, result.states):
        va = dynamics.axial_speed(xi)
        traj_rows.append([float(ti), *map(float, xi), float(va)])
    write_csv(out / "initial_trajectory.csv", ["t_s", *[
        "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps", "phi_rad", "theta_rad", "psi_rad",
        "phi_dot_radps", "theta_dot_radps", "psi_dot_radps", "Eprop_J", "v_axial_mps"
    ]], traj_rows)

    control_rows = []
    for j, u in enumerate(result.controls):
        om = result.rotor_speeds[j]
        control_rows.append([
            float(result.control_edges[j]), float(result.control_edges[j + 1]),
            *map(float, u), *map(float, om),
        ])
    write_csv(out / "initial_control_seed_highres.csv",
              ["t_start_s", "t_end_s", "u1", "u2", "u3", "u4",
               "omega1_rad_s", "omega2_rad_s", "omega3_rad_s", "omega4_rad_s"], control_rows)

    # Scheduler-grid handoff: q[n], Phi[n] at t_n=n*Delta, n=0,...,N.
    delta = float(s["delta_s"])
    scheduler_times = np.arange(0.0, float(s["T_s"]) + 0.5 * delta, delta)
    scheduler_rows = []
    for n, tn in enumerate(scheduler_times):
        xn = np.array([np.interp(tn, result.times, result.states[:, k]) for k in range(13)])
        scheduler_rows.append([int(n), float(tn), *map(float, xn[:3]), *map(float, xn[6:9])])
    write_csv(out / "trajectory_at_scheduler_grid.csv",
              ["n", "t_s", "x_m", "y_m", "z_m", "phi_rad", "theta_rad", "psi_rad"],
              scheduler_rows)

    np.savez_compressed(
        out / "initial_trajectory_and_seed.npz",
        times=result.times, states=result.states,
        control_edges=result.control_edges, controls=result.controls,
        rotor_speeds=result.rotor_speeds, target_order=np.asarray(result.target_order),
        waypoints=result.waypoints,
    )
    with (out / "initial_trajectory_metrics.json").open("w", encoding="utf-8") as fjson:
        json.dump(metrics, fjson, ensure_ascii=False, indent=2, default=lambda obj: obj.item() if isinstance(obj, np.generic) else str(obj))

    report = [
        "# Phase-I initial trajectory report",
        "",
        f"**Status:** `{metrics['status']}` (strict flight check + P2-repairable seed check)",
        "",
        "## Physical model",
        "",
        "- 13-state TeX flight model with TRUE-BEMT axial inflow closure.",
        "- BEMT thrust/torque scales calibrated at the TeX hover reference point.",
        "- Motor electrical power integrated into the propulsion-energy state.",
        "- Initial state: stationary level hover; zero velocity, Euler angles and Euler-angle rates.",
        "",
        "## Initial trajectory results",
        "",
        f"- Target visitation order (1-based): `{metrics['target_visit_order_1_based']}`.",
        f"- Phase-I candidate selected: attempt `{metrics['phase1_candidate_selection']['selected_attempt']}`; route rank `{metrics['phase1_candidate_selection']['selected_route_rank']}`; speed scale `{metrics['phase1_candidate_selection']['selected_speed_scale']}`.",
        f"- Planner mode: `{getattr(result.reference, 'planner_metadata', {}).get('planner_mode', 'legacy_center_cubic')}`; exact-target visit `{getattr(result.reference, 'planner_metadata', {}).get('exact_target_visit_required', False)}`; auxiliary turn points `{getattr(result.reference, 'planner_metadata', {}).get('auxiliary_turn_point_count', 0)}`.",
        f"- Base-QoS sensing requirement: `{service_requirements['required_sensing_slots_per_target']}` slots per target before optional Phase-I margin; planning dwell times `{[round(v, 3) for v in service_requirements['required_sensing_time_s_per_target']]}` s.",
        f"- Terminal position error: `{metrics['terminal_position_error_m']:.6f} m`.",
        f"- Terminal speed: `{metrics['terminal_speed_m_s']:.6f} m/s`.",
        f"- Minimum altitude: `{metrics['minimum_altitude_m']:.6f} m` (TeX lower bound {f['Hmin_m']} m).",
        f"- Maximum absolute roll/pitch: `{metrics['maximum_abs_roll_rad']:.6f}` / `{metrics['maximum_abs_pitch_rad']:.6f} rad`.",
        f"- Rotor-speed range: `{metrics['minimum_rotor_speed_rad_s']:.6f}` to `{metrics['maximum_rotor_speed_rad_s']:.6f} rad/s` (TeX upper bound {f['omega_max_rad_s']} rad/s).",
        f"- Maximum axial inflow magnitude: `{metrics['maximum_abs_axial_speed_m_s']:.6f} m/s`.",
        f"- Sampled BEMT unique-positive-root audit (9 time points, 4 rotors each): `{metrics['bemt_unique_root_sample_audit_passed']}`; maximum sampled closure residual `{metrics['bemt_max_sampled_closure_residual_N']:.3e} N`.",
        f"- TRUE-BEMT propulsion energy: `{metrics['propulsion_energy_J'] / 1000.0:.6f} kJ`.",
        f"- Remaining amount under the 70 kJ total-energy cap before RF and UAV CPU energy: `{metrics['propulsion_energy_budget_margin_J_before_RF_and_CPU'] / 1000.0:.6f} kJ`.",
        "",
        "## Target proximity diagnostic",
        "",
        f"- Minimum horizontal distances to targets 1..{len(targets)}: `{[round(v, 4) for v in metrics['minimum_horizontal_distance_to_targets_m']]}` m.",
        f"- Time inside the TeX optimistic 97 m horizontal reference radius: `{[round(v, 3) for v in metrics['time_within_reference_97m_horizontal_radius_s']]}` s.",
        "- The 97 m diagnostic is not a per-slot SOCP certificate.",
        "",
        "## Scope limitations",
        "",
        "- This is a Phase-I flight-only feasible trajectory, not a propulsion-energy optimum.",
        "- P1 ISAC SOCP feasibility has not yet been solved or certified.",
        "- RF energy and UAV CPU energy have not been added; therefore the full 70 kJ system-energy constraint is not certified.",
        f"- The Phase-I controller seed has {len(result.controls)} intervals at approximately {float(p1['controller_dt_s']):g} s. The joint trajectory manager requires the Phase-I and P2 piecewise-constant control grids to match exactly, then replays TRUE-BEMT before use.",
        "",
    ]
    (out / "phase1_report.md").write_text("\n".join(report), encoding="utf-8")

    # Top-down path plot with the TeX scenario geometry and reference circles.
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    ax.plot(result.states[:, 0], result.states[:, 1], linewidth=2.0, label="TRUE-BEMT Phase-I trajectory")
    ax.scatter([q0[0]], [q0[1]], marker="s", s=75, label="Start")
    ax.scatter([qe[0]], [qe[1]], marker="*", s=130, label="End")
    colors = [None] * len(targets)
    radius = float(p1["target_coverage_radius_reference_m"])
    for k, target in enumerate(targets):
        ax.scatter([target[0]], [target[1]], marker="x", s=75, label=f"Target {k+1}")
        circle = plt.Circle((target[0], target[1]), radius, fill=False, linestyle="--", linewidth=1.0)
        ax.add_patch(circle)
    ax.set_xlim(0, float(s["area_xy_m"][0])); ax.set_ylim(0, float(s["area_xy_m"][1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("Phase-I initial trajectory (flight-only validation)")
    ax.grid(True, alpha=0.25); ax.legend(loc="best", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "initial_trajectory_topdown.png", dpi=180); plt.close(fig)

    # Altitude and attitude validation plot.
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(result.times, result.states[:, 2]); axes[0].axhline(float(f["Hmin_m"]), linestyle="--")
    axes[0].set_ylabel("Altitude (m)"); axes[0].grid(True, alpha=0.25)
    axes[1].plot(result.times, result.states[:, 6], label="roll")
    axes[1].plot(result.times, result.states[:, 7], label="pitch")
    axes[1].axhline(float(f["phi_max_rad"]), linestyle="--", alpha=0.5)
    axes[1].axhline(-float(f["phi_max_rad"]), linestyle="--", alpha=0.5)
    axes[1].set_ylabel("Attitude (rad)"); axes[1].legend(); axes[1].grid(True, alpha=0.25)
    axes[2].plot(result.times, np.linalg.norm(result.states[:, 3:6], axis=1))
    axes[2].set_ylabel("Speed (m/s)"); axes[2].set_xlabel("Time (s)"); axes[2].grid(True, alpha=0.25)
    fig.tight_layout(); fig.savefig(out / "initial_trajectory_constraints.png", dpi=180); plt.close(fig)

    print(json.dumps({
        "status": metrics["status"],
        "target_order_1_based": metrics["target_visit_order_1_based"],
        "terminal_position_error_m": metrics["terminal_position_error_m"],
        "terminal_speed_m_s": metrics["terminal_speed_m_s"],
        "minimum_altitude_m": metrics["minimum_altitude_m"],
        "max_abs_roll_rad": metrics["maximum_abs_roll_rad"],
        "max_abs_pitch_rad": metrics["maximum_abs_pitch_rad"],
        "max_rotor_speed_rad_s": metrics["maximum_rotor_speed_rad_s"],
        "propulsion_energy_J": metrics["propulsion_energy_J"],
        "coverage_time_s": metrics["time_within_reference_97m_horizontal_radius_s"],
        "full_ISAC_SOCP_feasibility_checked": False,
    }, ensure_ascii=False, indent=2))
    if not metrics.get("phase1_seed_usable_for_p2", metrics["flight_phase1_feasible"]):
        raise SystemExit("Phase-I trajectory is not a usable P2 seed; inspect strict/seed hard checks in metrics JSON.")


if __name__ == "__main__":
    main()
