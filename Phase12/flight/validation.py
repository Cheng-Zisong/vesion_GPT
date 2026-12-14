from __future__ import annotations

import numpy as np
from .dynamics import FlightDynamics, control_to_rotor_speeds
from .trajectory_initializer import PhaseIResult


def validate_phase1_result(result: PhaseIResult, dynamics: FlightDynamics,
                           q0: np.ndarray, qe: np.ndarray, targets: np.ndarray,
                           *, Hmin: float, phi_max: float, theta_max: float,
                           terminal_speed_max: float, omega_max: float,
                           Emax: float, coverage_radius_reference: float = 97.0,
                           expected_initial_state: np.ndarray | None = None,
                           perform_root_audit: bool = True,
                           repairable_terminal_position_m: float = 3.0,
                           repairable_terminal_speed_m_s: float | None = None,
                           target_visit_tolerance_m: float | None = None) -> dict:
    t = result.times
    x = result.states
    p = dynamics.p
    rotor = np.vstack([control_to_rotor_speeds(u, omega_max) for u in result.controls])
    distances = []
    coverage_duration = []
    for target in np.asarray(targets, dtype=float):
        d = np.linalg.norm(x[:, :2] - target[:2], axis=1)
        distances.append(float(np.min(d)))
        inside = d <= coverage_radius_reference
        duration = float(np.sum(np.diff(t) * (inside[:-1] & inside[1:])))
        coverage_duration.append(duration)

    terminal_position_error = float(np.linalg.norm(x[-1, :3] - np.asarray(qe, dtype=float)))
    terminal_speed = float(np.linalg.norm(x[-1, 3:6]))

    # Slow audit of the TeX unique-positive-root assumption at nine points along the flight.
    # Candidate screening may skip this expensive audit; the finally selected seed is always
    # revalidated with perform_root_audit=True before it is written as authoritative output.
    root_audit = []
    root_audit_ok = True
    max_root_residual = 0.0
    if perform_root_audit:
        for idx in np.linspace(0, len(t) - 1, 9, dtype=int):
            ti = float(t[idx])
            seg = min(max(int(np.searchsorted(result.control_edges, ti, side="right") - 1), 0), len(result.controls) - 1)
            om = control_to_rotor_speeds(result.controls[seg], omega_max)
            va = dynamics.axial_speed(x[idx])
            counts = []
            for w in om:
                roots = dynamics.bemt.count_positive_roots(float(w), va, vi_max=40.0, scan_points=300)
                counts.append(len(roots))
                if len(roots) != 1:
                    root_audit_ok = False
                for root in roots:
                    max_root_residual = max(max_root_residual,
                        abs(dynamics.bemt.closure_residual(root, float(w), va)))
            root_audit.append({"t_s": ti, "v_axial_m_s": va, "positive_root_counts_per_rotor": counts})

    metrics = {
        "status": "NOT_VALIDATED",
        "state_dimension": int(x.shape[1]),
        "control_intervals": int(result.controls.shape[0]),
        "control_interval_s": float(np.mean(np.diff(result.control_edges))),
        "target_visit_order_0_based": list(result.target_order),
        "target_visit_order_1_based": [int(i + 1) for i in result.target_order],
        "terminal_position_m": x[-1, :3].tolist(),
        "terminal_position_error_m": terminal_position_error,
        "terminal_speed_m_s": terminal_speed,
        "minimum_altitude_m": float(np.min(x[:, 2])),
        "maximum_abs_roll_rad": float(np.max(np.abs(x[:, 6]))),
        "maximum_abs_pitch_rad": float(np.max(np.abs(x[:, 7]))),
        "maximum_abs_yaw_rad": float(np.max(np.abs(x[:, 8]))),
        "maximum_speed_m_s": float(np.max(np.linalg.norm(x[:, 3:6], axis=1))),
        "minimum_rotor_speed_rad_s": float(np.min(rotor)),
        "maximum_rotor_speed_rad_s": float(np.max(rotor)),
        "propulsion_energy_J": float(x[-1, 12]),
        "propulsion_energy_budget_J": float(Emax),
        "propulsion_energy_budget_margin_J_before_RF_and_CPU": float(Emax - x[-1, 12]),
        "minimum_horizontal_distance_to_targets_m": distances,
        "time_within_reference_97m_horizontal_radius_s": coverage_duration,
        "reference_coverage_radius_m_is_not_SOCP_certificate": True,
        "bemt_unique_positive_root_sample_audit": root_audit,
        "bemt_unique_root_sample_audit_passed": root_audit_ok if perform_root_audit else None,
        "bemt_root_sample_audit_performed": bool(perform_root_audit),
        "bemt_max_sampled_closure_residual_N": max_root_residual if perform_root_audit else None,
        "full_ISAC_SOCP_feasibility_checked": False,
        "total_energy_feasibility_checked": False,
        "notes": [
            "The 97 m reference radius is the optimistic geometry figure discussed in the TeX; it is not an exact SOCP coverage certificate.",
            "Propulsion energy is reported separately. RF and UAV CPU energy are not included in this Phase-I flight-only result.",
            "Phase-I controller grid is a high-resolution seed; it is not the later P2 M=10/M=48 optimization parameterization.",
        ],
    }
    expected_x0 = np.zeros(13, dtype=float) if expected_initial_state is None else np.asarray(expected_initial_state, dtype=float).reshape(13)
    if expected_initial_state is None:
        expected_x0[:3] = np.asarray(q0, dtype=float)
    hard_checks = {
        "terminal_position": terminal_position_error <= 0.05,
        "terminal_speed": terminal_speed <= terminal_speed_max,
        "minimum_altitude": metrics["minimum_altitude_m"] >= Hmin - 1e-6,
        "roll_bound": metrics["maximum_abs_roll_rad"] <= phi_max + 1e-6,
        "pitch_bound": metrics["maximum_abs_pitch_rad"] <= theta_max + 1e-6,
        "rotor_speed_bound": metrics["maximum_rotor_speed_rad_s"] <= omega_max + 1e-6,
        "initial_position": np.linalg.norm(x[0, :3] - expected_x0[:3]) <= 1e-8,
        "initial_velocity": np.linalg.norm(x[0, 3:6] - expected_x0[3:6]) <= 1e-8,
        "initial_attitude_and_rates": np.linalg.norm(x[0, 6:12] - expected_x0[6:12]) <= 1e-8,
        "propulsion_energy_alone_below_Emax": x[-1, 12] <= Emax,
        "sampled_BEMT_unique_positive_root": root_audit_ok if perform_root_audit else True,
    }
    if target_visit_tolerance_m is not None:
        tol = max(0.0, float(target_visit_tolerance_m))
        hard_checks["exact_target_visit_tracking"] = bool(all(d <= tol + 1e-9 for d in distances))
        metrics["target_visit_tracking_tolerance_m"] = tol
    metrics["maximum_abs_axial_speed_m_s"] = float(np.max([abs(dynamics.axial_speed(xi)) for xi in x]))
    metrics["hard_checks"] = hard_checks
    metrics["flight_phase1_feasible"] = bool(all(hard_checks.values()))

    # V18: Phase-I may hand a *small* terminal position/speed defect to the joint
    # entry restoration.  This does NOT relax the final flight constraints: the
    # joint trajectory manager must repair both endpoint position and speed with a
    # fresh TRUE-BEMT replay before service precheck/P1 are allowed to start.
    repair_speed = (float(terminal_speed_max) if repairable_terminal_speed_m_s is None
                    else max(float(terminal_speed_max), float(repairable_terminal_speed_m_s)))
    seed_checks = dict(hard_checks)
    seed_checks.pop("terminal_position", None)
    seed_checks.pop("terminal_speed", None)
    seed_checks["terminal_position_repairable"] = terminal_position_error <= float(repairable_terminal_position_m) + 1e-9
    seed_checks["terminal_speed_repairable"] = terminal_speed <= repair_speed + 1e-9
    metrics["seed_hard_checks"] = seed_checks
    metrics["repairable_terminal_position_limit_m"] = float(repairable_terminal_position_m)
    metrics["repairable_terminal_speed_limit_m_s"] = repair_speed
    metrics["phase1_seed_usable_for_p2"] = bool(all(seed_checks.values()))
    if metrics["flight_phase1_feasible"]:
        metrics["status"] = "FLIGHT_PHASE1_FEASIBLE"
    elif metrics["phase1_seed_usable_for_p2"]:
        metrics["status"] = "FLIGHT_PHASE1_SEED_REPAIRABLE_BY_P2"
    else:
        metrics["status"] = "FLIGHT_PHASE1_INFEASIBLE"
    return metrics
