from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares
from scipy.integrate import solve_ivp

from .bemt import AxialBEMT
from .dynamics import (
    FlightDynamics, FlightParams, hover_initial_state, rotor_speeds_to_control,
    body_thrust_axis,
)


@dataclass
class PathReference:
    spline: CubicSpline
    length: float
    total_time: float
    accel_ramp: float
    cruise_speed: float

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = float(t)
        Tacc = self.accel_ramp
        vmax = self.cruise_speed
        L = self.length
        Tmove = self.total_time
        d_acc = 0.5 * vmax * Tacc
        d_cruise = L - 2.0 * d_acc
        t_cruise = d_cruise / vmax
        if t <= Tacc:
            tau = np.clip(t / Tacc, 0.0, 1.0)
            s = vmax * Tacc * _int_s7(tau)
            sd = vmax * _s7(tau)
            sdd = vmax / Tacc * _ds7(tau)
        elif t <= Tacc + t_cruise:
            s = d_acc + vmax * (t - Tacc)
            sd = vmax
            sdd = 0.0
        elif t <= Tmove:
            tau = np.clip((t - (Tacc + t_cruise)) / Tacc, 0.0, 1.0)
            s = d_acc + d_cruise + vmax * Tacc * (tau - _int_s7(tau))
            sd = vmax * (1.0 - _s7(tau))
            sdd = -vmax / Tacc * _ds7(tau)
        else:
            s, sd, sdd = L, 0.0, 0.0
        q = np.asarray(self.spline(s), dtype=float)
        qs = np.asarray(self.spline(s, 1), dtype=float)
        qss = np.asarray(self.spline(s, 2), dtype=float)
        v = qs * sd
        a = qss * sd**2 + qs * sdd
        return q, v, a


def _s7(tau: float | np.ndarray):
    return 35.0 * tau**4 - 84.0 * tau**5 + 70.0 * tau**6 - 20.0 * tau**7


def _ds7(tau: float | np.ndarray):
    return 140.0 * tau**3 - 420.0 * tau**4 + 420.0 * tau**5 - 140.0 * tau**6


def _int_s7(tau: float | np.ndarray):
    return 7.0 * tau**5 - 14.0 * tau**6 + 10.0 * tau**7 - 2.5 * tau**8




def _select_terminal_bridge_duration(distance_m: float, speed_m_s: float, remaining_s: float, *,
                                     min_duration_s: float = 5.0, max_duration_s: float = 8.0,
                                     brake_accel_m_s2: float = 1.0, hover_reserve_s: float = 6.0,
                                     minimum_step_s: float = 0.25) -> float:
    """Choose a short terminal bridge and reserve time for a true hover hold.

    V12 stretched the quintic bridge over *all* remaining mission time.  When the
    vehicle was already only a few metres from q_e this made the reference move
    unnecessarily slowly and could amplify endpoint crossings.  V13 chooses a
    finite bridge duration from stopping-distance/time scales, clips it to a small
    [min,max] band, and keeps the rest of the horizon for zero-velocity hover.
    """
    remaining = max(float(minimum_step_s), float(remaining_s))
    min_dur = max(float(minimum_step_s), float(min_duration_s))
    max_dur = max(min_dur, float(max_duration_s))
    a_brake = max(1e-3, float(brake_accel_m_s2))
    reserve = max(0.0, float(hover_reserve_s))

    # Characteristic time needed to dissipate current speed and cover the
    # remaining position error with a smooth, zero-terminal-velocity bridge.
    t_speed = max(0.0, float(speed_m_s)) / a_brake
    t_distance = math.sqrt(max(0.0, 2.0 * float(distance_m) / a_brake))
    desired = max(min_dur, 1.25 * t_speed, 1.25 * t_distance)
    desired = min(desired, max_dur)

    # Preserve a real hover interval whenever the available horizon permits it.
    available_for_bridge = remaining - reserve
    if available_for_bridge >= float(minimum_step_s):
        return float(max(float(minimum_step_s), min(desired, available_for_bridge)))
    return float(max(float(minimum_step_s), min(desired, remaining)))


def _terminal_velocity_latch_eligible(distance_m: float, speed_m_s: float, remaining_s: float, *,
                                      activation_radius_m: float = 1.2,
                                      max_capture_speed_m_s: float = 2.8,
                                      min_remaining_s: float = 3.0) -> bool:
    """Backward-compatible V14 radius trigger used by older tests/configs."""
    return (
        float(distance_m) <= max(0.05, float(activation_radius_m)) + 1e-12
        and float(speed_m_s) <= max(0.05, float(max_capture_speed_m_s)) + 1e-12
        and float(remaining_s) >= max(0.0, float(min_remaining_s)) - 1e-12
    )


def _predict_terminal_stop_point(position_m: np.ndarray, velocity_m_s: np.ndarray,
                                 braking_accel_m_s2: float) -> np.ndarray:
    """Predict the zero-speed point under constant deceleration opposite velocity.

    This is intentionally a simple kinematic predictor for Phase-I gating, not a
    replacement for TRUE-BEMT replay.  For speed v and nominal deceleration a,
    stopping displacement is v^2/(2a) in the instantaneous velocity direction.
    """
    position = np.asarray(position_m, dtype=float)
    velocity = np.asarray(velocity_m_s, dtype=float)
    speed = float(np.linalg.norm(velocity))
    if speed <= 1e-12:
        return position.copy()
    a_brake = max(1e-3, float(braking_accel_m_s2))
    return position + velocity * (speed / (2.0 * a_brake))


def _terminal_predictive_stop_eligible(position_m: np.ndarray, velocity_m_s: np.ndarray, endpoint_m: np.ndarray,
                                       remaining_s: float, *, braking_accel_m_s2: float = 0.8,
                                       predicted_stop_radius_m: float = 1.8,
                                       max_current_distance_m: float = 5.0,
                                       max_speed_m_s: float = 3.2,
                                       min_remaining_s: float = 5.0) -> tuple[bool, float, np.ndarray]:
    """V15 predictive-stop latch gate.

    Phase-I should start braking *before* it enters a tiny endpoint ball.  The
    latch is armed when a conservative constant-deceleration stopping prediction
    lies safely inside the P2-repairable endpoint ball.  This avoids the V14
    pattern of entering a 1.2 m ball at >2 m/s and then inevitably overshooting.
    """
    position = np.asarray(position_m, dtype=float)
    velocity = np.asarray(velocity_m_s, dtype=float)
    endpoint = np.asarray(endpoint_m, dtype=float)
    current_distance = float(np.linalg.norm(position - endpoint))
    speed = float(np.linalg.norm(velocity))
    predicted = _predict_terminal_stop_point(position, velocity, braking_accel_m_s2)
    predicted_distance = float(np.linalg.norm(predicted - endpoint))
    eligible = (
        current_distance <= max(0.05, float(max_current_distance_m)) + 1e-12
        and predicted_distance <= max(0.05, float(predicted_stop_radius_m)) + 1e-12
        and speed <= max(0.05, float(max_speed_m_s)) + 1e-12
        and float(remaining_s) >= max(0.0, float(min_remaining_s)) - 1e-12
    )
    return bool(eligible), predicted_distance, predicted


def choose_shortest_target_order(q0: np.ndarray, qe: np.ndarray, targets: np.ndarray,
                                 pass_altitude: float) -> tuple[int, ...]:
    """Choose a short waypoint ordering for the initializer.

    Exact permutations are retained for small ablation scenarios.  For larger K,
    factorial enumeration is replaced by deterministic nearest-neighbour + 2-opt
    so changing the global target count does not make Phase-I unusable.
    """
    pass_points = np.asarray(targets, dtype=float).copy()
    pass_points[:, 2] = pass_altitude
    K=len(pass_points)
    if K <= 8:
        best_order: tuple[int, ...] | None = None
        best_length = math.inf
        for order in permutations(range(K)):
            pts = np.vstack([q0, pass_points[list(order)], qe])
            length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            if length < best_length:
                best_length, best_order = length, tuple(order)
        assert best_order is not None
        return best_order

    remaining=set(range(K));order=[];cur=np.asarray(q0,float)
    while remaining:
        nxt=min(remaining,key=lambda i:(float(np.linalg.norm(pass_points[i]-cur)),i))
        order.append(nxt);remaining.remove(nxt);cur=pass_points[nxt]
    def length(ord_):
        pts=np.vstack([q0,pass_points[list(ord_)],qe])
        return float(np.sum(np.linalg.norm(np.diff(pts,axis=0),axis=1)))
    improved=True
    while improved:
        improved=False;base=length(order)
        for i in range(K-1):
            for j in range(i+2,K+1):
                cand=order[:i]+list(reversed(order[i:j]))+order[j:]
                val=length(cand)
                if val < base-1e-9:
                    order=cand;base=val;improved=True
    return tuple(order)


def build_path_reference(q0: np.ndarray, qe: np.ndarray, targets: np.ndarray,
                         *, spline_samples: int, cruise_speed: float,
                         accel_ramp: float, horizon: float) -> tuple[PathReference, tuple[int, ...], np.ndarray]:
    order = choose_shortest_target_order(q0, qe, targets, float(q0[2]))
    target_pass = np.asarray(targets, dtype=float).copy()
    target_pass[:, 2] = float(q0[2])
    waypoints = np.vstack([q0, target_pass[list(order)], qe])
    knot = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))]
    spline_parameter = CubicSpline(knot, waypoints, axis=0, bc_type="natural")
    s_parameter = np.linspace(0.0, knot[-1], int(spline_samples))
    q_parameter = spline_parameter(s_parameter)
    s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q_parameter, axis=0), axis=1))]
    # Arc-length spline: derivatives are now with respect to physical path length.
    arc_spline = CubicSpline(s_arc, q_parameter, axis=0, bc_type="natural")
    length = float(s_arc[-1])
    total_time = float(accel_ramp + length / cruise_speed)
    if total_time > horizon:
        raise ValueError(
            f"Phase-I path needs {total_time:.3f}s but TeX horizon is {horizon:.3f}s; "
            "reduce the algorithmic route speed/ramp or change the route heuristic."
        )
    ref = PathReference(arc_spline, length, total_time, accel_ramp, cruise_speed)
    return ref, order, waypoints


def _reference_attitude_arrays(ref: PathReference, dynamics: FlightDynamics,
                               times: np.ndarray, dt: float):
    p = dynamics.p
    q = np.zeros((len(times), 3)); v = np.zeros_like(q); a = np.zeros_like(q)
    for i, t in enumerate(times):
        q[i], v[i], a[i] = ref(float(t))
    drag = np.column_stack([
        np.sign(v[:, 0]) * p.Crx * v[:, 0]**2,
        np.sign(v[:, 1]) * p.Cry * v[:, 1]**2,
        np.sign(v[:, 2]) * p.Crz * v[:, 2]**2,
    ])
    force_vec = np.column_stack([
        p.mass * a[:, 0] + drag[:, 0],
        p.mass * a[:, 1] + drag[:, 1],
        p.mass * a[:, 2] + p.mass * p.gravity + drag[:, 2],
    ])
    force_norm = np.linalg.norm(force_vec, axis=1)
    b3 = force_vec / force_norm[:, None]
    phi = np.arcsin(np.clip(-b3[:, 1], -1.0, 1.0))
    theta = np.arctan2(b3[:, 0], b3[:, 2])
    phi_dot = np.gradient(phi, dt)
    theta_dot = np.gradient(theta, dt)
    phi_ddot = np.gradient(phi_dot, dt)
    theta_ddot = np.gradient(theta_dot, dt)
    return {
        "q": q, "v": v, "a": a, "force_norm": force_norm,
        "v_axial": np.sum(v * b3, axis=1),
        "phi_dot": phi_dot, "theta_dot": theta_dot,
        "phi_ddot": phi_ddot, "theta_ddot": theta_ddot,
    }


class RotorAllocator:
    """Invert the four generalized force/torque equations using TRUE-BEMT loads."""
    def __init__(self, dynamics: FlightDynamics, scan_points: int = 40, max_nfev: int = 30):
        self.dyn = dynamics
        self.scan_points = int(scan_points)
        self.max_nfev = int(max_nfev)
        self.p = dynamics.p
        cal = dynamics.bemt.calibration
        if cal is None:
            raise RuntimeError("BEMT hover calibration is required before rotor allocation")
        self.q_ref = cal.torque_reference

    def _loads(self, omega: np.ndarray, va: float):
        F = np.zeros(4); Q = np.zeros(4)
        for j, om in enumerate(omega):
            _, F[j], Q[j] = self.dyn.bemt.calibrated_loads(float(om), float(va))
        return F, Q

    def allocate(self, F_sum: float, v_axial: float, phi_dot: float, theta_dot: float,
                 psi_dot: float, phi_ddot: float, theta_ddot: float, psi_ddot: float,
                 previous_guess: np.ndarray | None = None) -> np.ndarray:
        p = self.p
        omega_grid = np.linspace(250.0, p.omega_max, self.scan_points)
        valid: list[tuple[float, float]] = []
        for om in omega_grid:
            try:
                _, thrust, _ = self.dyn.bemt.calibrated_loads(float(om), float(v_axial))
                valid.append((float(om), float(thrust)))
            except RuntimeError:
                continue
        if len(valid) < 2:
            raise RuntimeError(f"No BEMT-valid rotor-speed interval at v_a={v_axial:.6g} m/s")
        omega_lower = valid[0][0]
        vals: list[tuple[float, float]] = []
        for om, thrust in valid:
            vals.append((om, thrust - F_sum / 4.0))
        bracket = None
        for (oa, fa), (ob, fb) in zip(vals[:-1], vals[1:]):
            if fa == 0.0 or fa * fb < 0.0:
                bracket = (oa, ob)
                break
        if bracket is None:
            if vals[-1][1] < 0.0:
                raise RuntimeError(
                    f"Required thrust exceeds TRUE-BEMT capability at omega_max: "
                    f"F_sum/4={F_sum/4:.4f} N, v_a={v_axial:.4f} m/s"
                )
            omega0 = vals[0][0]
        else:
            def equal_thrust_residual(om):
                _, thrust, _ = self.dyn.bemt.calibrated_loads(float(om), float(v_axial))
                return thrust - F_sum / 4.0
            omega0 = float(brentq(equal_thrust_residual, *bracket, xtol=1e-7))
        if previous_guess is None:
            guess = np.full(4, omega0)
        else:
            guess = np.clip(np.asarray(previous_guess, dtype=float).reshape(4), omega_lower, p.omega_max)

        def residual(omega):
            F, Q = self._loads(omega, v_axial)
            omega_bar = omega[0] - omega[1] + omega[2] - omega[3]
            tau_x_req = (
                p.Jx * phi_ddot - (p.Jy - p.Jz) * theta_dot * psi_dot
                + p.Jm * omega_bar * theta_dot + np.sign(phi_dot) * p.Ctx * phi_dot**2
            )
            tau_y_req = (
                p.Jy * theta_ddot - (p.Jz - p.Jx) * phi_dot * psi_dot
                - p.Jm * omega_bar * phi_dot + np.sign(theta_dot) * p.Cty * theta_dot**2
            )
            tau_z_req = (
                p.Jz * psi_ddot - (p.Jx - p.Jy) * theta_dot * phi_dot
                + np.sign(psi_dot) * p.Ctz * psi_dot**2
            )
            return np.array([
                (np.sum(F) - F_sum) / max(p.mass * p.gravity, 1.0),
                (p.arm * (F[1] - F[3]) - tau_x_req) / max(p.arm * p.mass * p.gravity, 1.0),
                (p.arm * (F[2] - F[0]) - tau_y_req) / max(p.arm * p.mass * p.gravity, 1.0),
                (Q[0] - Q[1] + Q[2] - Q[3] - tau_z_req) / max(self.q_ref, 1e-3),
            ])

        sol = least_squares(
            residual, guess,
            bounds=(np.full(4, omega_lower), np.full(4, p.omega_max)),
            xtol=1e-7, ftol=1e-7, gtol=1e-7, max_nfev=self.max_nfev,
        )
        if np.linalg.norm(sol.fun) > 1e-4:
            raise RuntimeError(
                f"TRUE-BEMT rotor allocation did not converge: residual={sol.fun}, omega={sol.x}"
            )
        return np.asarray(sol.x, dtype=float)


@dataclass
class PhaseIResult:
    times: np.ndarray
    states: np.ndarray
    control_edges: np.ndarray
    controls: np.ndarray
    rotor_speeds: np.ndarray
    target_order: tuple[int, ...]
    waypoints: np.ndarray
    reference: PathReference
    reference_grid: dict[str, np.ndarray]


def generate_phase1_trajectory(
    dynamics: FlightDynamics,
    q0: np.ndarray,
    qe: np.ndarray,
    targets: np.ndarray,
    *,
    horizon: float,
    phase_cfg: dict,
    initial_state: np.ndarray | None = None,
    route_rank: int = 0,
    speed_scale: float = 1.0,
) -> PhaseIResult:
    """Generate a dynamically integrated initial trajectory via Phase-I tracking.

    The Phase-I feedback grid is a high-resolution seed (default 0.5 s), not
    the later P2 M=10/M=48 optimization parameterization.
    """
    q0 = np.asarray(q0, dtype=float).reshape(3)
    qe = np.asarray(qe, dtype=float).reshape(3)
    targets = np.asarray(targets, dtype=float)
    planner_mode = str(phase_cfg.get("planner_mode", "exact_target_finite_turn")).strip().lower()
    if planner_mode in {"legacy", "legacy_center_cubic", "center_cubic"}:
        ref, order, waypoints = build_path_reference(
            q0, qe, targets,
            spline_samples=int(phase_cfg["spline_parameter_samples"]),
            cruise_speed=float(phase_cfg["path_cruise_speed_m_s"]) * float(speed_scale),
            accel_ramp=float(phase_cfg["path_accel_ramp_s"]),
            horizon=float(horizon),
        )
    else:
        from .path_planner import build_adaptive_path_reference
        ref, order, waypoints = build_adaptive_path_reference(
            q0, qe, targets, phase_cfg=phase_cfg, horizon=float(horizon),
            route_rank=int(route_rank), speed_scale=float(speed_scale),
        )

    ref_dt = float(phase_cfg["reference_grid_dt_s"])
    ref_times = np.arange(0.0, horizon + 0.5 * ref_dt, ref_dt)
    ref_arrays = _reference_attitude_arrays(ref, dynamics, ref_times, ref_dt)
    allocator = RotorAllocator(
        dynamics,
        scan_points=int(phase_cfg["rotor_allocation_scan_points"]),
        max_nfev=int(phase_cfg["rotor_allocation_max_nfev"]),
    )

    control_dt = float(phase_cfg["controller_dt_s"])
    control_edges = np.arange(0.0, horizon + 0.5 * control_dt, control_dt)
    if abs(control_edges[-1] - horizon) > 1e-8:
        control_edges = np.r_[control_edges, horizon]
    controls = np.zeros((len(control_edges) - 1, 4))
    rotor_speeds = np.zeros((len(control_edges) - 1, 4))
    x = hover_initial_state(q0) if initial_state is None else np.asarray(initial_state,dtype=float).reshape(13).copy()
    times = [0.0]
    states = [x.copy()]
    previous_omega = None
    p = dynamics.p

    kp_pos = float(phase_cfg["kp_position"])
    kd_vel = float(phase_cfg["kd_velocity"])
    kp_att = float(phase_cfg["kp_attitude"])
    kd_att = float(phase_cfg["kd_attitude"])
    kp_yaw = float(phase_cfg["kp_yaw"])
    kd_yaw = float(phase_cfg["kd_yaw"])
    max_step = float(phase_cfg["integrator_max_step_s"])
    rtol = float(phase_cfg["integrator_rtol"])
    atol = float(phase_cfg["integrator_atol"])

    # Phase-I guards keep the seed controller inside the normal TRUE-BEMT
    # operating region.  They do not change any physical hard constraint.
    max_feedback_accel = float(phase_cfg.get("max_feedback_accel_m_s2", 2.5))
    horizontal_speed_cap = float(phase_cfg.get("phase1_horizontal_speed_cap_m_s", 0.0))
    axial_soft_limit = float(phase_cfg.get("axial_speed_soft_limit_m_s", 5.5))
    axial_brake_gain = float(phase_cfg.get("axial_speed_brake_gain_s_inv", 1.2))
    tilt_limit_fraction = float(phase_cfg.get("tilt_command_limit_fraction", phase_cfg.get("desired_attitude_limit_fraction", 0.70)))
    tilt_limit_fraction = float(np.clip(tilt_limit_fraction, 0.10, 0.95))

    # V9 target-capture controller.  The geometric path still passes every target
    # exactly, but the TRUE-BEMT vehicle is not assumed to have zero tracking lag.
    # A virtual reference clock is therefore gated at each target knot: when the
    # reference reaches the target, it briefly holds that exact point until the
    # actual horizontal trajectory has entered a strict capture radius.  These
    # holds are Phase-I-only and never become P2 constraints.
    planner_meta = getattr(ref, "planner_metadata", {})
    target_ref_times = [float(v) for v in planner_meta.get("target_reference_times_s", [])]
    ordered_targets = np.asarray(targets[list(order)], dtype=float).copy() if len(order) else np.empty((0, 3))
    if len(ordered_targets):
        ordered_targets[:, 2] = float(q0[2])
    target_capture_enabled = bool(phase_cfg.get("target_capture_enabled", False)) and len(target_ref_times) == len(ordered_targets)
    target_capture_prearm = max(0.0, float(phase_cfg.get("target_capture_prearm_s", 0.50)))
    target_capture_activation_radius = max(0.5, float(phase_cfg.get("target_capture_activation_radius_m", 30.0)))
    target_capture_radius = max(0.05, float(phase_cfg.get("target_capture_radius_m", 2.5)))
    target_capture_timeout = max(control_dt, float(phase_cfg.get("target_capture_timeout_s", 4.5)))
    target_capture_los_speed = max(0.2, float(phase_cfg.get("target_capture_los_speed_m_s", 2.5)))
    # V10: exact-target capture uses a position->velocity cascade instead of
    # constant-speed LOS fly-through. The desired speed decreases near target.
    target_capture_pos_gain = max(0.05, float(phase_cfg.get("target_capture_position_gain_s_inv", 0.55)))
    target_capture_brake_accel = max(0.05, float(phase_cfg.get("target_capture_brake_accel_m_s2", 1.20)))
    target_capture_vertical_gain = max(0.0, float(phase_cfg.get("target_capture_vertical_gain_s_inv", 0.25)))
    target_capture_vertical_speed_cap = max(0.05, float(phase_cfg.get("target_capture_vertical_speed_max_m_s", 0.5)))
    target_capture_vel_gain = max(0.1, float(phase_cfg.get("target_capture_velocity_gain_s_inv", 2.0)))
    target_capture_release_advance = max(0.0, float(phase_cfg.get("target_capture_release_advance_s", control_dt)))
    next_capture = 0
    capture_active = False
    capture_hold_s = 0.0
    capture_holds = [0.0 for _ in range(len(ordered_targets))]
    capture_success = [False for _ in range(len(ordered_targets))]
    virtual_ref_time = 0.0

    # Reserve an explicit terminal capture window in wall-clock time.  This is
    # intentionally independent of the virtual clock, so a few short target holds
    # cannot steal the final settling interval from the endpoint controller.
    terminal_capture_window = max(0.0, float(phase_cfg.get("terminal_capture_window_s", 10.0)))
    terminal_capture_start = max(0.0, float(horizon) - terminal_capture_window)

    # V12: state for a single smooth terminal bridge.  When the ordinary
    # reference first reaches q_e (or the reserved terminal window begins),
    # build one quintic trajectory from the *actual* current state to
    # (q_e, v=0, a=0) at the mission horizon.  The bridge is then kept fixed;
    # it is not re-planned every control step, which avoids the endpoint
    # limit-cycle produced by repeated point-capture feedback.
    terminal_bridge_coeff = None
    terminal_bridge_t0 = None
    terminal_bridge_duration = None
    terminal_hover_t0 = None

    # V14: after the bridge brings the vehicle close enough to q_e, latch
    # permanently into velocity damping. Do not resume exact-position hover
    # feedback afterwards; that feedback caused the endpoint re-excitation in V13.
    terminal_velocity_latch_active = False
    terminal_velocity_latch_t0 = None
    terminal_velocity_latch_position = None
    terminal_velocity_latch_distance_m = None
    terminal_velocity_latch_speed_m_s = None
    terminal_velocity_latch_predicted_stop_distance_m = None
    terminal_velocity_latch_predicted_stop_position = None

    def _make_quintic_bridge(q_start, v_start, q_end, duration):
        T = max(float(duration), 1e-3)
        q_start = np.asarray(q_start, dtype=float)
        v_start = np.asarray(v_start, dtype=float)
        q_end = np.asarray(q_end, dtype=float)
        coeff = np.zeros((3, 6), dtype=float)
        coeff[:, 0] = q_start
        coeff[:, 1] = v_start
        # a(0)=0.  Solve for a3..a5 so q(T)=q_end, v(T)=0, a(T)=0.
        A = np.array([[T**3, T**4, T**5],
                      [3*T**2, 4*T**3, 5*T**4],
                      [6*T, 12*T**2, 20*T**3]], dtype=float)
        rhs = np.stack([q_end - q_start - v_start*T,
                        -v_start,
                        np.zeros(3, dtype=float)], axis=0)
        sol = np.linalg.solve(A, rhs)
        coeff[:, 3] = sol[0]
        coeff[:, 4] = sol[1]
        coeff[:, 5] = sol[2]
        return coeff

    def _eval_quintic_bridge(coeff, tau, duration):
        t = float(np.clip(tau, 0.0, duration))
        q = (coeff[:,0] + coeff[:,1]*t + coeff[:,2]*t**2 +
             coeff[:,3]*t**3 + coeff[:,4]*t**4 + coeff[:,5]*t**5)
        v = (coeff[:,1] + 2*coeff[:,2]*t + 3*coeff[:,3]*t**2 +
             4*coeff[:,4]*t**3 + 5*coeff[:,5]*t**4)
        a = (2*coeff[:,2] + 6*coeff[:,3]*t + 12*coeff[:,4]*t**2 +
             20*coeff[:,5]*t**3)
        return q, v, a

    for j, (ta, tb) in enumerate(zip(control_edges[:-1], control_edges[1:])):
        dt_ctrl = float(tb - ta)
        wall_mid = 0.5 * (ta + tb)
        force_terminal_capture = wall_mid >= terminal_capture_start - 1e-12

        if force_terminal_capture:
            # Wall-clock terminal capture has priority over any still-active target
            # gate.  If a target gate ever survives this long, strict target
            # validation will reject the seed rather than compromising the endpoint.
            capture_active = False
            t_ref = float(ref.total_time)
            qd = np.asarray(qe, dtype=float).copy()
            vd = np.zeros(3, dtype=float)
            ad = np.zeros(3, dtype=float)
            terminal_hold = True
            target_capture_now = False
        else:
            if target_capture_enabled and next_capture < len(target_ref_times):
                target_time = float(target_ref_times[next_capture])
                actual_target_distance = float(np.linalg.norm(x[:2] - ordered_targets[next_capture, :2]))
                time_gate = virtual_ref_time + 0.5 * dt_ctrl >= target_time - target_capture_prearm
                geometry_gate = actual_target_distance <= target_capture_activation_radius
                if capture_active or geometry_gate or time_gate:
                    capture_active = True
                    target_capture_now = True
                    # Keep the reference clock at its current progress when the
                    # *actual* vehicle reaches the activation zone.  On release we
                    # jump to just beyond the target knot, so early geometric
                    # capture does not create an artificial mission-time penalty.
                    t_ref = min(target_time, virtual_ref_time + 0.5 * dt_ctrl)
                    qd = ordered_targets[next_capture].copy()
                    vd = np.zeros(3, dtype=float)
                    ad = np.zeros(3, dtype=float)
                else:
                    target_capture_now = False
                    t_ref = min(float(ref.total_time), virtual_ref_time + 0.5 * dt_ctrl)
                    qd, vd, ad = ref(t_ref)
            else:
                target_capture_now = False
                t_ref = min(float(ref.total_time), virtual_ref_time + 0.5 * dt_ctrl)
                qd, vd, ad = ref(t_ref)
            terminal_hold = (not target_capture_now) and t_ref >= float(ref.total_time) - 1e-9

        terminal_mode = str(phase_cfg.get("terminal_hold_mode", "quintic_bridge")).strip().lower()
        bridge_mode = terminal_mode in {"quintic_bridge", "terminal_bridge", "smooth_bridge"}
        terminal_hover_now = False
        terminal_latch_now = False
        if terminal_hold and bridge_mode:
            if terminal_bridge_coeff is None:
                remaining = max(control_dt, float(horizon) - float(ta))
                bridge_T = _select_terminal_bridge_duration(
                    float(np.linalg.norm(np.asarray(qe, dtype=float) - x[:3])),
                    float(np.linalg.norm(x[3:6])),
                    remaining,
                    min_duration_s=float(phase_cfg.get("terminal_bridge_min_duration_s", 5.0)),
                    max_duration_s=float(phase_cfg.get("terminal_bridge_max_duration_s", 8.0)),
                    brake_accel_m_s2=float(phase_cfg.get("terminal_bridge_design_brake_accel_m_s2", 1.0)),
                    hover_reserve_s=float(phase_cfg.get("terminal_hover_reserve_s", 6.0)),
                    minimum_step_s=control_dt,
                )
                terminal_bridge_t0 = float(ta)
                terminal_bridge_duration = float(bridge_T)
                terminal_hover_t0 = float(ta) + float(bridge_T)
                terminal_bridge_coeff = _make_quintic_bridge(x[:3], x[3:6], qe, bridge_T)

            if bool(phase_cfg.get("terminal_velocity_latch_enabled", True)) and not terminal_velocity_latch_active:
                d_term_now = float(np.linalg.norm(np.asarray(qe, dtype=float) - x[:3]))
                v_term_now = float(np.linalg.norm(x[3:6]))
                remaining_now = max(0.0, float(horizon) - float(ta))
                predictive_enabled = bool(phase_cfg.get("terminal_predictive_stop_enabled", True))
                if predictive_enabled:
                    latch_ok, predicted_stop_distance, predicted_stop_position = _terminal_predictive_stop_eligible(
                        x[:3], x[3:6], qe, remaining_now,
                        braking_accel_m_s2=float(phase_cfg.get("terminal_predictive_stop_brake_accel_m_s2", 0.8)),
                        predicted_stop_radius_m=float(phase_cfg.get("terminal_predictive_stop_target_radius_m", 1.8)),
                        max_current_distance_m=float(phase_cfg.get("terminal_predictive_stop_max_current_distance_m", 5.0)),
                        max_speed_m_s=float(phase_cfg.get("terminal_predictive_stop_max_speed_m_s", 3.2)),
                        min_remaining_s=float(phase_cfg.get("terminal_predictive_stop_min_remaining_s", 5.0)),
                    )
                else:
                    latch_ok = _terminal_velocity_latch_eligible(
                        d_term_now, v_term_now, remaining_now,
                        activation_radius_m=float(phase_cfg.get("terminal_velocity_latch_radius_m", 1.2)),
                        max_capture_speed_m_s=float(phase_cfg.get("terminal_velocity_latch_max_speed_m_s", 2.8)),
                        min_remaining_s=float(phase_cfg.get("terminal_velocity_latch_min_remaining_s", 3.0)),
                    )
                    predicted_stop_distance = d_term_now
                    predicted_stop_position = np.asarray(x[:3], dtype=float).copy()
                if latch_ok:
                    terminal_velocity_latch_active = True
                    terminal_velocity_latch_t0 = float(ta)
                    terminal_velocity_latch_position = np.asarray(x[:3], dtype=float).copy()
                    terminal_velocity_latch_distance_m = d_term_now
                    terminal_velocity_latch_speed_m_s = v_term_now
                    terminal_velocity_latch_predicted_stop_distance_m = float(predicted_stop_distance)
                    terminal_velocity_latch_predicted_stop_position = np.asarray(predicted_stop_position, dtype=float).copy()

            terminal_latch_now = bool(terminal_velocity_latch_active)
            if terminal_latch_now:
                qd = np.asarray(terminal_velocity_latch_position, dtype=float).copy()
                vd = np.zeros(3, dtype=float)
                ad = np.zeros(3, dtype=float)
            else:
                tau_mid = wall_mid - float(terminal_bridge_t0)
                terminal_hover_now = tau_mid >= float(terminal_bridge_duration) - 1e-12
                if terminal_hover_now:
                    qd = np.asarray(qe, dtype=float).copy()
                    vd = np.zeros(3, dtype=float)
                    ad = np.zeros(3, dtype=float)
                else:
                    qd, vd, ad = _eval_quintic_bridge(
                        terminal_bridge_coeff, tau_mid, float(terminal_bridge_duration)
                    )

        interp = lambda key: float(np.interp(t_ref, ref_times, ref_arrays[key]))
        use_attitude_ff = bool(phase_cfg.get("use_reference_attitude_derivative_feedforward", False))
        if use_attitude_ff and not target_capture_now and not terminal_hold:
            phi_dot_ref = interp("phi_dot")
            theta_dot_ref = interp("theta_dot")
            phi_ddot_ref = interp("phi_ddot")
            theta_ddot_ref = interp("theta_ddot")
        else:
            phi_dot_ref = theta_dot_ref = phi_ddot_ref = theta_ddot_ref = 0.0

        velocity = x[3:6]
        if terminal_hold and bridge_mode:
            if terminal_latch_now:
                # V15: predictive-stop latch uses deliberately *gentle* velocity
                # damping.  V14's large k_v immediately saturated the acceleration
                # command, and attitude lag turned that bang-bang behavior into an
                # endpoint limit cycle.  Cap the latch acceleration separately so
                # the body attitude can follow the desired thrust direction.
                speed_now = float(np.linalg.norm(velocity))
                k_latch = max(0.05, float(phase_cfg.get("terminal_velocity_latch_gain_s_inv", 0.55)))
                latch_accel_max = max(0.05, float(phase_cfg.get("terminal_velocity_latch_accel_max_m_s2", 0.90)))
                a_cmd = np.zeros(3, dtype=float)
                if speed_now > 1e-9:
                    a_brake_mag = min(latch_accel_max, k_latch * speed_now)
                    a_cmd = -a_brake_mag * velocity / speed_now

                # A one-sided repair-ball guard only resists *outward* radial drift.
                # It does not chase q_e and therefore cannot re-excite the crossing
                # oscillation that V13/V14 exhibited.
                guard_radius = max(
                    float(phase_cfg.get("terminal_velocity_latch_radius_m", 1.2)),
                    float(phase_cfg.get("terminal_velocity_latch_guard_radius_m", 2.70)),
                )
                r_out = np.asarray(x[:3], dtype=float) - np.asarray(qe, dtype=float)
                d_guard = float(np.linalg.norm(r_out))
                if d_guard > guard_radius and d_guard > 1e-9:
                    n_out = r_out / d_guard
                    outward_speed = max(0.0, float(np.dot(velocity, n_out)))
                    guard_kd = max(0.0, float(phase_cfg.get("terminal_velocity_latch_guard_kd_s_inv", 0.80)))
                    guard_kp = max(0.0, float(phase_cfg.get("terminal_velocity_latch_guard_kp_s2", 0.08)))
                    a_guard_max = max(0.0, float(phase_cfg.get("terminal_velocity_latch_guard_accel_max_m_s2", 0.30)))
                    a_guard_mag = min(
                        a_guard_max,
                        guard_kd * outward_speed + guard_kp * max(0.0, d_guard - guard_radius),
                    )
                    a_cmd -= a_guard_mag * n_out
            elif terminal_hover_now:
                # Fallback if the bridge never enters the latch ball.
                kp_hover = max(0.0, float(phase_cfg.get("terminal_hover_kp_s2", 0.08)))
                kd_hover = max(0.0, float(phase_cfg.get("terminal_hover_kd_s_inv", 2.2)))
                a_cmd = kp_hover * (np.asarray(qe, dtype=float) - x[:3]) - kd_hover * velocity
            else:
                # Track only the short fixed quintic bridge.
                kp_bridge = max(0.0, float(phase_cfg.get("terminal_bridge_kp_s2", kp_pos)))
                kd_bridge = max(0.0, float(phase_cfg.get("terminal_bridge_kd_s_inv", kd_vel)))
                a_cmd = ad + kp_bridge * (qd - x[:3]) + kd_bridge * (vd - velocity)
        elif terminal_hold and terminal_mode in {"cascaded_braking", "braking_cascade", "stop_envelope"}:
            # V10: regulate endpoint position and velocity together with a stopping-distance envelope.
            pos_err = qd - x[:3]
            dist_term = float(np.linalg.norm(pos_err))
            k_pos_term = max(0.01, float(phase_cfg.get("terminal_position_to_velocity_gain_s_inv", 0.40)))
            far_cap = max(0.05, float(phase_cfg.get("terminal_far_desired_speed_max_m_s", 1.0)))
            near_cap = max(0.01, float(phase_cfg.get("terminal_desired_speed_max_m_s", 0.20)))
            near_radius = max(0.05, float(phase_cfg.get("terminal_capture_near_radius_m", 1.5)))
            brake_accel = max(0.05, float(phase_cfg.get("terminal_brake_accel_m_s2", 1.0)))
            v_cap_stop = math.sqrt(max(0.0, 2.0 * brake_accel * dist_term))
            v_cap_zone = near_cap if dist_term <= near_radius else far_cap
            v_des_mag = min(k_pos_term * dist_term, v_cap_stop, v_cap_zone)
            v_des_term = np.zeros(3, dtype=float)
            if dist_term > 1e-9:
                v_des_term = v_des_mag * pos_err / dist_term
            k_vel_term = max(0.1, float(phase_cfg.get("terminal_velocity_gain_s_inv", 1.8)))
            a_cmd = k_vel_term * (v_des_term - velocity)
        elif terminal_hold and terminal_mode in {"velocity_kill_then_position", "velocity_kill", "brake_then_hold"}:
            # First dissipate translational velocity without chasing q_e.  Only
            # after the vehicle is already slow do we apply a weak, overdamped
            # position hold.  This prevents the repeated endpoint crossings seen
            # in V8/V9 intermediate builds while keeping the endpoint inside the
            # P2-repairable neighborhood.
            vmag_term = float(np.linalg.norm(velocity))
            vkill_threshold = max(0.01, float(phase_cfg.get("terminal_velocity_kill_threshold_m_s", 0.25)))
            if vmag_term > vkill_threshold:
                k_vkill = max(0.0, float(phase_cfg.get("terminal_velocity_kill_gain_s_inv", 1.6)))
                a_cmd = -k_vkill * velocity
            else:
                k_term_p = max(0.0, float(phase_cfg.get("terminal_low_speed_kp_s2", 0.08)))
                k_term_d = max(0.0, float(phase_cfg.get("terminal_low_speed_kd_s_inv", 0.9)))
                a_cmd = k_term_p * (qd - x[:3]) - k_term_d * velocity
        elif terminal_hold and terminal_mode in {"damped_pd", "direct_pd", "pd"}:
            k_term_p = max(0.0, float(phase_cfg.get("terminal_damped_kp_s2", 0.25)))
            k_term_d = max(0.0, float(phase_cfg.get("terminal_damped_kd_s_inv", 1.8)))
            a_cmd = k_term_p * (qd - x[:3]) - k_term_d * velocity
        elif terminal_hold and terminal_mode in {"cascaded", "cascaded_velocity", "velocity_cascade"}:
            pos_err = qd - x[:3]
            k_pos_to_vel = float(phase_cfg.get("terminal_position_to_velocity_gain_s_inv", 0.22))
            v_des_term = k_pos_to_vel * pos_err
            near_cap = max(0.01, float(phase_cfg.get("terminal_desired_speed_max_m_s", 0.35)))
            near_radius = max(0.0, float(phase_cfg.get("terminal_capture_near_radius_m", 3.0)))
            far_cap = max(near_cap, float(phase_cfg.get("terminal_far_desired_speed_max_m_s", 2.0)))
            v_des_max = near_cap if float(np.linalg.norm(pos_err)) <= near_radius else far_cap
            vdn = float(np.linalg.norm(v_des_term))
            if vdn > v_des_max:
                v_des_term *= v_des_max / max(vdn, 1e-12)
            k_vel_term = float(phase_cfg.get("terminal_velocity_gain_s_inv", 1.10))
            a_cmd = k_vel_term * (v_des_term - velocity)
        elif target_capture_now:
            # V10 exact-target capture: position->velocity cascade. Far away the
            # command is speed-capped; close to the target it decays with distance
            # and a stopping-distance envelope so the vehicle enters the capture ball.
            target_err = qd - x[:3]
            err_xy = np.asarray(target_err[:2], dtype=float)
            dxy = float(np.linalg.norm(err_xy))
            v_des_target = np.zeros(3, dtype=float)
            if dxy > 1e-9:
                v_cap_prop = target_capture_pos_gain * dxy
                v_cap_stop = math.sqrt(max(0.0, 2.0 * target_capture_brake_accel * dxy))
                vxy_mag = min(target_capture_los_speed, v_cap_prop, v_cap_stop)
                v_des_target[:2] = vxy_mag * err_xy / dxy
            vz_des = target_capture_vertical_gain * float(target_err[2])
            v_des_target[2] = float(np.clip(vz_des, -target_capture_vertical_speed_cap, target_capture_vertical_speed_cap))
            a_cmd = target_capture_vel_gain * (v_des_target - velocity)
        else:
            if terminal_hold:
                kp_pos_eff = kp_pos * float(phase_cfg.get("terminal_hold_kp_multiplier", 1.0))
                kd_vel_eff = kd_vel * float(phase_cfg.get("terminal_hold_kd_multiplier", 1.0))
            else:
                kp_pos_eff = kp_pos
                kd_vel_eff = kd_vel
            if horizontal_speed_cap > 0.0 and not terminal_hold:
                v_des_xy = vd[:2] + (kp_pos_eff / max(kd_vel_eff, 1e-6)) * (qd[:2] - x[:2])
                v_des_norm = float(np.linalg.norm(v_des_xy))
                if v_des_norm > horizontal_speed_cap:
                    v_des_xy = v_des_xy * (horizontal_speed_cap / v_des_norm)
                ad_xy = ad[:2]
                v_cur_xy = float(np.linalg.norm(velocity[:2]))
                if v_cur_xy > 0.95 * horizontal_speed_cap and float(np.dot(ad_xy, velocity[:2])) > 0.0:
                    ad_xy = ad_xy - (float(np.dot(ad_xy, velocity[:2])) / max(v_cur_xy**2, 1e-12)) * velocity[:2]
                a_cmd = np.empty(3, dtype=float)
                a_cmd[:2] = ad_xy + kd_vel_eff * (v_des_xy - velocity[:2])
                a_cmd[2] = ad[2] + kp_pos_eff * (qd[2] - x[2]) + kd_vel_eff * (vd[2] - velocity[2])
            else:
                a_cmd = ad + kp_pos_eff * (qd - x[:3]) + kd_vel_eff * (vd - velocity)

        # Bound the feedback/reference acceleration requested by the initializer.
        # This prevents a tracking transient from commanding an attitude/axial-flow
        # state that the paper's normal-domain TRUE-BEMT model cannot represent.
        a_norm = float(np.linalg.norm(a_cmd))
        if max_feedback_accel > 0.0 and a_norm > max_feedback_accel:
            a_cmd *= max_feedback_accel / max(a_norm, 1e-12)
        b3_now = body_thrust_axis(*x[6:9])
        v_axial_now = float(np.dot(velocity, b3_now))
        if axial_soft_limit > 0.0 and v_axial_now > axial_soft_limit:
            a_cmd -= axial_brake_gain * (v_axial_now - axial_soft_limit) * b3_now

        drag = np.array([
            np.sign(velocity[0]) * p.Crx * velocity[0]**2,
            np.sign(velocity[1]) * p.Cry * velocity[1]**2,
            np.sign(velocity[2]) * p.Crz * velocity[2]**2,
        ])
        force_vec = p.mass * a_cmd + drag + np.array([0.0, 0.0, p.mass * p.gravity])
        # Limit horizontal force to an interior tilt margin before computing total
        # thrust, so the force magnitude and desired attitude stay consistent.
        tilt_cmd_limit = max(0.05, min(p.phi_max, p.theta_max) * tilt_limit_fraction)
        fz_guard = max(float(force_vec[2]), 0.25 * p.mass * p.gravity)
        fh = float(np.linalg.norm(force_vec[:2]))
        fh_max = abs(fz_guard) * math.tan(tilt_cmd_limit)
        if fh > fh_max > 0.0:
            force_vec[:2] *= fh_max / fh
        force_norm = float(np.linalg.norm(force_vec))
        if force_norm <= 1e-10:
            raise RuntimeError("Phase-I generated a degenerate desired thrust vector")
        b3_des = force_vec / force_norm
        phi_des = float(np.arcsin(np.clip(-b3_des[1], -1.0, 1.0)))
        theta_des = float(np.arctan2(b3_des[0], b3_des[2]))
        # Keep the initializer comfortably inside the physical attitude box.  The
        # final TRUE-BEMT validation still uses the original hard limits; this is
        # only a seed-controller guard against sharp-turn overshoot.
        attitude_fraction = min(float(phase_cfg.get("desired_attitude_limit_fraction", 0.75)), tilt_limit_fraction)
        phi_seed_lim = max(0.05, min(p.phi_max, p.phi_max * attitude_fraction))
        theta_seed_lim = max(0.05, min(p.theta_max, p.theta_max * attitude_fraction))
        phi_des = float(np.clip(phi_des, -phi_seed_lim, phi_seed_lim))
        theta_des = float(np.clip(theta_des, -theta_seed_lim, theta_seed_lim))

        phi_ddot_cmd = (
            phi_ddot_ref + kp_att * (phi_des - x[6]) + kd_att * (phi_dot_ref - x[9])
        )
        theta_ddot_cmd = (
            theta_ddot_ref + kp_att * (theta_des - x[7]) + kd_att * (theta_dot_ref - x[10])
        )
        psi_ddot_cmd = -kp_yaw * x[8] - kd_yaw * x[11]

        # Soft safety barrier for the *initializer controller*.  It does not change
        # the physical hard bounds; it adds restoring angular acceleration before
        # the actual Euler angles reach them, reducing zero-order-hold overshoot.
        guard_fraction = float(phase_cfg.get("attitude_guard_fraction", 0.70))
        guard_kp = float(phase_cfg.get("attitude_guard_kp", 8.0))
        guard_kd = float(phase_cfg.get("attitude_guard_kd", 3.0))
        phi_guard = guard_fraction * p.phi_max
        theta_guard = guard_fraction * p.theta_max
        if abs(x[6]) > phi_guard:
            phi_ddot_cmd += guard_kp * (np.sign(x[6]) * phi_guard - x[6]) - guard_kd * x[9]
        if abs(x[7]) > theta_guard:
            theta_ddot_cmd += guard_kp * (np.sign(x[7]) * theta_guard - x[7]) - guard_kd * x[10]
        ang_acc_max = float(phase_cfg.get("angular_accel_cmd_max_rad_s2", phase_cfg.get("max_attitude_accel_rad_s2", 1.5)))
        phi_ddot_cmd = float(np.clip(phi_ddot_cmd, -ang_acc_max, ang_acc_max))
        theta_ddot_cmd = float(np.clip(theta_ddot_cmd, -ang_acc_max, ang_acc_max))
        psi_ddot_cmd = float(np.clip(psi_ddot_cmd, -ang_acc_max, ang_acc_max))
        v_axial = float(np.dot(velocity, body_thrust_axis(*x[6:9])))
        try:
            omega = allocator.allocate(
                force_norm, v_axial, x[9], x[10], x[11],
                phi_ddot_cmd, theta_ddot_cmd, psi_ddot_cmd,
                previous_guess=previous_omega,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Phase-I rotor allocation failed at t={t_ref:.3f}s; "
                f"q={x[:3].tolist()}, v={x[3:6].tolist()}, attitude={x[6:9].tolist()}, "
                f"v_axial={v_axial:.6g}, force_norm={force_norm:.6g}: {exc}"
            ) from exc
        u = rotor_speeds_to_control(omega)
        controls[j] = u
        rotor_speeds[j] = omega
        previous_omega = omega.copy()

        # TRUE-BEMT continuous integration under this interval's held control.
        inner = np.arange(ta + min(0.25, tb - ta), tb - 1e-12, min(0.25, tb - ta))
        t_eval = np.r_[inner, tb]
        def rhs_checked(t, y):
            try:
                return dynamics.rhs(t, y, u)
            except Exception as exc:
                yy = np.asarray(y, dtype=float)
                va = dynamics.axial_speed(yy)
                raise RuntimeError(
                    "Phase-I TRUE-BEMT model-domain failure at "
                    f"t={float(t):.6f}s, q={yy[:3].tolist()}, v={yy[3:6].tolist()}, "
                    f"att={yy[6:9].tolist()}, v_axial={va:.6g} m/s, "
                    f"omega={omega.tolist()}: {exc}"
                ) from exc
        try:
            sol = solve_ivp(
                rhs_checked, (float(ta), float(tb)), x,
                method="DOP853", t_eval=t_eval, max_step=max_step, rtol=rtol, atol=atol,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Phase-I TRUE-BEMT integration raised at interval [{ta:.3f},{tb:.3f}]s; "
                f"state_start={x.tolist()}, control={u.tolist()}: {exc}"
            ) from exc
        if not sol.success:
            raise RuntimeError(f"Phase-I TRUE-BEMT integration failed at t={ta:.3f}: {sol.message}")
        times.extend(sol.t.tolist())
        states.extend(sol.y.T.tolist())
        x = sol.y[:, -1].copy()

        # Advance or gate the virtual path clock only after seeing the actual
        # TRUE-BEMT state reached under this held control.
        if force_terminal_capture:
            virtual_ref_time = float(ref.total_time)
        elif target_capture_now and next_capture < len(ordered_targets):
            capture_hold_s += dt_ctrl
            capture_holds[next_capture] += dt_ctrl
            dxy_capture = float(np.linalg.norm(x[:2] - ordered_targets[next_capture, :2]))
            # Release as soon as the strict inner capture radius is reached.  A
            # timeout prevents an impossible local capture from consuming the
            # whole mission; the later exact-target hard check remains authoritative.
            if dxy_capture <= target_capture_radius or capture_hold_s >= target_capture_timeout - 1e-12:
                capture_success[next_capture] = bool(dxy_capture <= target_capture_radius)
                target_time = float(target_ref_times[next_capture])
                next_capture += 1
                capture_active = False
                capture_hold_s = 0.0
                virtual_ref_time = min(float(ref.total_time), target_time + target_capture_release_advance)
            else:
                virtual_ref_time = float(target_ref_times[next_capture])
        else:
            virtual_ref_time = min(float(ref.total_time), virtual_ref_time + dt_ctrl)

    if hasattr(ref, "planner_metadata"):
        ref.planner_metadata["target_capture_controller_enabled"] = bool(target_capture_enabled)
        ref.planner_metadata["target_capture_activation_radius_m"] = float(target_capture_activation_radius)
        ref.planner_metadata["target_capture_radius_m"] = float(target_capture_radius)
        ref.planner_metadata["target_capture_timeout_s"] = float(target_capture_timeout)
        ref.planner_metadata["target_capture_los_speed_m_s"] = float(target_capture_los_speed)
        ref.planner_metadata["target_capture_position_gain_s_inv"] = float(target_capture_pos_gain)
        ref.planner_metadata["target_capture_brake_accel_m_s2"] = float(target_capture_brake_accel)
        ref.planner_metadata["target_capture_vertical_gain_s_inv"] = float(target_capture_vertical_gain)
        ref.planner_metadata["target_capture_vertical_speed_max_m_s"] = float(target_capture_vertical_speed_cap)
        ref.planner_metadata["target_capture_velocity_gain_s_inv"] = float(target_capture_vel_gain)
        ref.planner_metadata["target_capture_hold_durations_s"] = [float(v) for v in capture_holds]
        ref.planner_metadata["target_capture_success_by_visit_order"] = [bool(v) for v in capture_success]
        ref.planner_metadata["terminal_capture_window_s"] = float(terminal_capture_window)
        ref.planner_metadata["terminal_capture_start_s"] = float(terminal_capture_start)
        ref.planner_metadata["terminal_hold_mode"] = str(phase_cfg.get("terminal_hold_mode", "quintic_bridge"))
        ref.planner_metadata["terminal_bridge_used"] = bool(terminal_bridge_coeff is not None)
        ref.planner_metadata["terminal_bridge_start_s"] = None if terminal_bridge_t0 is None else float(terminal_bridge_t0)
        ref.planner_metadata["terminal_bridge_duration_s"] = None if terminal_bridge_duration is None else float(terminal_bridge_duration)
        ref.planner_metadata["terminal_bridge_max_duration_s"] = float(phase_cfg.get("terminal_bridge_max_duration_s", 8.0))
        ref.planner_metadata["terminal_hover_reserve_s"] = float(phase_cfg.get("terminal_hover_reserve_s", 6.0))
        ref.planner_metadata["terminal_hover_start_s"] = None if terminal_hover_t0 is None else float(terminal_hover_t0)
        ref.planner_metadata["terminal_hover_planned_duration_s"] = (
            None if terminal_hover_t0 is None else max(0.0, float(horizon) - float(terminal_hover_t0))
        )
        ref.planner_metadata["terminal_velocity_latch_enabled"] = bool(
            phase_cfg.get("terminal_velocity_latch_enabled", True)
        )
        ref.planner_metadata["terminal_velocity_latch_active"] = bool(terminal_velocity_latch_active)
        ref.planner_metadata["terminal_velocity_latch_time_s"] = (
            None if terminal_velocity_latch_t0 is None else float(terminal_velocity_latch_t0)
        )
        ref.planner_metadata["terminal_velocity_latch_position_m"] = (
            None if terminal_velocity_latch_position is None
            else [float(v) for v in terminal_velocity_latch_position]
        )
        ref.planner_metadata["terminal_velocity_latch_distance_m"] = (
            None if terminal_velocity_latch_distance_m is None else float(terminal_velocity_latch_distance_m)
        )
        ref.planner_metadata["terminal_velocity_latch_speed_m_s"] = (
            None if terminal_velocity_latch_speed_m_s is None else float(terminal_velocity_latch_speed_m_s)
        )
        ref.planner_metadata["terminal_predictive_stop_enabled"] = bool(
            phase_cfg.get("terminal_predictive_stop_enabled", True)
        )
        ref.planner_metadata["terminal_velocity_latch_predicted_stop_distance_m"] = (
            None if terminal_velocity_latch_predicted_stop_distance_m is None
            else float(terminal_velocity_latch_predicted_stop_distance_m)
        )
        ref.planner_metadata["terminal_velocity_latch_predicted_stop_position_m"] = (
            None if terminal_velocity_latch_predicted_stop_position is None
            else [float(v) for v in terminal_velocity_latch_predicted_stop_position]
        )
        ref.planner_metadata["terminal_predictive_stop_brake_accel_m_s2"] = float(
            phase_cfg.get("terminal_predictive_stop_brake_accel_m_s2", 0.8)
        )
        ref.planner_metadata["terminal_predictive_stop_target_radius_m"] = float(
            phase_cfg.get("terminal_predictive_stop_target_radius_m", 1.8)
        )
        ref.planner_metadata["terminal_velocity_latch_radius_m"] = float(
            phase_cfg.get("terminal_velocity_latch_radius_m", 1.2)
        )
        ref.planner_metadata["terminal_velocity_latch_guard_radius_m"] = float(
            phase_cfg.get("terminal_velocity_latch_guard_radius_m", 2.4)
        )

    return PhaseIResult(
        times=np.asarray(times), states=np.asarray(states),
        control_edges=control_edges, controls=controls, rotor_speeds=rotor_speeds,
        target_order=order, waypoints=waypoints, reference=ref,
        reference_grid=ref_arrays,
    )
