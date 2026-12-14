from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
import math
from typing import Iterable

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, CubicHermiteSpline


@dataclass
class RouteCandidate:
    order: tuple[int, ...]
    pass_points: np.ndarray
    waypoints: np.ndarray
    polyline_length_m: float
    turn_angles_rad: np.ndarray
    score: float


def _s7(tau: float | np.ndarray):
    return 35.0 * tau**4 - 84.0 * tau**5 + 70.0 * tau**6 - 20.0 * tau**7


def _ds7(tau: float | np.ndarray):
    return 140.0 * tau**3 - 420.0 * tau**4 + 420.0 * tau**5 - 140.0 * tau**6


def _int_s7(tau: float | np.ndarray):
    return 7.0 * tau**5 - 14.0 * tau**6 + 10.0 * tau**7 - 2.5 * tau**8


@dataclass
class AdaptivePathReference:
    """Arc-length path with a monotone, curvature-aware time law."""

    spline: CubicSpline
    length: float
    total_time: float
    accel_ramp: float
    cruise_speed: float
    time_grid: np.ndarray
    s_grid: np.ndarray
    speed_grid: np.ndarray
    curvature_grid: np.ndarray
    speed_mode: str = "global_s7"
    planner_metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time_grid = np.asarray(self.time_grid, dtype=float)
        self.s_grid = np.asarray(self.s_grid, dtype=float)
        self.speed_grid = np.asarray(self.speed_grid, dtype=float)
        self.curvature_grid = np.asarray(self.curvature_grid, dtype=float)
        if self.speed_mode == "local_profile":
            # Use the speed envelope itself as Hermite slope data.  This keeps s(t)
            # C1, enforces zero endpoint speed, and avoids the large start-up
            # acceleration artifact produced by a plain monotone PCHIP time law.
            self._s_of_t = CubicHermiteSpline(self.time_grid, self.s_grid, self.speed_grid, extrapolate=False)
            self._sd_of_t = self._s_of_t.derivative(1)
            self._sdd_of_t = self._s_of_t.derivative(2)

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = float(t)
        if self.speed_mode == "global_s7":
            Tacc = float(self.accel_ramp)
            vmax = float(self.cruise_speed)
            L = float(self.length)
            Tmove = float(self.total_time)
            d_acc = 0.5 * vmax * Tacc
            d_cruise = max(0.0, L - 2.0 * d_acc)
            t_cruise = d_cruise / max(vmax, 1e-9)
            if t <= 0.0:
                s, sd, sdd = 0.0, 0.0, 0.0
            elif t <= Tacc:
                tau = np.clip(t / Tacc, 0.0, 1.0)
                s = vmax * Tacc * _int_s7(tau)
                sd = vmax * _s7(tau)
                sdd = vmax / Tacc * _ds7(tau)
            elif t <= Tacc + t_cruise:
                s = d_acc + vmax * (t - Tacc)
                sd, sdd = vmax, 0.0
            elif t <= Tmove:
                tau = np.clip((t - (Tacc + t_cruise)) / Tacc, 0.0, 1.0)
                s = d_acc + d_cruise + vmax * Tacc * (tau - _int_s7(tau))
                sd = vmax * (1.0 - _s7(tau))
                sdd = -vmax / Tacc * _ds7(tau)
            else:
                s, sd, sdd = L, 0.0, 0.0
            s = float(np.clip(s, 0.0, L))
        else:
            if t <= 0.0:
                s = 0.0
                sd = 0.0
                sdd = float(self._sdd_of_t(0.0)) if len(self.time_grid) > 2 else 0.0
            elif t >= self.total_time:
                s, sd, sdd = self.length, 0.0, 0.0
            else:
                s = float(self._s_of_t(t))
                sd = max(0.0, float(self._sd_of_t(t)))
                sdd = float(self._sdd_of_t(t))
        q = np.asarray(self.spline(s), dtype=float)
        qs = np.asarray(self.spline(s, 1), dtype=float)
        qss = np.asarray(self.spline(s, 2), dtype=float)
        v = qs * sd
        a = qss * sd**2 + qs * sdd
        return q, v, a


def _closest_point_on_segment_2d(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    p = np.asarray(point[:2], dtype=float)
    aa = np.asarray(a[:2], dtype=float)
    bb = np.asarray(b[:2], dtype=float)
    d = bb - aa
    den = float(d @ d)
    if den <= 1e-12:
        return aa.copy()
    u = float(np.clip(((p - aa) @ d) / den, 0.0, 1.0))
    return aa + u * d


def _pass_point_toward_chord(center: np.ndarray, prev: np.ndarray, nxt: np.ndarray,
                             radius: float, altitude: float) -> np.ndarray:
    center = np.asarray(center, dtype=float)
    closest = _closest_point_on_segment_2d(center, prev, nxt)
    delta = closest - center[:2]
    dist = float(np.linalg.norm(delta))
    if dist <= radius or dist <= 1e-12:
        xy = closest
    else:
        xy = center[:2] + radius * delta / dist
    return np.array([float(xy[0]), float(xy[1]), float(altitude)], dtype=float)


def _refine_pass_points(q0: np.ndarray, qe: np.ndarray, targets: np.ndarray,
                        order: tuple[int, ...], *, pass_altitude: float,
                        radius: float, iterations: int) -> np.ndarray:
    targets = np.asarray(targets, dtype=float)
    points = targets[list(order)].copy()
    points[:, 2] = pass_altitude
    if radius <= 1e-9:
        return points
    for _ in range(max(1, int(iterations))):
        for j, idx in enumerate(order):
            prev = q0 if j == 0 else points[j - 1]
            nxt = qe if j == len(order) - 1 else points[j + 1]
            points[j] = _pass_point_toward_chord(targets[idx], prev, nxt, radius, pass_altitude)
    return points


def _turn_angles(waypoints: np.ndarray) -> np.ndarray:
    pts = np.asarray(waypoints, dtype=float)
    out: list[float] = []
    for i in range(1, len(pts) - 1):
        vin = pts[i] - pts[i - 1]
        vout = pts[i + 1] - pts[i]
        ni = float(np.linalg.norm(vin))
        no = float(np.linalg.norm(vout))
        if ni <= 1e-9 or no <= 1e-9:
            out.append(math.pi)
            continue
        c = float(np.clip((vin @ vout) / (ni * no), -1.0, 1.0))
        out.append(float(math.acos(c)))
    return np.asarray(out, dtype=float)


def _route_length(waypoints: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(np.asarray(waypoints, dtype=float), axis=0), axis=1)))


def _nearest_neighbor_order(q0: np.ndarray, qe: np.ndarray, targets: np.ndarray) -> tuple[int, ...]:
    remaining = set(range(len(targets)))
    order: list[int] = []
    cur = np.asarray(q0, dtype=float)
    while remaining:
        nxt = min(remaining, key=lambda i: (float(np.linalg.norm(np.asarray(targets[i]) - cur)), i))
        order.append(nxt)
        remaining.remove(nxt)
        cur = np.asarray(targets[nxt], dtype=float)
    return tuple(order)


def _two_opt(order: tuple[int, ...], q0: np.ndarray, qe: np.ndarray, targets: np.ndarray) -> tuple[int, ...]:
    route = list(order)
    def length(ord_: Iterable[int]) -> float:
        pts = np.vstack([q0, np.asarray(targets)[list(ord_)], qe])
        return _route_length(pts)
    improved = True
    while improved:
        improved = False
        base = length(route)
        for i in range(len(route) - 1):
            for j in range(i + 2, len(route) + 1):
                cand = route[:i] + list(reversed(route[i:j])) + route[j:]
                val = length(cand)
                if val < base - 1e-9:
                    route, base, improved = cand, val, True
    return tuple(route)


def enumerate_route_candidates(q0: np.ndarray, qe: np.ndarray, targets: np.ndarray, *,
                               pass_altitude: float, pass_radius_m: float,
                               pass_point_refine_iterations: int,
                               turn_penalty_weight_m_per_rad2: float,
                               candidate_count: int) -> list[RouteCandidate]:
    q0 = np.asarray(q0, dtype=float).reshape(3)
    qe = np.asarray(qe, dtype=float).reshape(3)
    targets = np.asarray(targets, dtype=float)
    K = len(targets)
    if K <= 8:
        orders: Iterable[tuple[int, ...]] = permutations(range(K))
    else:
        base = _two_opt(_nearest_neighbor_order(q0, qe, targets), q0, qe, targets)
        variants = {base, tuple(reversed(base))}
        # Deterministic local swaps provide a small route shortlist without factorial growth.
        for i in range(min(K - 1, max(2, candidate_count * 2))):
            cand = list(base)
            cand[i], cand[i + 1] = cand[i + 1], cand[i]
            variants.add(tuple(cand))
        orders = sorted(variants)

    candidates: list[RouteCandidate] = []
    for order in orders:
        pass_points = _refine_pass_points(
            q0, qe, targets, tuple(order), pass_altitude=pass_altitude,
            radius=float(pass_radius_m), iterations=int(pass_point_refine_iterations),
        )
        waypoints = np.vstack([q0, pass_points, qe])
        length = _route_length(waypoints)
        angles = _turn_angles(waypoints)
        score = length + float(turn_penalty_weight_m_per_rad2) * float(np.sum(angles**2))
        candidates.append(RouteCandidate(tuple(order), pass_points, waypoints, length, angles, score))

    candidates.sort(key=lambda c: (c.score, c.polyline_length_m, c.order))
    return candidates[: max(1, int(candidate_count))]

def enumerate_exact_route_candidates(q0: np.ndarray, qe: np.ndarray, targets: np.ndarray, *,
                                     pass_altitude: float,
                                     turn_penalty_weight_m_per_rad2: float,
                                     candidate_count: int) -> list[RouteCandidate]:
    """Enumerate target orders while forcing every target to be visited exactly.

    The target coordinates themselves are mandatory waypoints.  Auxiliary turning
    points are added later only to shape the initial reference between mandatory
    waypoints; they are never sensing targets and never become P2 constraints.
    """
    q0 = np.asarray(q0, dtype=float).reshape(3)
    qe = np.asarray(qe, dtype=float).reshape(3)
    targets = np.asarray(targets, dtype=float)
    K = len(targets)
    if K <= 8:
        orders: Iterable[tuple[int, ...]] = permutations(range(K))
    else:
        base = _two_opt(_nearest_neighbor_order(q0, qe, targets), q0, qe, targets)
        variants = {base, tuple(reversed(base))}
        for i in range(min(K - 1, max(2, candidate_count * 2))):
            cand = list(base)
            cand[i], cand[i + 1] = cand[i + 1], cand[i]
            variants.add(tuple(cand))
        orders = sorted(variants)

    out: list[RouteCandidate] = []
    for order in orders:
        exact_targets = targets[list(order)].copy()
        exact_targets[:, 2] = float(pass_altitude)
        mandatory = np.vstack([q0, exact_targets, qe])
        length = _route_length(mandatory)
        turns = _turn_angles(mandatory)
        score = length + float(turn_penalty_weight_m_per_rad2) * float(np.sum(turns**2))
        out.append(RouteCandidate(tuple(order), exact_targets, mandatory, length, turns, score))
    out.sort(key=lambda c: (c.score, c.polyline_length_m, c.order))
    return out[: max(1, int(candidate_count))]


def _unit_vector(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        raise ValueError('Degenerate direction in Phase-I exact-target route')
    return v / n


def _mandatory_tangent_directions(points: np.ndarray, bisector_weight: float) -> np.ndarray:
    """Smooth tangent directions through mandatory target points.

    Interior target tangents use a weighted incoming/outgoing bisector.  This keeps
    the reference C1 through the target while distributing a large heading change
    over the neighboring inter-target legs instead of concentrating it at one point.
    """
    pts = np.asarray(points, dtype=float)
    dirs = np.zeros_like(pts)
    dirs[0] = _unit_vector(pts[1] - pts[0])
    dirs[-1] = _unit_vector(pts[-1] - pts[-2])
    w = float(np.clip(bisector_weight, 0.05, 0.95))
    for i in range(1, len(pts) - 1):
        din = _unit_vector(pts[i] - pts[i - 1])
        dout = _unit_vector(pts[i + 1] - pts[i])
        blend = (1.0 - w) * din + w * dout
        if float(np.linalg.norm(blend)) <= 1e-8:
            # Nearly a reversal: bias toward the outgoing leg.  The route scorer
            # strongly penalizes such orders, so this is only a deterministic fallback.
            blend = dout
        dirs[i] = _unit_vector(blend)
    return dirs


def _hermite_segment(a: np.ndarray, b: np.ndarray, ta: np.ndarray, tb: np.ndarray,
                     tangent_fraction: float, tangent_distance_max_m: float,
                     n_intervals: int) -> np.ndarray:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    L = float(np.linalg.norm(b - a))
    if L <= 1e-9:
        raise ValueError('Degenerate mandatory leg in Phase-I exact-target route')
    mag = min(max(0.0, float(tangent_fraction)) * L, max(0.0, float(tangent_distance_max_m)))
    m0 = np.asarray(ta, dtype=float) * mag
    m1 = np.asarray(tb, dtype=float) * mag
    u = np.linspace(0.0, 1.0, max(1, int(n_intervals)) + 1)
    u2, u3 = u*u, u*u*u
    h00 = 2*u3 - 3*u2 + 1
    h10 = u3 - 2*u2 + u
    h01 = -2*u3 + 3*u2
    h11 = u3 - u2
    return (h00[:, None] * a + h10[:, None] * m0 +
            h01[:, None] * b + h11[:, None] * m1)


def _polyline_heading_steps(points: np.ndarray) -> np.ndarray:
    """Absolute wrapped heading increments of a 2-D polyline."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return np.zeros(0, dtype=float)
    d = np.diff(pts[:, :2], axis=0)
    keep = np.linalg.norm(d, axis=1) > 1e-9
    d = d[keep]
    if len(d) < 2:
        return np.zeros(0, dtype=float)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return np.abs(np.diff(h))


def _sample_points_at_arc_fractions(curve: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    curve = np.asarray(curve, dtype=float)
    if len(curve) < 2:
        return np.repeat(curve[:1], len(fractions), axis=0)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    if s[-1] <= 1e-12:
        return np.repeat(curve[:1], len(fractions), axis=0)
    out = []
    for frac in np.asarray(fractions, dtype=float):
        target = float(np.clip(frac, 0.0, 1.0)) * float(s[-1])
        j = int(np.searchsorted(s, target, side='right') - 1)
        j = max(0, min(j, len(curve) - 2))
        den = max(float(s[j + 1] - s[j]), 1e-12)
        u = float((target - s[j]) / den)
        out.append(curve[j] * (1.0 - u) + curve[j + 1] * u)
    return np.asarray(out, dtype=float)


def _exact_target_multiturn_samples(mandatory_waypoints: np.ndarray, *,
                                    auxiliary_spacing_m: float,
                                    max_heading_step_rad: float,
                                    tangent_fraction: float,
                                    tangent_distance_max_m: float,
                                    tangent_bisector_weight: float,
                                    max_points_per_leg: int,
                                    interpolation_samples_per_leg: int = 81,
                                    monotone_altitude_profile: bool = False) -> tuple[np.ndarray, dict]:
    """Exact-target C1 path with *finite* geometric turning control points.

    V7 incorrectly counted dense interpolation samples as ``auxiliary turning
    points``.  In V8 the actual reference is still represented at sufficient
    numerical resolution for arc-length/curvature calculations, but auxiliary
    turn points are a separate sparse set of geometric control markers.  They
    are selected from the smooth Hermite leg only when the leg's accumulated
    heading change warrants them.  They remain initializer-only geometry and
    never become P2 waypoint constraints.
    """
    pts = np.asarray(mandatory_waypoints, dtype=float)
    if len(pts) < 2:
        raise ValueError('At least two mandatory waypoints are required')
    tangents = _mandatory_tangent_directions(pts, tangent_bisector_weight)
    min_spacing = max(5.0, float(auxiliary_spacing_m))
    max_controls = max(0, int(max_points_per_leg))
    max_step = max(0.05, float(max_heading_step_rad))
    interp_n = max(21, int(interpolation_samples_per_leg))
    if interp_n % 2 == 0:
        interp_n += 1

    dense_chunks: list[np.ndarray] = []
    sparse_aux_by_leg: list[list[list[float]]] = []
    control_counts: list[int] = []
    leg_heading_variation: list[float] = []
    leg_control_step_max: list[float] = []

    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        # Numerical representation of the single smooth C1 Hermite leg.  This is
        # not the auxiliary-control set and therefore does not consume/declare
        # hundreds of turning waypoints.
        seg = _hermite_segment(
            a, b, tangents[i], tangents[i + 1],
            tangent_fraction, tangent_distance_max_m, interp_n - 1,
        )
        if bool(monotone_altitude_profile):
            # V20 low-altitude initializer: keep the horizontal C1 Hermite geometry,
            # but make altitude on every mandatory leg monotone and endpoint-flat.
            # This prevents spline/Hermite overshoot below Hmin when the first leg
            # descends from q0 to the low cruise altitude or the final leg climbs
            # back to qe.  Middle target-to-target legs are exactly constant-altitude.
            uu = np.linspace(0.0, 1.0, len(seg))
            seg[:, 2] = float(a[2]) + (float(b[2]) - float(a[2])) * _s7(uu)
        if i:
            dense_chunks.append(seg[1:])
        else:
            dense_chunks.append(seg)

        # Accumulated *actual smooth-curve* heading variation, rather than the
        # angle between long sparse chords.  This is the quantity the auxiliary
        # turn controls are intended to divide into small pieces.
        dxy = np.diff(seg[:, :2], axis=0)
        edge_heading = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
        heading_inc = np.abs(np.diff(edge_heading)) if len(edge_heading) >= 2 else np.zeros(0)
        cum_heading = np.zeros(len(seg), dtype=float)
        if len(heading_inc):
            cum_heading[2:] = np.cumsum(heading_inc)
        total_heading = float(cum_heading[-1])
        leg_heading_variation.append(total_heading)
        L = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))

        # Keep only a finite number of true geometry-control markers.  Dense
        # interpolation samples remain an internal numerical representation and
        # are never reported as turning points.
        need_from_heading = max(0, int(math.ceil(total_heading / max_step)) - 1)
        max_from_spacing = max(0, int(math.floor(L / min_spacing)) - 1)
        n_aux = min(max_controls, max_from_spacing, need_from_heading)

        if n_aux > 0 and total_heading > 1e-10:
            desired = total_heading * (np.arange(1, n_aux + 1, dtype=float) / float(n_aux + 1))
            aux_rows = []
            for target_h in desired:
                j = int(np.searchsorted(cum_heading, target_h, side='left'))
                j = max(1, min(j, len(seg) - 1))
                h0, h1 = float(cum_heading[j - 1]), float(cum_heading[j])
                if h1 <= h0 + 1e-12:
                    alpha = 0.0
                else:
                    alpha = float(np.clip((target_h - h0) / (h1 - h0), 0.0, 1.0))
                aux_rows.append(seg[j - 1] * (1.0 - alpha) + seg[j] * alpha)
            aux = np.asarray(aux_rows, dtype=float)
            boundaries = np.r_[0.0, desired, total_heading]
            ctrl_max = float(np.max(np.diff(boundaries))) if len(boundaries) > 1 else 0.0
            sparse_aux_by_leg.append(aux.tolist())
        else:
            sparse_aux_by_leg.append([])
            ctrl_max = total_heading
        control_counts.append(int(n_aux))
        leg_control_step_max.append(float(ctrl_max))

    samples = np.vstack(dense_chunks)
    keep = np.r_[True, np.linalg.norm(np.diff(samples, axis=0), axis=1) > 1e-9]
    samples = samples[keep]

    exact_errors = [
        float(np.min(np.linalg.norm(samples - mandatory, axis=1)))
        for mandatory in pts[1:-1]
    ]
    sparse_aux = [p for leg in sparse_aux_by_leg for p in leg]
    global_ctrl_max = float(max(leg_control_step_max)) if leg_control_step_max else 0.0
    metadata = {
        'auxiliary_turn_point_count': int(len(sparse_aux)),
        'auxiliary_turn_points_m': sparse_aux,
        'auxiliary_turn_points_by_leg_m': sparse_aux_by_leg,
        'auxiliary_control_points_per_leg': control_counts,
        'maximum_auxiliary_heading_step_rad': global_ctrl_max,
        'configured_auxiliary_heading_step_rad': float(max_step),
        'auxiliary_heading_step_target_met': bool(global_ctrl_max <= max_step + 1e-9),
        'leg_heading_variation_rad': leg_heading_variation,
        'interpolation_samples_per_leg': int(interp_n),
        'dense_interpolation_sample_count': int(len(samples)),
        'exact_target_sample_errors_m': exact_errors,
        'tangent_fraction': float(tangent_fraction),
        'tangent_distance_max_m': float(tangent_distance_max_m),
        'minimum_auxiliary_control_spacing_m': float(min_spacing),
        'monotone_altitude_profile': bool(monotone_altitude_profile),
    }
    return samples, metadata


def _build_exact_target_multiturn_spline(mandatory_waypoints: np.ndarray, phase_cfg: dict) -> tuple[CubicSpline, float, np.ndarray, dict]:
    samples, aux_meta = _exact_target_multiturn_samples(
        mandatory_waypoints,
        auxiliary_spacing_m=float(phase_cfg.get('auxiliary_turn_point_spacing_m', 30.0)),
        max_heading_step_rad=float(phase_cfg.get('auxiliary_turn_max_heading_step_rad', 0.45)),
        tangent_fraction=float(phase_cfg.get('auxiliary_turn_tangent_fraction', 0.22)),
        tangent_distance_max_m=float(phase_cfg.get('auxiliary_turn_tangent_distance_max_m', 55.0)),
        tangent_bisector_weight=float(phase_cfg.get('auxiliary_turn_bisector_weight', 0.50)),
        max_points_per_leg=int(phase_cfg.get('auxiliary_turn_max_control_points_per_leg',
                                                    phase_cfg.get('auxiliary_turn_max_points_per_leg', 4))),
        interpolation_samples_per_leg=int(phase_cfg.get('auxiliary_turn_interpolation_samples_per_leg', 81)),
        monotone_altitude_profile=bool(phase_cfg.get('low_altitude_seed_enabled', False)),
    )
    s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))]
    if len(s_arc) < 4 or float(s_arc[-1]) <= 1e-6:
        raise ValueError('Phase-I exact-target multi-turn path is degenerate')
    spline = CubicSpline(s_arc, samples, axis=0, bc_type='natural')
    # Record the exact arc-length locations of the mandatory knots.  Every
    # mandatory target is explicitly present in ``samples`` as a Hermite-leg
    # endpoint, so these positions are not nearest-point approximations.  V9
    # uses them to gate the closed-loop reference clock at each target until
    # the TRUE-BEMT vehicle actually captures the target neighborhood.
    mandatory_arc = []
    mandatory_err = []
    for mandatory in np.asarray(mandatory_waypoints, dtype=float):
        dist = np.linalg.norm(samples - mandatory[None, :], axis=1)
        j = int(np.argmin(dist))
        mandatory_arc.append(float(s_arc[j]))
        mandatory_err.append(float(dist[j]))
    aux_meta['mandatory_arc_positions_m'] = mandatory_arc
    aux_meta['mandatory_arc_position_match_errors_m'] = mandatory_err
    aux_meta['target_arc_positions_m'] = mandatory_arc[1:-1]
    return spline, float(s_arc[-1]), samples, aux_meta


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    w = max(1, int(window))
    if w <= 1 or len(x) < 3:
        return x.copy()
    if w % 2 == 0:
        w += 1
    w = min(w, len(x) if len(x) % 2 == 1 else len(x) - 1)
    if w <= 1:
        return x.copy()
    pad = w // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")


def _sample_line(a: np.ndarray, b: np.ndarray, spacing_m: float) -> np.ndarray:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    L = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(L / max(float(spacing_m), 0.25))) + 1)
    u = np.linspace(0.0, 1.0, n)
    return a[None, :] * (1.0 - u[:, None]) + b[None, :] * u[:, None]


def _rounded_polyline_samples(waypoints: np.ndarray, *, fillet_distance_m: float,
                              fillet_fraction: float, spacing_m: float,
                              bezier_samples: int) -> np.ndarray:
    """Round each interior waypoint with a C1 quadratic Bezier fillet.

    The Bezier control point remains the route pass point, but the flown curve does
    not have to interpolate it.  This is deliberate: sensing only needs a usable
    neighborhood and the later SOCP service precheck remains authoritative.
    """
    pts = np.asarray(waypoints, dtype=float)
    if len(pts) <= 2:
        return _sample_line(pts[0], pts[-1], spacing_m)
    pieces: list[np.ndarray] = []
    cursor = pts[0].copy()
    for i in range(1, len(pts) - 1):
        prev, cur, nxt = pts[i - 1], pts[i], pts[i + 1]
        vin = cur - prev; vout = nxt - cur
        Lin = float(np.linalg.norm(vin)); Lout = float(np.linalg.norm(vout))
        if Lin <= 1e-8 or Lout <= 1e-8:
            continue
        uin = vin / Lin; uout = vout / Lout
        d = min(float(fillet_distance_m), float(fillet_fraction) * Lin, float(fillet_fraction) * Lout)
        d = max(0.0, d)
        entry = cur - d * uin
        exit_ = cur + d * uout
        line = _sample_line(cursor, entry, spacing_m)
        pieces.append(line if not pieces else line[1:])
        nb = max(6, int(bezier_samples))
        tau = np.linspace(0.0, 1.0, nb)
        bez = ((1.0 - tau)[:, None] ** 2) * entry + 2.0 * ((1.0 - tau) * tau)[:, None] * cur + (tau[:, None] ** 2) * exit_
        pieces.append(bez[1:])
        cursor = exit_
    line = _sample_line(cursor, pts[-1], spacing_m)
    pieces.append(line if not pieces else line[1:])
    q = np.vstack(pieces)
    # Remove numerical duplicates before arc-length interpolation.
    keep = np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-9]
    return q[keep]


def _build_arc_spline(waypoints: np.ndarray, spline_samples: int, *,
                      fillet_distance_m: float = 35.0,
                      fillet_fraction: float = 0.25,
                      path_sample_spacing_m: float = 1.0,
                      fillet_bezier_samples: int = 31) -> tuple[CubicSpline, float]:
    pts = np.asarray(waypoints, dtype=float)
    if np.any(np.linalg.norm(np.diff(pts, axis=0), axis=1) <= 1e-8):
        raise ValueError("Phase-I route contains duplicate/degenerate waypoints")
    q = _rounded_polyline_samples(
        pts, fillet_distance_m=float(fillet_distance_m), fillet_fraction=float(fillet_fraction),
        spacing_m=float(path_sample_spacing_m), bezier_samples=int(fillet_bezier_samples),
    )
    s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if len(s_arc) < 4 or s_arc[-1] <= 1e-6:
        raise ValueError("Phase-I arc-length path is degenerate")
    # The rounded polyline is already dense and C1 at the constructed fillets;
    # interpolating it on arc length only removes sampling granularity.
    spline = CubicSpline(s_arc, q, axis=0, bc_type="natural")
    return spline, float(s_arc[-1])

def _curvature_profile(spline: CubicSpline, length: float, samples: int, smooth_window: int) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, float(length), max(400, int(samples)))
    q1 = np.asarray(spline(s, 1), dtype=float)
    q2 = np.asarray(spline(s, 2), dtype=float)
    num = np.linalg.norm(np.cross(q1, q2), axis=1)
    den = np.maximum(np.linalg.norm(q1, axis=1) ** 3, 1e-9)
    kappa = num / den
    kappa = _moving_average(kappa, int(smooth_window))
    return s, np.maximum(kappa, 0.0)


def _speed_time_law(s: np.ndarray, curvature: np.ndarray, *, cruise_speed: float,
                    speed_scale: float, lateral_accel_max: float,
                    tangential_accel_max: float, min_internal_speed: float,
                    external_speed_limit: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(s, dtype=float)
    curvature = np.asarray(curvature, dtype=float)
    vmax = max(0.1, float(cruise_speed) * float(speed_scale))
    alat = max(0.1, float(lateral_accel_max))
    atan = max(0.05, float(tangential_accel_max))
    v_curve = np.sqrt(alat / np.maximum(curvature, 1e-9))
    vlim = np.minimum(vmax, v_curve)
    explicit_limit = np.zeros_like(vlim, dtype=bool)
    if external_speed_limit is not None:
        ext = np.asarray(external_speed_limit, dtype=float).reshape(vlim.shape)
        explicit_limit = np.isfinite(ext)
        # Explicit target/terminal caps are allowed below the generic numerical
        # curvature floor.  The endpoint itself remains exactly zero below.
        safe_ext = np.where(explicit_limit, np.maximum(ext, 0.05), np.inf)
        vlim = np.minimum(vlim, safe_ext)
    # Prevent isolated numerical curvature spikes from creating near-zero speeds
    # only where no physical/local speed cap was explicitly requested.
    floor = max(0.2, float(min_internal_speed))
    interior = slice(1, -1)
    base_vals = vlim[interior]
    use_floor = ~explicit_limit[interior]
    vlim[interior] = np.where(use_floor, np.maximum(base_vals, floor), base_vals)
    v = vlim.copy()
    v[0] = 0.0
    v[-1] = 0.0
    ds = np.diff(s)
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(max(0.0, v[i - 1] ** 2 + 2.0 * atan * ds[i - 1])))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(max(0.0, v[i + 1] ** 2 + 2.0 * atan * ds[i])))
    denom = v[:-1] + v[1:]
    if np.any(denom <= 1e-8):
        raise ValueError("Phase-I curvature speed law contains a zero-speed interior interval")
    dt = 2.0 * ds / denom
    t = np.r_[0.0, np.cumsum(dt)]
    return t, v, vlim


def build_adaptive_path_reference(q0: np.ndarray, qe: np.ndarray, targets: np.ndarray, *,
                                  phase_cfg: dict, horizon: float,
                                  route_rank: int = 0, speed_scale: float = 1.0) -> tuple[AdaptivePathReference, tuple[int, ...], np.ndarray]:
    q0 = np.asarray(q0, dtype=float).reshape(3)
    qe = np.asarray(qe, dtype=float).reshape(3)
    targets = np.asarray(targets, dtype=float)
    coverage_radius = float(phase_cfg.get("target_coverage_radius_reference_m", 97.0))
    planner_mode = str(phase_cfg.get("planner_mode", "exact_target_finite_turn")).strip().lower()
    exact_mode = planner_mode in {
        "exact_target_finite_turn", "exact_target_multi_turn", "exact_target_multiturn",
        "exact_visit_multi_turn", "exact_target_auxiliary_turns"
    }
    candidate_count = max(int(phase_cfg.get("route_candidate_count", 3)), int(route_rank) + 1)
    low_altitude_seed_enabled = bool(phase_cfg.get("low_altitude_seed_enabled", False))
    if low_altitude_seed_enabled:
        pass_altitude = float(phase_cfg.get("_low_altitude_cruise_altitude_m",
                                            phase_cfg.get("low_altitude_cruise_altitude_m", q0[2])))
    else:
        pass_altitude = float(q0[2])
    if exact_mode:
        pass_radius = 0.0
        candidates = enumerate_exact_route_candidates(
            q0, qe, targets, pass_altitude=pass_altitude,
            turn_penalty_weight_m_per_rad2=float(phase_cfg.get("turn_penalty_weight_m_per_rad2", 35.0)),
            candidate_count=candidate_count,
        )
    else:
        pass_radius = float(phase_cfg.get("pass_point_radius_m", -1.0))
        if pass_radius < 0.0:
            pass_radius = coverage_radius * float(phase_cfg.get("pass_point_radius_fraction", 0.55))
        pass_radius = float(np.clip(pass_radius, 0.0, coverage_radius * 0.95))
        candidates = enumerate_route_candidates(
            q0, qe, targets, pass_altitude=pass_altitude, pass_radius_m=pass_radius,
            pass_point_refine_iterations=int(phase_cfg.get("pass_point_refine_iterations", 4)),
            turn_penalty_weight_m_per_rad2=float(phase_cfg.get("turn_penalty_weight_m_per_rad2", 35.0)),
            candidate_count=candidate_count,
        )
    if route_rank >= len(candidates):
        raise ValueError(f"Requested route_rank={route_rank}, but only {len(candidates)} candidates are available")
    route = candidates[int(route_rank)]
    if exact_mode:
        spline, length, design_waypoints, auxiliary_meta = _build_exact_target_multiturn_spline(
            route.waypoints, phase_cfg
        )
    else:
        spline, length = _build_arc_spline(
            route.waypoints, int(phase_cfg.get("spline_parameter_samples", 5000)),
            fillet_distance_m=float(phase_cfg.get("corner_fillet_distance_m", 35.0)),
            fillet_fraction=float(phase_cfg.get("corner_fillet_fraction", 0.25)),
            path_sample_spacing_m=float(phase_cfg.get("path_sample_spacing_m", 1.0)),
            fillet_bezier_samples=int(phase_cfg.get("fillet_bezier_samples", 31)),
        )
        design_waypoints = route.waypoints
        auxiliary_meta = {
            "auxiliary_turn_point_count": 0,
            "auxiliary_turn_points_m": [],
            "maximum_auxiliary_heading_step_rad": None,
        }
    s_grid, curvature = _curvature_profile(
        spline, length,
        int(phase_cfg.get("curvature_profile_samples", max(1200, int(phase_cfg.get("spline_parameter_samples", 5000)) // 2))),
        int(phase_cfg.get("curvature_smoothing_window", 31)),
    )
    # Service-aware local speed cap.  The Phase-I planner converts each target's
    # task demand into a required *reference* dwell time.  It then derives the
    # least-restrictive speed cap that can provide that dwell time inside the
    # target service zone.  The exact sensing-only SOCP power envelope is still
    # checked later by trajectory_manager and remains authoritative.
    q_speed_grid = np.asarray(spline(s_grid), dtype=float)
    service_radius = float(phase_cfg.get("service_speed_zone_radius_m", coverage_radius))
    fixed_service_speed = float(phase_cfg.get("target_service_speed_m_s", -1.0))
    safety = float(np.clip(phase_cfg.get("service_time_safety_factor", 1.05), 1.0, 3.0))
    required_times_raw = phase_cfg.get("_required_sensing_time_s_per_target", None)
    if required_times_raw is None:
        required_times = np.zeros(len(targets), dtype=float)
    else:
        required_times = np.asarray(required_times_raw, dtype=float).reshape(-1)
        if len(required_times) != len(targets):
            raise ValueError(
                "_required_sensing_time_s_per_target length must match number of targets"
            )
        required_times = np.maximum(required_times, 0.0) * safety

    service_limit = np.full(len(s_grid), np.inf, dtype=float)
    service_masks: list[np.ndarray] = []
    service_zone_stats = []
    for k, target in enumerate(targets):
        dxy = np.linalg.norm(q_speed_grid[:, :2] - np.asarray(target[:2], dtype=float), axis=1)
        mask = dxy <= service_radius
        service_masks.append(mask)
        zone_length = float(np.sum(np.diff(s_grid) * (mask[:-1] & mask[1:])))
        req = float(required_times[k])
        # If a task-derived requirement is available, choose exactly the cap needed
        # to provide that dwell time on the current path.  A positive legacy
        # target_service_speed_m_s acts only as an optional additional ceiling.
        if req > 1e-9 and zone_length > 1e-9:
            auto_cap = zone_length / req
        else:
            auto_cap = math.inf
        cap = auto_cap
        if fixed_service_speed > 0.0:
            cap = min(cap, fixed_service_speed)
        if math.isfinite(cap):
            cap = max(0.25, float(cap))
            service_limit[mask] = np.minimum(service_limit[mask], cap)
        service_zone_stats.append({
            "target": int(k + 1),
            "minimum_reference_horizontal_distance_m": float(np.min(dxy)),
            "reference_service_zone_path_length_m": zone_length,
            "required_sensing_time_s_with_margin": req,
            "auto_service_speed_cap_m_s": None if not math.isfinite(auto_cap) else float(auto_cap),
            "applied_service_speed_cap_m_s": None if not math.isfinite(cap) else float(cap),
        })

    # V8 tracking-aware local caps.  The sensing service cap above guarantees
    # dwell-time opportunity over a broad zone; the following much smaller
    # target-centered cap exists for a different reason: make the TRUE-BEMT
    # closed-loop vehicle actually cross the mandatory target knot accurately.
    base_cruise = float(phase_cfg.get("path_cruise_speed_m_s", 8.0)) * float(speed_scale)
    target_inner = max(0.0, float(phase_cfg.get("target_tracking_slow_radius_m", 18.0)))
    target_outer = max(target_inner + 1e-6, float(phase_cfg.get("target_tracking_transition_radius_m", 40.0)))
    target_speed = max(0.25, float(phase_cfg.get("target_tracking_speed_m_s", 2.5)))
    tracking_limit = np.full(len(s_grid), np.inf, dtype=float)
    for target in targets:
        dxy = np.linalg.norm(q_speed_grid[:, :2] - np.asarray(target[:2], dtype=float), axis=1)
        local = np.full(len(s_grid), np.inf, dtype=float)
        inside = dxy <= target_inner
        transition = (dxy > target_inner) & (dxy < target_outer)
        local[inside] = target_speed
        if np.any(transition):
            alpha = (dxy[transition] - target_inner) / max(target_outer - target_inner, 1e-9)
            local[transition] = target_speed + alpha * (base_cruise - target_speed)
        tracking_limit = np.minimum(tracking_limit, local)

    # Terminal reference braking is applied along remaining arc length, rather
    # than waiting for the post-reference hover controller to remove a large
    # velocity error.  v <= sqrt(2*a*d) is a conservative stopping envelope.
    terminal_brake_distance = max(0.0, float(phase_cfg.get("terminal_reference_brake_distance_m", 120.0)))
    terminal_decel = max(0.02, float(phase_cfg.get("terminal_reference_decel_m_s2", 0.16)))
    remaining_s = np.maximum(float(length) - s_grid, 0.0)
    terminal_limit = np.full(len(s_grid), np.inf, dtype=float)
    term_mask = remaining_s <= terminal_brake_distance
    terminal_limit[term_mask] = np.sqrt(np.maximum(2.0 * terminal_decel * remaining_s[term_mask], 0.0))
    terminal_limit[-1] = 0.0

    combined_external_limit = np.minimum(service_limit, tracking_limit)
    combined_external_limit = np.minimum(combined_external_limit, terminal_limit)

    speed_mode = str(phase_cfg.get("curvature_speed_mode", "local_profile")).strip().lower()
    lateral_accel = float(phase_cfg.get("curvature_lateral_accel_max_m_s2", 4.0))
    if speed_mode in {"local", "local_profile"}:
        t_grid, speed, vlim = _speed_time_law(
            s_grid, curvature, cruise_speed=base_cruise, speed_scale=1.0,
            lateral_accel_max=lateral_accel,
            tangential_accel_max=float(phase_cfg.get("tangential_accel_max_m_s2", 0.5)),
            min_internal_speed=float(phase_cfg.get("minimum_internal_speed_m_s", 0.75)),
            external_speed_limit=combined_external_limit,
        )
        total_time = float(t_grid[-1])
        effective_cruise = float(np.max(speed))
        ref_speed_mode = "local_profile"
    else:
        max_curvature = max(float(np.max(curvature)), 1e-12)
        curvature_safe_speed = math.sqrt(max(lateral_accel, 0.1) / max_curvature)
        effective_cruise = min(base_cruise, curvature_safe_speed)
        accel_ramp = float(phase_cfg.get("path_accel_ramp_s", 30.0))
        if length <= effective_cruise * accel_ramp + 1e-9:
            # Short-route triangular fallback: reduce the peak speed so the two smooth ramps meet.
            effective_cruise = math.sqrt(max(length, 1e-9) * max(effective_cruise, 0.1) / max(accel_ramp, 1e-9))
        total_time = float(accel_ramp + length / max(effective_cruise, 1e-9))
        t_grid = np.array([0.0, total_time], dtype=float)
        speed = np.minimum(effective_cruise, np.sqrt(lateral_accel / np.maximum(curvature, 1e-9)))
        vlim = speed.copy()
        ref_speed_mode = "global_s7"
    # Estimate the resulting service-zone dwell time under the final reference
    # time law.  This is a geometry/time diagnostic, not an SOCP certificate.
    if ref_speed_mode == "local_profile":
        dt_segments = np.diff(t_grid)
        for k, mask in enumerate(service_masks):
            dwell = float(np.sum(dt_segments * (mask[:-1] & mask[1:])))
            req = float(service_zone_stats[k]["required_sensing_time_s_with_margin"])
            service_zone_stats[k]["estimated_reference_service_time_s"] = dwell
            service_zone_stats[k]["estimated_service_time_margin_s"] = dwell - req
    else:
        # Global-S7 mode is retained as a fallback; exact dwell time is evaluated
        # later on the generated trajectory.
        for k in range(len(service_zone_stats)):
            service_zone_stats[k]["estimated_reference_service_time_s"] = None
            service_zone_stats[k]["estimated_service_time_margin_s"] = None

    settle = max(0.0, float(phase_cfg.get("terminal_settle_margin_s", 10.0)))
    if total_time > float(horizon) - settle + 1e-9:
        raise ValueError(
            f"Phase-I adaptive path needs {total_time:.3f}s plus {settle:.3f}s terminal-settle margin, "
            f"exceeding horizon {float(horizon):.3f}s."
        )
    # Convert exact target arc positions to nominal reference times.  These
    # times are diagnostics for the planner and synchronization anchors for the
    # V9 target-capture controller; they are not constraints in P2.
    target_arc_positions = [float(v) for v in auxiliary_meta.get('target_arc_positions_m', [])]
    if target_arc_positions:
        if ref_speed_mode == "local_profile":
            target_reference_times = [float(np.interp(v, s_grid, t_grid)) for v in target_arc_positions]
        else:
            # Global-S7 is retained only as a legacy fallback.  A dense monotone
            # sample gives a robust s->t inverse without adding a special formula.
            tt = np.linspace(0.0, total_time, 4001)
            ss = np.zeros_like(tt)
            tmp_ref = AdaptivePathReference(
                spline=spline, length=float(length), total_time=total_time,
                accel_ramp=float(phase_cfg.get("path_accel_ramp_s", 30.0)),
                cruise_speed=float(effective_cruise), time_grid=np.array([0.0, total_time]),
                s_grid=np.array([0.0, length]), speed_grid=np.array([0.0, 0.0]),
                curvature_grid=np.array([0.0, 0.0]), speed_mode="global_s7",
            )
            for ii, tv in enumerate(tt):
                # Recover s from q is unnecessary; duplicate the same time law
                # through the public reference and project to the nearest s-grid
                # sample.  This branch is not used by the current V9 configs.
                qv, _, _ = tmp_ref(float(tv))
                jj = int(np.argmin(np.linalg.norm(q_speed_grid - qv[None, :], axis=1)))
                ss[ii] = s_grid[jj]
            target_reference_times = [float(np.interp(v, ss, tt)) for v in target_arc_positions]
    else:
        target_reference_times = []

    mandatory_turns = route.turn_angles_rad.tolist()
    mandatory_turn_max = float(np.max(route.turn_angles_rad)) if len(route.turn_angles_rad) else 0.0
    metadata = {
        "planner_mode": "exact_target_finite_turn" if exact_mode else "coverage_passpoint_turn_curvature",
        "route_rank": int(route_rank),
        "route_score": float(route.score),
        "polyline_length_m": float(route.polyline_length_m),
        "arc_length_m": float(length),
        "exact_target_visit_required": bool(exact_mode),
        "pass_radius_m": float(pass_radius),
        "low_altitude_seed_enabled": bool(low_altitude_seed_enabled),
        "low_altitude_cruise_altitude_m": float(pass_altitude),
        "low_altitude_profile_definition": (
            "smooth monotone descent on first mandatory leg, constant cruise altitude "
            "between targets, smooth monotone climb on final mandatory leg"
            if low_altitude_seed_enabled else "disabled"
        ),
        "pass_points_m": route.pass_points.tolist(),
        "mandatory_waypoints_m": route.waypoints.tolist(),
        # Legacy names are retained for downstream compatibility.  These are the
        # NET heading changes of the straight mandatory-target polyline, not an
        # instantaneous turn executed by the flown C1 reference.
        "turn_angles_rad": mandatory_turns,
        "maximum_turn_angle_rad": mandatory_turn_max,
        "mandatory_route_net_turn_angles_rad": mandatory_turns,
        "maximum_mandatory_route_net_turn_rad": mandatory_turn_max,
        "turn_angle_metric_note": (
            "mandatory_route_net_turn is the net direction change between target legs; "
            "maximum_auxiliary_heading_step_rad is the finite local heading partition "
            "on the smooth initializer reference and is the relevant per-turn quantity"
        ),
        **auxiliary_meta,
        "speed_scale": float(speed_scale),
        "curvature_speed_mode": ref_speed_mode,
        "maximum_reference_speed_m_s": float(effective_cruise if ref_speed_mode == "global_s7" else np.max(speed)),
        "curvature_safe_cruise_speed_m_s": float(effective_cruise),
        "minimum_internal_reference_speed_m_s": float(np.min(speed[1:-1])) if len(speed) > 2 else 0.0,
        "maximum_curvature_1_m": float(np.max(curvature)),
        "curvature_lateral_accel_max_m_s2": float(phase_cfg.get("curvature_lateral_accel_max_m_s2", 3.0)),
        "tangential_accel_max_m_s2": float(phase_cfg.get("tangential_accel_max_m_s2", 1.25)),
        "terminal_settle_margin_s": float(settle),
        "unused_horizon_after_reference_s": float(horizon - total_time),
        "maximum_speed_limit_m_s": float(np.max(vlim)),
        "service_speed_zone_radius_m": float(service_radius),
        "target_service_speed_m_s": float(fixed_service_speed),
        "service_time_safety_factor": float(safety),
        "required_sensing_time_s_per_target": [float(v) for v in required_times],
        "service_zone_stats": service_zone_stats,
        "target_tracking_slow_radius_m": float(target_inner),
        "target_tracking_transition_radius_m": float(target_outer),
        "target_tracking_speed_m_s": float(target_speed),
        "target_arc_positions_m": target_arc_positions,
        "target_reference_times_s": target_reference_times,
        "terminal_reference_brake_distance_m": float(terminal_brake_distance),
        "terminal_reference_decel_m_s2": float(terminal_decel),
    }
    ref = AdaptivePathReference(
        spline=spline, length=float(length), total_time=total_time,
        accel_ramp=float(phase_cfg.get("path_accel_ramp_s", 30.0)),
        cruise_speed=float(effective_cruise),
        time_grid=t_grid, s_grid=s_grid, speed_grid=speed, curvature_grid=curvature,
        speed_mode=ref_speed_mode, planner_metadata=metadata,
    )
    return ref, route.order, np.asarray(design_waypoints, dtype=float)
