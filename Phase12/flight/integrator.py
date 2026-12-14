from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from .dynamics import FlightDynamics, STATE_DIM


def integrate_piecewise_constant(
    dynamics: FlightDynamics,
    x0: np.ndarray,
    control_edges: np.ndarray,
    controls: np.ndarray,
    *,
    max_step: float = 0.15,
    rtol: float = 2e-7,
    atol: float = 1e-9,
    output_step: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """TRUE-BEMT integration for piecewise-constant equivalent controls."""
    edges = np.asarray(control_edges, dtype=float).reshape(-1)
    controls = np.asarray(controls, dtype=float)
    if controls.shape != (len(edges) - 1, 4):
        raise ValueError("controls must have shape (len(control_edges)-1, 4)")
    if np.any(np.diff(edges) <= 0):
        raise ValueError("control_edges must be strictly increasing")
    x = np.asarray(x0, dtype=float).reshape(STATE_DIM).copy()
    all_t = [float(edges[0])]
    all_x = [x.copy()]
    for j, (ta, tb) in enumerate(zip(edges[:-1], edges[1:])):
        inner = np.arange(ta + output_step, tb - 1e-12, output_step)
        t_eval = np.r_[inner, tb]
        sol = solve_ivp(
            lambda t, y: dynamics.rhs(t, y, controls[j]),
            (float(ta), float(tb)), x,
            method="DOP853", t_eval=t_eval,
            max_step=max_step, rtol=rtol, atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"TRUE-BEMT integration failed in segment {j}: {sol.message}")
        all_t.extend(sol.t.tolist())
        all_x.extend(sol.y.T.tolist())
        x = sol.y[:, -1].copy()
    return np.asarray(all_t), np.asarray(all_x)
