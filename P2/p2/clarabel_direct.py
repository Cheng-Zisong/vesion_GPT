"""Direct sparse Clarabel solver for P2 SCP main QP and endpoint-repair QP.

Mathematically identical to the CVXPY formulations in ``optimizer.py`` and
``endpoint_repair.py``, but bypasses CVXPY canonicalization overhead, preserves
causal lower-triangular sparsity in CSC format, shares a single 3D SOC cone for
all 2nd-order SINR curvature rows, and prunes strictly unreachable state-trust
rows in endpoint repair.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

try:
    import clarabel
except Exception:
    clarabel = None


_OK_STATUSES = {"Solved", "AlmostSolved"}


def _build_rotor_matrix(M: int, MIX: np.ndarray, scale_vec: np.ndarray) -> sp.csc_matrix:
    """Build sparse (4M, 4M) matrix R such that (R @ z)[r*M + m] = sum_j MIX[r,j]*scale[j*M+m]*z[j*M+m]."""
    blocks = []
    for r in range(4):
        row_blocks = []
        for j in range(4):
            coeff = float(MIX[r, j])
            if coeff == 0.0:
                row_blocks.append(None)
            else:
                row_blocks.append(sp.diags(coeff * scale_vec[j * M:(j + 1) * M], format="csc"))
        blocks.append(row_blocks)
    return sp.bmat(blocks, format="csc")


def _to_sparse_csc(mat: np.ndarray) -> sp.csc_matrix:
    """Convert dense 2D array to CSC dropping exact zeros (preserves causal triangular sparsity)."""
    arr = np.asarray(mat, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return sp.csc_matrix(arr)


_DTD_CACHE: dict[tuple[int, int], sp.csc_matrix] = {}


def _get_dtd_matrix(M: int, extra: int) -> sp.csc_matrix:
    key = (int(M), int(extra))
    cached = _DTD_CACHE.get(key)
    if cached is not None:
        return cached
    D1 = sp.diags([-1.0, 1.0], [0, 1], shape=(M - 1, M), format="csc")
    DtD1 = (D1.T @ D1).tocsc()
    DtD = sp.block_diag([DtD1] * 4, format="csc")
    if extra > 0:
        DtD = sp.block_diag([DtD, sp.csc_matrix((extra, extra))], format="csc")
    _DTD_CACHE[key] = DtD
    return DtD


def solve_main_qp_clarabel(
    *,
    decision_n: int,
    M: int,
    U: np.ndarray,
    invD: np.ndarray,
    MIX: np.ndarray,
    omega_max_sq: float,
    projection: np.ndarray | None,
    g_obj: np.ndarray,
    reg_diag: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    use_soc_speed: bool,
    v0: np.ndarray,
    Jv_scaled: np.ndarray | None,
    speed_qp_target: float,
    speed_row_scaled: np.ndarray | None,
    speed_ub_scaled: float,
    lin_rows: list[np.ndarray],
    lin_ubs: list[float],
    curv_rows: list[np.ndarray],
    curv_coeffs: list[float],
    curv_ubs: list[float],
    trust: float,
    max_iter: int = 300,
    time_limit_s: float = 45.0,
    tol_gap_abs: float = 1e-7,
    tol_feas: float = 1e-7,
    reg_diff_val: float = 0.0,
    sinr_rows: list[np.ndarray] | None = None,
    sinr_ubs: list[float] | None = None,
    sinr_slack_penalty: float = 200.0,
    trust_vec: np.ndarray | None = None,
) -> tuple[np.ndarray | None, str]:
    """Solve the P2 SCP main QP/SOCP directly via Clarabel."""
    if clarabel is None:
        return None, "CLARABEL_UNAVAILABLE"

    n = 4 * M
    P_proj = None if projection is None else sp.csc_matrix(np.asarray(projection, dtype=float))
    has_curv = len(curv_rows) > 0
    has_slack = bool(sinr_rows)
    # The curvature layout and the SINR slack never coexist (the trust-region path
    # passes curv_rows=[]), so resolve them to a single unambiguous variable order.
    if has_curv and has_slack:
        has_slack = False
        sinr_rows = None
        sinr_ubs = None
        i_slack = -1
    # Decision vector x:
    #   without curvature: x = [z_decision] (dim = decision_n)
    #   with curvature:    x = [z_decision, step_inf, t_sq] (dim = decision_n + 2)
    #                      where |z_decision| <= step_inf <= trust and step_inf^2 <= t_sq.
    #   with SINR slack:   x = [z_decision, s_sinr] (dim = decision_n + 1), s_sinr >= 0.
    d = int(decision_n)
    i_step = i_tsq = -1
    extra = 0
    if has_curv:
        i_step = d + extra; extra += 1
        i_tsq = d + extra; extra += 1
    if has_slack:
        i_slack = d + extra; extra += 1
    total_vars = d + extra

    # Objective: 0.5 * x^T P x + q^T x
    p_diag = np.zeros(total_vars, dtype=float)
    p_diag[:d] = np.asarray(reg_diag, dtype=float)
    P_mat = sp.diags(p_diag, format="csc")
    # Optional control-difference smoothing P += reg_diff_val * DtD, where D is the
    # per-channel first-difference operator (cached sparse CSC, supports coarse d=4G or fine d=4M).
    if reg_diff_val > 0.0 and d % 4 == 0 and d // 4 >= 2:
        P_mat = (P_mat + float(reg_diff_val) * _get_dtd_matrix(d // 4, extra)).tocsc()

    q_vec = np.zeros(total_vars, dtype=float)
    if P_proj is None:
        q_vec[:d] = np.asarray(g_obj, dtype=float)
    else:
        q_vec[:d] = np.asarray(P_proj.T @ np.asarray(g_obj, dtype=float), dtype=float)
    if has_slack:
        q_vec[i_slack] = float(sinr_slack_penalty)

    def _proj_dense(mat: np.ndarray) -> sp.csc_matrix:
        if P_proj is None:
            return _to_sparse_csc(mat)
        return _to_sparse_csc(np.asarray(mat, dtype=float) @ projection)

    def _pad_cols(A_d: sp.csc_matrix) -> sp.csc_matrix:
        if extra == 0:
            return A_d
        return sp.hstack([A_d, sp.csc_matrix((A_d.shape[0], extra))], format="csc")

    A_blocks: list[sp.csc_matrix] = []
    b_blocks: list[np.ndarray] = []
    cones: list = []

    # 1. ZeroCone: terminal position equality A_eq @ z = b_eq
    A_eq_sp = _pad_cols(_proj_dense(A_eq))
    A_blocks.append(A_eq_sp)
    b_blocks.append(np.asarray(b_eq, dtype=float).reshape(-1))
    cones.append(clarabel.ZeroConeT(A_eq_sp.shape[0]))

    # 2. NonnegativeCone: all linear inequalities G x <= h
    lin_A_parts: list[sp.csc_matrix] = []
    lin_b_parts: list[np.ndarray] = []

    # 2a. Linear speed constraint (when not SOC)
    if not use_soc_speed and speed_row_scaled is not None:
        lin_A_parts.append(_pad_cols(_proj_dense(np.asarray(speed_row_scaled, dtype=float).reshape(1, -1))))
        lin_b_parts.append(np.array([float(speed_ub_scaled)], dtype=float))

    # 2b. Path + state-trust + linear SINR + energy budget rows
    if lin_rows:
        L_dense = np.vstack(lin_rows)
        lin_A_parts.append(_pad_cols(_proj_dense(L_dense)))
        lin_b_parts.append(np.asarray(lin_ubs, dtype=float))

    # 2b-slack. SINR near-boundary rows softened by the shared slack: S @ z - s <= ub
    if has_slack:
        S_dense = np.vstack(sinr_rows)
        n_s = S_dense.shape[0]
        S_full = sp.hstack([_proj_dense(S_dense), sp.csc_matrix((n_s, extra))], format="csc")
        neg_s = sp.csc_matrix(
            (-np.ones(n_s, dtype=float), (np.arange(n_s), np.full(n_s, i_slack, dtype=int))),
            shape=(n_s, total_vars),
        )
        lin_A_parts.append(S_full + neg_s)
        lin_b_parts.append(np.asarray(sinr_ubs, dtype=float))
        # s_sinr >= 0
        e_s = sp.csc_matrix(([-1.0], ([0], [i_slack])), shape=(1, total_vars))
        lin_A_parts.append(e_s)
        lin_b_parts.append(np.array([0.0], dtype=float))

    # 2c. 2nd-order curvature SINR rows: row @ z + c_val * t_sq <= ub
    if has_curv:
        C_dense = np.vstack(curv_rows)
        C_d = _proj_dense(C_dense)
        col_step = sp.csc_matrix((C_d.shape[0], 1))
        col_tsq = sp.csc_matrix(np.asarray(curv_coeffs, dtype=float).reshape(-1, 1))
        lin_A_parts.append(sp.hstack([C_d, col_step, col_tsq], format="csc"))
        lin_b_parts.append(np.asarray(curv_ubs, dtype=float))

    # 2d. Rotor domain: 0 <= (om2_0 + R @ z) / omega_max_sq <= 1
    om2_0 = (MIX @ U.T).reshape(-1) / float(omega_max_sq)  # shape (4M,)
    R_full = _build_rotor_matrix(M, MIX, invD / float(omega_max_sq))
    R_d = R_full if P_proj is None else (R_full @ P_proj).tocsc()
    R_pad = _pad_cols(R_d)
    # R z <= 1 - om2_0  and  -R z <= om2_0
    lin_A_parts.append(R_pad)
    lin_b_parts.append(1.0 - om2_0)
    lin_A_parts.append(-R_pad)
    lin_b_parts.append(om2_0)

    # 2e. Trust box: |z_decision| <= trust_vec (or scalar trust / step_inf)
    I_d = sp.eye(d, format="csc")
    if not has_curv:
        tb = (
            np.asarray(trust_vec, dtype=float).reshape(d)
            if trust_vec is not None
            else np.full(d, float(trust), dtype=float)
        )
        lin_A_parts.append(_pad_cols(I_d))
        lin_b_parts.append(tb)
        lin_A_parts.append(_pad_cols(-I_d))
        lin_b_parts.append(tb)
    else:
        neg_ones = sp.csc_matrix(np.full((d, 1), -1.0, dtype=float))
        zeros_col = sp.csc_matrix((d, 1))
        # z_d - step_inf <= 0, -z_d - step_inf <= 0
        lin_A_parts.append(sp.hstack([I_d, neg_ones, zeros_col], format="csc"))
        lin_b_parts.append(np.zeros(d, dtype=float))
        lin_A_parts.append(sp.hstack([-I_d, neg_ones, zeros_col], format="csc"))
        lin_b_parts.append(np.zeros(d, dtype=float))
        # -step_inf <= 0  and  step_inf <= trust
        e_step = sp.csc_matrix(([1.0], ([0], [d])), shape=(1, total_vars))
        lin_A_parts.append(-e_step)
        lin_b_parts.append(np.array([0.0], dtype=float))
        lin_A_parts.append(e_step)
        lin_b_parts.append(np.array([float(trust)], dtype=float))

    A_lin = sp.vstack(lin_A_parts, format="csc")
    b_lin = np.concatenate(lin_b_parts)
    A_blocks.append(A_lin)
    b_blocks.append(b_lin)
    cones.append(clarabel.NonnegativeConeT(A_lin.shape[0]))

    # 3. Optional 4D SOC for terminal speed: ||v0 + Jv_scaled @ z||_2 <= speed_qp_target
    if use_soc_speed and Jv_scaled is not None:
        Jv_d = _pad_cols(_proj_dense(Jv_scaled))
        A_soc_v = sp.vstack([sp.csc_matrix((1, total_vars)), -Jv_d], format="csc")
        b_soc_v = np.concatenate([np.array([float(speed_qp_target)], dtype=float), np.asarray(v0, dtype=float).reshape(3)])
        A_blocks.append(A_soc_v)
        b_blocks.append(b_soc_v)
        cones.append(clarabel.SecondOrderConeT(4))

    # 4. Optional shared 3D SOC for step_inf^2 <= t_sq:
    #    s = [t_sq + 1, 2*step_inf, t_sq - 1] in Q_3
    if has_curv:
        idx_step = d
        idx_tsq = d + 1
        A_soc_sq = sp.csc_matrix(
            ([-1.0, -2.0, -1.0], ([0, 1, 2], [idx_tsq, idx_step, idx_tsq])),
            shape=(3, total_vars),
        )
        b_soc_sq = np.array([1.0, 0.0, -1.0], dtype=float)
        A_blocks.append(A_soc_sq)
        b_blocks.append(b_soc_sq)
        cones.append(clarabel.SecondOrderConeT(3))

    A_all = sp.vstack(A_blocks, format="csc")
    b_all = np.concatenate(b_blocks)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = int(max_iter)
    settings.time_limit = float(time_limit_s)
    settings.tol_gap_abs = float(tol_gap_abs)
    settings.tol_feas = float(tol_feas)

    solver = clarabel.DefaultSolver(P_mat, q_vec, A_all, b_all, cones, settings)
    sol = solver.solve()
    status_str = str(sol.status)
    if status_str in _OK_STATUSES and sol.x is not None:
        return np.asarray(sol.x[:d], dtype=float), status_str
    return None, status_str


def solve_repair_qp_clarabel(
    *,
    n: int,
    M: int,
    U: np.ndarray,
    ctrl_scale: np.ndarray,
    MIX: np.ndarray,
    omega_max_sq: float,
    radius: float,
    q_err: np.ndarray,
    vel: np.ndarray,
    jterm: np.ndarray,
    component_target: float,
    use_soc_speed: bool,
    speed_ball: float,
    speed_target: float,
    state_trust_rows_A: list[np.ndarray],
    state_trust_rows_b: list[float],
    enforce_propulsion_improvement: bool,
    energy_row: np.ndarray | None,
    energy_rhs: float,
    path_rows: list[np.ndarray],
    path_rhs: list[float],
    max_iter: int = 300,
    tol_feas: float = 1e-8,
    tol_gap_abs: float = 1e-8,
) -> tuple[np.ndarray | None, str]:
    """Solve the endpoint-repair minimum-norm QP/SOCP directly via Clarabel."""
    if clarabel is None:
        return None, "CLARABEL_UNAVAILABLE"

    P_mat = sp.eye(n, format="csc")
    q_vec = np.zeros(n, dtype=float)

    lin_A_parts: list[sp.csc_matrix] = []
    lin_b_parts: list[np.ndarray] = []

    # 1. |y| <= 1
    I_n = sp.eye(n, format="csc")
    lin_A_parts.append(I_n)
    lin_b_parts.append(np.ones(n, dtype=float))
    lin_A_parts.append(-I_n)
    lin_b_parts.append(np.ones(n, dtype=float))

    # 2. |q_err + radius * jterm[:3] @ y| <= component_target
    Jq = float(radius) * np.asarray(jterm[:3], dtype=float)
    Jq_sp = _to_sparse_csc(Jq)
    lin_A_parts.append(Jq_sp)
    lin_b_parts.append(float(component_target) - np.asarray(q_err, dtype=float))
    lin_A_parts.append(-Jq_sp)
    lin_b_parts.append(float(component_target) + np.asarray(q_err, dtype=float))

    # 3. Linear velocity box (when not SOC)
    Jv = float(radius) * np.asarray(jterm[3:6], dtype=float)
    if not use_soc_speed:
        Jv_sp = _to_sparse_csc(Jv)
        lin_A_parts.append(Jv_sp)
        lin_b_parts.append(float(speed_target) - np.asarray(vel, dtype=float))
        lin_A_parts.append(-Jv_sp)
        lin_b_parts.append(float(speed_target) + np.asarray(vel, dtype=float))

    # 4. Rotor domain: 0 <= (om2_0 + R @ y) / omega_max_sq <= 1
    om2_0 = (MIX @ U.T).reshape(-1) / float(omega_max_sq)
    R_sp = _build_rotor_matrix(M, MIX, float(radius) * np.asarray(ctrl_scale, dtype=float) / float(omega_max_sq))
    lin_A_parts.append(R_sp)
    lin_b_parts.append(1.0 - om2_0)
    lin_A_parts.append(-R_sp)
    lin_b_parts.append(om2_0)

    # 5. Reachable state-trust tube rows
    if state_trust_rows_A:
        lin_A_parts.append(_to_sparse_csc(np.vstack(state_trust_rows_A)))
        lin_b_parts.append(np.asarray(state_trust_rows_b, dtype=float))

    # 6. Optional propulsion improvement row
    if enforce_propulsion_improvement and energy_row is not None:
        lin_A_parts.append(_to_sparse_csc(np.asarray(energy_row, dtype=float).reshape(1, -1)))
        lin_b_parts.append(np.array([float(energy_rhs)], dtype=float))

    # 7. Path + ISAC guard rows
    if path_rows:
        lin_A_parts.append(_to_sparse_csc(np.vstack(path_rows)))
        lin_b_parts.append(np.asarray(path_rhs, dtype=float))

    A_lin = sp.vstack(lin_A_parts, format="csc")
    b_lin = np.concatenate(lin_b_parts)

    A_blocks = [A_lin]
    b_blocks = [b_lin]
    cones = [clarabel.NonnegativeConeT(A_lin.shape[0])]

    if use_soc_speed:
        A_soc_v = sp.vstack([sp.csc_matrix((1, n)), -_to_sparse_csc(Jv)], format="csc")
        b_soc_v = np.concatenate([np.array([float(speed_ball)], dtype=float), np.asarray(vel, dtype=float).reshape(3)])
        A_blocks.append(A_soc_v)
        b_blocks.append(b_soc_v)
        cones.append(clarabel.SecondOrderConeT(4))

    A_all = sp.vstack(A_blocks, format="csc")
    b_all = np.concatenate(b_blocks)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = int(max_iter)
    settings.tol_feas = float(tol_feas)
    settings.tol_gap_abs = float(tol_gap_abs)

    solver = clarabel.DefaultSolver(P_mat, q_vec, A_all, b_all, cones, settings)
    sol = solver.solve()
    status_str = str(sol.status)
    if status_str in _OK_STATUSES and sol.x is not None:
        return np.asarray(sol.x, dtype=float), status_str
    return None, status_str
