"""Optional Numba-compiled BEMT + RK4 trajectory kernels for P2.

Mathematically identical to the pure-NumPy/SciPy implementation in ``flight.py``
(48-point Gauss-Legendre radial quadrature, warm-started Newton root finding to
1e-13 residual, full scan + Brentq uniqueness fallback for va < 0, RK4 step,
analytical implicit derivatives, and forward variational sensitivity propagation).
"""
from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

if NUMBA_AVAILABLE:

    @njit(cache=True)
    def _bemt_raw_scalar(r, theta, cL0, cD0, w, va, vi):
        ua = vi + va
        fr = 0.0
        dF = 0.0
        n = len(r)
        for i in range(n):
            ri = r[i]
            ut = w * ri
            U2 = ut * ut + ua * ua
            U = math.sqrt(U2)
            ph = math.atan2(ua, ut)
            cl = cL0[i] * (theta[i] - ph)
            cd = cD0[i]
            tF = cl * ut - cd * ua
            fr += U * tF
            dF += (ua / U) * tF - U * (cL0[i] * (ut * ut) / U2 + cd)
        return fr, dF

    @njit(cache=True)
    def _bemt_res(r, theta, cL0, cD0, two_rho_A, w, va, vi):
        fr, _ = _bemt_raw_scalar(r, theta, cL0, cD0, w, va, vi)
        return fr - two_rho_A * vi * abs(va + vi)

    @njit(cache=True)
    def _brent_root(r, theta, cL0, cD0, two_rho_A, w, va, a, b, fa, fb):
        c = a
        fc = fa
        d = b - a
        e = d
        xtol = 1e-13
        rtol = 1e-13
        for _ in range(100):
            if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
                c = a
                fc = fa
                d = b - a
                e = d
            if abs(fc) < abs(fb):
                a = b
                b = c
                c = a
                fa = fb
                fb = fc
                fc = fa
            tol = 0.5 * (xtol + rtol * abs(b))
            m = 0.5 * (c - b)
            if abs(m) <= tol or fb == 0.0:
                return b
            if abs(e) >= tol and abs(fa) > abs(fb):
                s = fb / fa
                if a == c:
                    pp = 2.0 * m * s
                    qq = 1.0 - s
                else:
                    q = fa / fc
                    rr = fb / fc
                    pp = s * (2.0 * m * q * (q - rr) - (b - a) * (rr - 1.0))
                    qq = (q - 1.0) * (rr - 1.0) * (s - 1.0)
                if pp > 0.0:
                    qq = -qq
                pp = abs(pp)
                b1 = 3.0 * m * qq - abs(tol * qq)
                b2 = abs(e * qq)
                if 2.0 * pp < (b1 if b1 < b2 else b2):
                    e = d
                    d = pp / qq
                else:
                    d = m
                    e = m
            else:
                d = m
                e = m
            a = b
            fa = fb
            if abs(d) > tol:
                b += d
            else:
                b += tol if m > 0.0 else -tol
            fb = _bemt_res(r, theta, cL0, cD0, two_rho_A, w, va, b)
        return b

    @njit(cache=True)
    def _positive_root_nb(r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi, w, va, vi_guess):
        if w <= 0.0:
            return 0.0, 0.0, -1
        res_tol = 1e-13 if root_tol > 1e-13 else root_tol
        res_guard = 10.0 * root_tol
        if res_guard < 1e-7:
            res_guard = 1e-7

        # Warm-start Newton when va >= -1e-9 (guaranteed unique crossing if endpoints bracket)
        if va >= -1e-9:
            vi = vi_guess
            if not (vi > 1e-8 and vi < vi_max):
                vi = hover_vi
            for _ in range(14):
                fr, dF = _bemt_raw_scalar(r, theta, cL0, cD0, w, va, vi)
                ua = vi + va
                res = fr - two_rho_A * vi * abs(ua)
                if abs(res) <= res_tol and vi > 1e-8 and vi <= vi_max:
                    return vi, res, 0
                sgn = 1.0 if ua > 0.0 else (-1.0 if ua < 0.0 else 0.0)
                dR = dF - two_rho_A * (abs(ua) + vi * sgn)
                if abs(dR) < 1e-12:
                    break
                vi -= res / dR
                if vi < 1e-8:
                    vi = 1e-8
                elif vi > vi_max:
                    vi = vi_max
        elif va >= -2.5:
            # Gentle negative axial inflow (well above vortex ring multi-root regime):
            # try warm-start Newton and certify strict positivity on [1e-8, -va] and negative tail at vi_max.
            vi = vi_guess
            neg_va = -va
            if not (vi > neg_va + 1e-7 and vi < vi_max):
                vi = hover_vi if hover_vi > neg_va + 1e-7 else (neg_va + 1.0)
            for _ in range(14):
                fr, dF = _bemt_raw_scalar(r, theta, cL0, cD0, w, va, vi)
                ua = vi + va
                res = fr - two_rho_A * vi * abs(ua)
                if abs(res) <= res_tol and vi > neg_va + 1e-7 and vi <= vi_max and dF <= 0.0:
                    lb = 0.25 * two_rho_A * va * va + res_guard
                    fr0, dF0 = _bemt_raw_scalar(r, theta, cL0, cD0, w, va, neg_va)
                    if fr0 > lb and dF0 <= 0.0:
                        fr_lo, dF_lo = _bemt_raw_scalar(r, theta, cL0, cD0, w, va, 1e-8)
                        if fr_lo > lb and dF_lo <= 0.0:
                            r_hi = _bemt_res(r, theta, cL0, cD0, two_rho_A, w, va, vi_max)
                            if r_hi < -res_guard:
                                return vi, res, 0
                    break
                sgn = 1.0 if ua > 0.0 else (-1.0 if ua < 0.0 else 0.0)
                dR = dF - two_rho_A * (abs(ua) + vi * sgn)
                if abs(dR) < 1e-12:
                    break
                vi -= res / dR
                if vi < 1e-8:
                    vi = 1e-8
                elif vi > vi_max:
                    vi = vi_max

        # Full scan_n uniqueness check + Brentq fallback (required when va < 0 or near-zero)
        step = (vi_max - 1e-8) / (scan_n - 1)
        prev_v = 1e-8
        prev_R = _bemt_res(r, theta, cL0, cD0, two_rho_A, w, va, prev_v)
        crossings = 0
        zeros = 0
        zero_v = 0.0
        ca = 0.0
        cb = 0.0
        cfa = 0.0
        cfb = 0.0
        if abs(prev_R) < root_tol:
            zeros += 1
            zero_v = prev_v
        for j in range(1, scan_n):
            cur_v = 1e-8 + j * step if j < scan_n - 1 else vi_max
            cur_R = _bemt_res(r, theta, cL0, cD0, two_rho_A, w, va, cur_v)
            if prev_R * cur_R < 0.0:
                if crossings == 0:
                    ca = prev_v
                    cb = cur_v
                    cfa = prev_R
                    cfb = cur_R
                crossings += 1
            if abs(cur_R) < root_tol:
                if zeros == 0:
                    zero_v = cur_v
                zeros += 1
            prev_v = cur_v
            prev_R = cur_R
        if crossings + zeros != 1:
            return 0.0, 0.0, -2
        vi = zero_v if zeros > 0 else _brent_root(r, theta, cL0, cD0, two_rho_A, w, va, ca, cb, cfa, cfb)
        rchk = _bemt_res(r, theta, cL0, cD0, two_rho_A, w, va, vi)
        if abs(rchk) > res_guard:
            return 0.0, 0.0, -3
        return vi, rchk, 0

    @njit(cache=True)
    def _flight_rhs_nb(
        x, u, grad, vi_cache,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max,
        f_out, A_out, B_out
    ):
        MIX = np.array(((0.25, 0.0, -0.5, 0.25),
                        (0.25, 0.5, 0.0, -0.25),
                        (0.25, 0.0, 0.5, 0.25),
                        (0.25, -0.5, 0.0, -0.25)))
        SIGNS = np.array((1.0, -1.0, 1.0, -1.0))

        om = np.empty(4)
        for j in range(4):
            om2 = MIX[j, 0]*u[0] + MIX[j, 1]*u[1] + MIX[j, 2]*u[2] + MIX[j, 3]*u[3]
            if om2 < 1e-9 or om2 > omega_max * omega_max + 1e-5:
                return -1
            om[j] = math.sqrt(om2)

        ph = x[6]
        th = x[7]
        ps = x[8]
        sp = math.sin(ph); cp = math.cos(ph)
        st = math.sin(th); ct = math.cos(th)
        ss = math.sin(ps); cs = math.cos(ps)
        b0 = sp * ss + st * cp * cs
        b1 = st * ss * cp - sp * cs
        b2 = cp * ct
        vx = x[3]; vy = x[4]; vz = x[5]
        va = vx * b0 + vy * b1 + vz * b2

        F = np.empty(4)
        Q = np.empty(4)
        P = np.empty(4)
        Fw = np.empty(4)
        Fv = np.empty(4)
        Qw = np.empty(4)
        Qv = np.empty(4)
        Pw = np.empty(4)
        Pv = np.empty(4)

        qn = len(r)
        for j in range(4):
            w = om[j]
            vi, _, rc = _positive_root_nb(
                r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                w, va, vi_cache[j]
            )
            if rc != 0:
                return rc
            vi_cache[j] = vi
            ua = vi + va
            fr = 0.0
            qr = 0.0
            Fw_r = 0.0
            Fa_r = 0.0
            Qw_r = 0.0
            Qa_r = 0.0
            for i in range(qn):
                ri = r[i]
                ut = w * ri
                U2 = ut * ut + ua * ua
                U = math.sqrt(U2)
                phi_in = math.atan2(ua, ut)
                cl = cL0[i] * (theta[i] - phi_in)
                cd = cD0[i]
                tF = cl * ut - cd * ua
                tQ = cl * ua + cd * ut
                fr += U * tF
                qr += ri * U * tQ
                if grad:
                    ua_r_U2 = (ua * ri) / U2
                    ut_U2 = ut / U2
                    ut_r_U = (ut * ri) / U
                    ua_U = ua / U
                    Fw_r += ut_r_U * tF + U * (cL0[i] * ua_r_U2 * ut + cl * ri)
                    Fa_r += ua_U * tF - U * (cL0[i] * ut * ut_U2 + cd)
                    Qw_r += ri * (ut_r_U * tQ + U * (cL0[i] * ua_r_U2 * ua + cd * ri))
                    Qa_r += ri * (ua_U * tQ + U * (-cL0[i] * ut_U2 * ua + cl))
            Fj = kF * fr
            Qj = kQ * qr
            F[j] = Fj
            Q[j] = Qj
            I = Qj / Ktau + I0
            RPM = w * (30.0 / math.pi)
            V = RPM / KV + I * Rm
            P[j] = V * I
            if grad:
                sgn = 1.0 if ua > 0.0 else (-1.0 if ua < 0.0 else 0.0)
                Ri = Fa_r - two_rho_A * (abs(ua) + vi * sgn)
                if abs(Ri) < 1e-10:
                    return -4
                viw = -Fw_r / Ri
                viv = -(Fa_r - two_rho_A * vi * sgn) / Ri
                Fw[j] = kF * (Fw_r + Fa_r * viw)
                Fv[j] = kF * (Fa_r * (1.0 + viv))
                Qw[j] = kQ * (Qw_r + Qa_r * viw)
                Qv[j] = kQ * (Qa_r * (1.0 + viv))
                PdQ = (RPM / KV + 2.0 * I * Rm) / Ktau
                Pw[j] = (30.0 / math.pi / KV) * I + PdQ * Qw[j]
                Pv[j] = PdQ * Qv[j]

        T = F[0] + F[1] + F[2] + F[3]
        omb = om[0] - om[1] + om[2] - om[3]
        rr = x[9]; qq = x[10]; zz = x[11]
        invm = 1.0 / mass
        f_out[0] = vx; f_out[1] = vy; f_out[2] = vz
        f_out[3] = (T * b0 - Cr[0] * vx * abs(vx)) * invm
        f_out[4] = (T * b1 - Cr[1] * vy * abs(vy)) * invm
        f_out[5] = (T * b2 - Cr[2] * vz * abs(vz) - mass * g) * invm
        f_out[6] = rr; f_out[7] = qq; f_out[8] = zz
        Jx = J[0]; Jy = J[1]; Jz = J[2]
        f_out[9]  = (arm * (F[1] - F[3]) + (Jy - Jz) * qq * zz - Jm * omb * qq - Ctau[0] * rr * abs(rr)) / Jx
        f_out[10] = (arm * (F[2] - F[0]) + (Jz - Jx) * rr * zz + Jm * omb * rr - Ctau[1] * qq * abs(qq)) / Jy
        f_out[11] = (Q[0] - Q[1] + Q[2] - Q[3] + (Jx - Jy) * qq * rr - Ctau[2] * zz * abs(zz)) / Jz
        f_out[12] = P[0] + P[1] + P[2] + P[3]

        if not grad:
            return 0

        A_out.fill(0.0)
        B_out.fill(0.0)
        A_out[0, 3] = 1.0; A_out[1, 4] = 1.0; A_out[2, 5] = 1.0
        A_out[6, 9] = 1.0; A_out[7, 10] = 1.0; A_out[8, 11] = 1.0

        db00 = cp * ss - st * sp * cs; db01 = ct * cp * cs; db02 = sp * cs - st * cp * ss
        db10 = -st * ss * sp - cp * cs; db11 = ct * ss * cp; db12 = st * cp * cs + sp * ss
        db20 = -sp * ct; db21 = -cp * st; db22 = 0.0

        va0 = vx * db00 + vy * db10 + vz * db20
        va1 = vx * db01 + vy * db11 + vz * db21
        va2 = vx * db02 + vy * db12 + vz * db22

        Fsumv = Fv[0] + Fv[1] + Fv[2] + Fv[3]
        Psumv = Pv[0] + Pv[1] + Pv[2] + Pv[3]

        b_vec = (b0, b1, b2)
        va_vec = (va0, va1, va2)
        db_mat = ((db00, db01, db02), (db10, db11, db12), (db20, db21, db22))

        for r_ in range(3):
            for c_ in range(3):
                A_out[3 + r_, 3 + c_] = b_vec[r_] * Fsumv * b_vec[c_] * invm
                A_out[3 + r_, 6 + c_] = (T * db_mat[r_][c_] + b_vec[r_] * Fsumv * va_vec[c_]) * invm
            A_out[3 + r_, 3 + r_] -= 2.0 * Cr[r_] * abs(x[3 + r_]) * invm

        RV0 = arm * (Fv[1] - Fv[3]) / Jx
        RV1 = arm * (Fv[2] - Fv[0]) / Jy
        RV2 = (Qv[0] - Qv[1] + Qv[2] - Qv[3]) / Jz
        rv_vec = (RV0, RV1, RV2)
        for r_ in range(3):
            for c_ in range(3):
                A_out[9 + r_, 3 + c_] = rv_vec[r_] * b_vec[c_]
                A_out[9 + r_, 6 + c_] = rv_vec[r_] * va_vec[c_]

        A_out[9, 9] = -2.0 * Ctau[0] * abs(rr) / Jx
        A_out[9, 10] = ((Jy - Jz) * zz - Jm * omb) / Jx
        A_out[9, 11] = (Jy - Jz) * qq / Jx
        A_out[10, 9] = ((Jz - Jx) * zz + Jm * omb) / Jy
        A_out[10, 10] = -2.0 * Ctau[1] * abs(qq) / Jy
        A_out[10, 11] = (Jz - Jx) * rr / Jy
        A_out[11, 9] = (Jx - Jy) * qq / Jz
        A_out[11, 10] = (Jx - Jy) * rr / Jz
        A_out[11, 11] = -2.0 * Ctau[2] * abs(zz) / Jz

        for c_ in range(3):
            A_out[12, 3 + c_] = Psumv * b_vec[c_]
            A_out[12, 6 + c_] = Psumv * va_vec[c_]

        for c_ in range(4):
            Fsumu_c = 0.0
            domb_c = 0.0
            Fu_c0 = Fw[0] * MIX[0, c_] / (2.0 * om[0])
            Fu_c1 = Fw[1] * MIX[1, c_] / (2.0 * om[1])
            Fu_c2 = Fw[2] * MIX[2, c_] / (2.0 * om[2])
            Fu_c3 = Fw[3] * MIX[3, c_] / (2.0 * om[3])
            Qu_c0 = Qw[0] * MIX[0, c_] / (2.0 * om[0])
            Qu_c1 = Qw[1] * MIX[1, c_] / (2.0 * om[1])
            Qu_c2 = Qw[2] * MIX[2, c_] / (2.0 * om[2])
            Qu_c3 = Qw[3] * MIX[3, c_] / (2.0 * om[3])
            Pu_c0 = Pw[0] * MIX[0, c_] / (2.0 * om[0])
            Pu_c1 = Pw[1] * MIX[1, c_] / (2.0 * om[1])
            Pu_c2 = Pw[2] * MIX[2, c_] / (2.0 * om[2])
            Pu_c3 = Pw[3] * MIX[3, c_] / (2.0 * om[3])
            Fsumu_c = Fu_c0 + Fu_c1 + Fu_c2 + Fu_c3
            domb_c = (SIGNS[0]*MIX[0, c_]/(2.0*om[0]) + SIGNS[1]*MIX[1, c_]/(2.0*om[1])
                      + SIGNS[2]*MIX[2, c_]/(2.0*om[2]) + SIGNS[3]*MIX[3, c_]/(2.0*om[3]))
            B_out[3, c_] = b0 * Fsumu_c * invm
            B_out[4, c_] = b1 * Fsumu_c * invm
            B_out[5, c_] = b2 * Fsumu_c * invm
            B_out[9, c_] = (arm * (Fu_c1 - Fu_c3) - Jm * qq * domb_c) / Jx
            B_out[10, c_] = (arm * (Fu_c2 - Fu_c0) + Jm * rr * domb_c) / Jy
            B_out[11, c_] = (Qu_c0 - Qu_c1 + Qu_c2 - Qu_c3) / Jz
            B_out[12, c_] = Pu_c0 + Pu_c1 + Pu_c2 + Pu_c3
        return 0

    @njit(cache=True)
    def _rk4_substep_nb(
        x, u, h, with_jac, vi_cache,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max,
        k1, k2, k3, k4, tmp,
        A1, A2, A3, A4, B1, B2, B3, B4,
        Mmat, P2, P3, P4, Q2, Q3, Q4, Ak, Bk
    ):
        h2 = 0.5 * h
        h6 = h / 6.0
        rc = _flight_rhs_nb(
            x, u, with_jac, vi_cache,
            r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
            kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
            k1, A1, B1
        )
        if rc != 0:
            return rc
        for i in range(13):
            tmp[i] = x[i] + h2 * k1[i]
        rc = _flight_rhs_nb(
            tmp, u, with_jac, vi_cache,
            r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
            kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
            k2, A2, B2
        )
        if rc != 0:
            return rc
        for i in range(13):
            tmp[i] = x[i] + h2 * k2[i]
        rc = _flight_rhs_nb(
            tmp, u, with_jac, vi_cache,
            r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
            kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
            k3, A3, B3
        )
        if rc != 0:
            return rc
        for i in range(13):
            tmp[i] = x[i] + h * k3[i]
        rc = _flight_rhs_nb(
            tmp, u, with_jac, vi_cache,
            r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
            kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
            k4, A4, B4
        )
        if rc != 0:
            return rc
        for i in range(13):
            x[i] += h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])

        if with_jac:
            # P2 = A2 @ (I + h2*A1), Q2 = h2*(A2 @ B1) + B2
            for i in range(13):
                for j in range(13):
                    Mmat[i, j] = h2 * A1[i, j]
                Mmat[i, i] += 1.0
            P2[:] = A2 @ Mmat
            Q2[:] = h2 * (A2 @ B1) + B2

            for i in range(13):
                for j in range(13):
                    Mmat[i, j] = h2 * P2[i, j]
                Mmat[i, i] += 1.0
            P3[:] = A3 @ Mmat
            Q3[:] = h2 * (A3 @ Q2) + B3

            for i in range(13):
                for j in range(13):
                    Mmat[i, j] = h * P3[i, j]
                Mmat[i, i] += 1.0
            P4[:] = A4 @ Mmat
            Q4[:] = h * (A4 @ Q3) + B4

            for i in range(13):
                for j in range(13):
                    Ak[i, j] = h6 * (A1[i, j] + 2.0 * P2[i, j] + 2.0 * P3[i, j] + P4[i, j])
                Ak[i, i] += 1.0
                for j in range(4):
                    Bk[i, j] = h6 * (B1[i, j] + 2.0 * Q2[i, j] + 2.0 * Q3[i, j] + Q4[i, j])
        return 0

    @njit(cache=True)
    def integrate_segments_nb(
        m_start, m_end, M_total, sub, dt, with_jac, guard_paths,
        Hmin, phi_max, theta_max,
        x, U, vi_cache,
        boundary, fine, Aall, Ball, S, pathJ, geoJ, has_geoJ, slot_map,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max
    ):
        k1 = np.empty(13); k2 = np.empty(13); k3 = np.empty(13); k4 = np.empty(13); tmp = np.empty(13)
        A1 = np.empty((13, 13)); A2 = np.empty((13, 13)); A3 = np.empty((13, 13)); A4 = np.empty((13, 13))
        B1 = np.empty((13, 4)); B2 = np.empty((13, 4)); B3 = np.empty((13, 4)); B4 = np.empty((13, 4))
        Mmat = np.empty((13, 13))
        P2 = np.empty((13, 13)); P3 = np.empty((13, 13)); P4 = np.empty((13, 13))
        Q2 = np.empty((13, 4)); Q3 = np.empty((13, 4)); Q4 = np.empty((13, 4))
        Ak = np.empty((13, 13)); Bk = np.empty((13, 4))
        Am = np.empty((13, 13)); Bm = np.empty((13, 4))

        idx = m_start * sub
        for m in range(m_start, m_end):
            u = U[m]
            if with_jac:
                Am.fill(0.0)
                for i in range(13):
                    Am[i, i] = 1.0
                Bm.fill(0.0)
                if has_geoJ:
                    slot_n = slot_map[m]
                    if slot_n >= 0:
                        geoJ[slot_n, 0, :] = S[0, :]
                        geoJ[slot_n, 1, :] = S[1, :]
                        geoJ[slot_n, 2, :] = S[2, :]
                        geoJ[slot_n, 3, :] = S[6, :]
                        geoJ[slot_n, 4, :] = S[7, :]
                        geoJ[slot_n, 5, :] = S[8, :]
            for s in range(sub):
                rc = _rk4_substep_nb(
                    x, u, dt, with_jac, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    k1, k2, k3, k4, tmp,
                    A1, A2, A3, A4, B1, B2, B3, B4,
                    Mmat, P2, P3, P4, Q2, Q3, Q4, Ak, Bk
                )
                if rc != 0:
                    return -1, m, s, rc
                for i in range(13):
                    if not math.isfinite(x[i]):
                        return -2, m, s, 0
                if guard_paths:
                    if x[2] < Hmin - 1e-8 or abs(x[6]) > phi_max + 1e-8 or abs(x[7]) > theta_max + 1e-8:
                        return -3, m, s, 0
                if with_jac:
                    Am[:] = Ak @ Am
                    Bm[:] = Ak @ Bm + Bk
                idx += 1
                fine[idx, :] = x
            boundary[m + 1, :] = x
            if with_jac:
                Aall[m, :, :] = Am
                Ball[m, :, :] = Bm
                S[:] = Am @ S
                for j in range(4):
                    col = j * M_total + m
                    for i in range(13):
                        S[i, col] += Bm[i, j]
                pathJ[m + 1, 0, :] = S[2, :]
                pathJ[m + 1, 1, :] = S[6, :]
                pathJ[m + 1, 2, :] = S[7, :]
        return 0, -1, -1, 0

    @njit(cache=True)
    def replay_tail_nb(
        x, tail_U, sub, dt, vi_cache,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max
    ):
        k1 = np.empty(13); k2 = np.empty(13); k3 = np.empty(13); k4 = np.empty(13); tmp = np.empty(13)
        A1 = np.empty((1, 1)); A2 = np.empty((1, 1)); A3 = np.empty((1, 1)); A4 = np.empty((1, 1))
        B1 = np.empty((1, 1)); B2 = np.empty((1, 1)); B3 = np.empty((1, 1)); B4 = np.empty((1, 1))
        Mmat = np.empty((1, 1)); P2 = np.empty((1, 1)); P3 = np.empty((1, 1)); P4 = np.empty((1, 1))
        Q2 = np.empty((1, 1)); Q3 = np.empty((1, 1)); Q4 = np.empty((1, 1))
        Ak = np.empty((1, 1)); Bk = np.empty((1, 1))
        n_seg = len(tail_U)
        for m in range(n_seg):
            u = tail_U[m]
            for _ in range(sub):
                rc = _rk4_substep_nb(
                    x, u, dt, False, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    k1, k2, k3, k4, tmp,
                    A1, A2, A3, A4, B1, B2, B3, B4,
                    Mmat, P2, P3, P4, Q2, Q3, Q4, Ak, Bk
                )
                if rc != 0:
                    return rc
        return 0

    @njit(cache=True)
    def integrate_with_safety_penalty_nb(
        M_total, sub, dt, with_jac,
        Hmin, H_ref, phi_max, theta_max, eta_p,
        x, U, vi_cache,
        boundary, fine, S, geoJ, has_geoJ, slot_map, grad_gamma_f,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max
    ):
        """Integrate 13D BEMT-rigid-body dynamics and accumulate exact fine-grid
        trapezoidal continuous safety penalty Gamma_f, A_r_f, and grad_rho(Gamma_f)
        without rejecting interior safety violations (for Exact Penalty SQP).
        """
        k1 = np.empty(13); k2 = np.empty(13); k3 = np.empty(13); k4 = np.empty(13); tmp = np.empty(13)
        A1 = np.empty((13, 13)); A2 = np.empty((13, 13)); A3 = np.empty((13, 13)); A4 = np.empty((13, 13))
        B1 = np.empty((13, 4)); B2 = np.empty((13, 4)); B3 = np.empty((13, 4)); B4 = np.empty((13, 4))
        Mmat = np.empty((13, 13))
        P2 = np.empty((13, 13)); P3 = np.empty((13, 13)); P4 = np.empty((13, 13))
        Q2 = np.empty((13, 4)); Q3 = np.empty((13, 4)); Q4 = np.empty((13, 4))
        Ak = np.empty((13, 13)); Bk = np.empty((13, 4))
        Am = np.empty((13, 13)); Bm = np.empty((13, 4))
        p_prev = np.empty(13); p_curr = np.empty(4)

        Q_tot = M_total * sub
        T_tot = float(Q_tot) * dt
        inv_T = 1.0 / T_tot
        inv_Href = 1.0 / H_ref
        inv_phi = 1.0 / phi_max
        inv_theta = 1.0 / theta_max

        gamma_f = 0.0
        ar_f = 0.0
        # Initial point q = 0 (weight = 0.5 * dt, S(0) = 0 so zero gradient contribution)
        w0 = 0.5 * dt * inv_T
        r0 = (Hmin - x[2]) * inv_Href - eta_p
        r1 = (x[6] - phi_max) * inv_phi - eta_p
        r2 = (-x[6] - phi_max) * inv_phi - eta_p
        r3 = (x[7] - theta_max) * inv_theta - eta_p
        r4 = (-x[7] - theta_max) * inv_theta - eta_p
        if r0 > 0.0:
            gamma_f += w0 * r0 * r0; ar_f += w0 * r0
        if r1 > 0.0:
            gamma_f += w0 * r1 * r1; ar_f += w0 * r1
        if r2 > 0.0:
            gamma_f += w0 * r2 * r2; ar_f += w0 * r2
        if r3 > 0.0:
            gamma_f += w0 * r3 * r3; ar_f += w0 * r3
        if r4 > 0.0:
            gamma_f += w0 * r4 * r4; ar_f += w0 * r4

        nvar = 4 * M_total
        idx = 0
        for m in range(M_total):
            u = U[m]
            seg_active = False
            if with_jac:
                Am.fill(0.0)
                for i in range(13):
                    Am[i, i] = 1.0
                Bm.fill(0.0)
                p_prev.fill(0.0)
                p_curr.fill(0.0)
                if has_geoJ:
                    slot_n = slot_map[m]
                    if slot_n >= 0:
                        geoJ[slot_n, 0, :] = S[0, :]
                        geoJ[slot_n, 1, :] = S[1, :]
                        geoJ[slot_n, 2, :] = S[2, :]
                        geoJ[slot_n, 3, :] = S[6, :]
                        geoJ[slot_n, 4, :] = S[7, :]
                        geoJ[slot_n, 5, :] = S[8, :]
            for s in range(sub):
                rc = _rk4_substep_nb(
                    x, u, dt, with_jac, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    k1, k2, k3, k4, tmp,
                    A1, A2, A3, A4, B1, B2, B3, B4,
                    Mmat, P2, P3, P4, Q2, Q3, Q4, Ak, Bk
                )
                if rc != 0:
                    return -1, m, s, rc, 0.0, 0.0
                for i in range(13):
                    if not math.isfinite(x[i]):
                        return -2, m, s, 0, 0.0, 0.0
                if with_jac:
                    Am[:] = Ak @ Am
                    Bm[:] = Ak @ Bm + Bk
                idx += 1
                fine[idx, :] = x

                wq = (0.5 * dt if idx == Q_tot else dt) * inv_T
                r0 = (Hmin - x[2]) * inv_Href - eta_p
                r1 = (x[6] - phi_max) * inv_phi - eta_p
                r2 = (-x[6] - phi_max) * inv_phi - eta_p
                r3 = (x[7] - theta_max) * inv_theta - eta_p
                r4 = (-x[7] - theta_max) * inv_theta - eta_p
                if r0 < 0.0: r0 = 0.0
                if r1 < 0.0: r1 = 0.0
                if r2 < 0.0: r2 = 0.0
                if r3 < 0.0: r3 = 0.0
                if r4 < 0.0: r4 = 0.0
                if r0 > 0.0 or r1 > 0.0 or r2 > 0.0 or r3 > 0.0 or r4 > 0.0:
                    gamma_f += wq * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4)
                    ar_f += wq * (r0 + r1 + r2 + r3 + r4)
                    if with_jac:
                        seg_active = True
                        sc2 = 2.0 * wq
                        c2 = sc2 * r0 * (-inv_Href)
                        c6 = sc2 * (r1 - r2) * inv_phi
                        c7 = sc2 * (r3 - r4) * inv_theta
                        for col in range(13):
                            p_prev[col] += c2 * Am[2, col] + c6 * Am[6, col] + c7 * Am[7, col]
                        for col in range(4):
                            p_curr[col] += c2 * Bm[2, col] + c6 * Bm[6, col] + c7 * Bm[7, col]

            boundary[m + 1, :] = x
            if with_jac:
                if seg_active:
                    # S currently holds S(t_m) = S_{m-1}
                    for k_var in range(nvar):
                        acc = 0.0
                        for row in range(13):
                            acc += p_prev[row] * S[row, k_var]
                        grad_gamma_f[k_var] += acc
                    for j in range(4):
                        grad_gamma_f[j * M_total + m] += p_curr[j]
                S[:] = Am @ S
                for j in range(4):
                    col = j * M_total + m
                    for i in range(13):
                        S[i, col] += Bm[i, j]
        return 0, -1, -1, 0, gamma_f, ar_f

    @njit(cache=True)
    def integrate_with_safety_penalty_adjoint_nb(
        M_total, sub, dt, with_jac,
        Hmin, H_ref, phi_max, theta_max, eta_p,
        x, U, vi_cache,
        boundary, fine, Psi_all, Upsilon_all, cx_all, cu_all,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max
    ):
        """Integrate 13D BEMT-rigid-body dynamics and cache per-segment local RK4
        Jacobians (Psi_m, Upsilon_m) and unweighted trapezoidal safety-penalty
        local gradients (cx_m, cu_m) for single-pass discrete adjoint backpropagation.

        Eliminates the global 13 x 4M forward sensitivity matrix S and N x 6 x 4M geoJ.
        """
        k1 = np.empty(13); k2 = np.empty(13); k3 = np.empty(13); k4 = np.empty(13); tmp = np.empty(13)
        A1 = np.empty((13, 13)); A2 = np.empty((13, 13)); A3 = np.empty((13, 13)); A4 = np.empty((13, 13))
        B1 = np.empty((13, 4)); B2 = np.empty((13, 4)); B3 = np.empty((13, 4)); B4 = np.empty((13, 4))
        Mmat = np.empty((13, 13))
        P2 = np.empty((13, 13)); P3 = np.empty((13, 13)); P4 = np.empty((13, 13))
        Q2 = np.empty((13, 4)); Q3 = np.empty((13, 4)); Q4 = np.empty((13, 4))
        Ak = np.empty((13, 13)); Bk = np.empty((13, 4))
        Am = np.empty((13, 13)); Bm = np.empty((13, 4))
        p_prev = np.empty(13); p_curr = np.empty(4)

        Q_tot = M_total * sub
        T_tot = float(Q_tot) * dt
        inv_T = 1.0 / T_tot
        inv_Href = 1.0 / H_ref
        inv_phi = 1.0 / phi_max
        inv_theta = 1.0 / theta_max

        gamma_f = 0.0
        ar_f = 0.0
        # Initial point q = 0 (weight = 0.5 * dt, fixed x_0 so zero control gradient)
        w0 = 0.5 * dt * inv_T
        r0 = (Hmin - x[2]) * inv_Href - eta_p
        r1 = (x[6] - phi_max) * inv_phi - eta_p
        r2 = (-x[6] - phi_max) * inv_phi - eta_p
        r3 = (x[7] - theta_max) * inv_theta - eta_p
        r4 = (-x[7] - theta_max) * inv_theta - eta_p
        if r0 > 0.0:
            gamma_f += w0 * r0 * r0; ar_f += w0 * r0
        if r1 > 0.0:
            gamma_f += w0 * r1 * r1; ar_f += w0 * r1
        if r2 > 0.0:
            gamma_f += w0 * r2 * r2; ar_f += w0 * r2
        if r3 > 0.0:
            gamma_f += w0 * r3 * r3; ar_f += w0 * r3
        if r4 > 0.0:
            gamma_f += w0 * r4 * r4; ar_f += w0 * r4

        idx = 0
        for m in range(M_total):
            u = U[m]
            if with_jac:
                Am.fill(0.0)
                for i in range(13):
                    Am[i, i] = 1.0
                Bm.fill(0.0)
                p_prev.fill(0.0)
                p_curr.fill(0.0)
            for s in range(sub):
                rc = _rk4_substep_nb(
                    x, u, dt, with_jac, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    k1, k2, k3, k4, tmp,
                    A1, A2, A3, A4, B1, B2, B3, B4,
                    Mmat, P2, P3, P4, Q2, Q3, Q4, Ak, Bk
                )
                if rc != 0:
                    return -1, m, s, rc, 0.0, 0.0
                for i in range(13):
                    if not math.isfinite(x[i]):
                        return -2, m, s, 0, 0.0, 0.0
                if with_jac:
                    Am[:] = Ak @ Am
                    Bm[:] = Ak @ Bm + Bk
                idx += 1
                fine[idx, :] = x

                wq = (0.5 * dt if idx == Q_tot else dt) * inv_T
                r0 = (Hmin - x[2]) * inv_Href - eta_p
                r1 = (x[6] - phi_max) * inv_phi - eta_p
                r2 = (-x[6] - phi_max) * inv_phi - eta_p
                r3 = (x[7] - theta_max) * inv_theta - eta_p
                r4 = (-x[7] - theta_max) * inv_theta - eta_p
                if r0 < 0.0: r0 = 0.0
                if r1 < 0.0: r1 = 0.0
                if r2 < 0.0: r2 = 0.0
                if r3 < 0.0: r3 = 0.0
                if r4 < 0.0: r4 = 0.0
                if r0 > 0.0 or r1 > 0.0 or r2 > 0.0 or r3 > 0.0 or r4 > 0.0:
                    gamma_f += wq * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4)
                    ar_f += wq * (r0 + r1 + r2 + r3 + r4)
                    if with_jac:
                        sc2 = 2.0 * wq
                        c2 = sc2 * r0 * (-inv_Href)
                        c6 = sc2 * (r1 - r2) * inv_phi
                        c7 = sc2 * (r3 - r4) * inv_theta
                        for col in range(13):
                            p_prev[col] += c2 * Am[2, col] + c6 * Am[6, col] + c7 * Am[7, col]
                        for col in range(4):
                            p_curr[col] += c2 * Bm[2, col] + c6 * Bm[6, col] + c7 * Bm[7, col]

            boundary[m + 1, :] = x
            if with_jac:
                Psi_all[m, :, :] = Am
                Upsilon_all[m, :, :] = Bm
                cx_all[m, :] = p_prev
                cu_all[m, :] = p_curr
        return 0, -1, -1, 0, gamma_f, ar_f

    @njit(cache=True)
    def integrate_forward_cont_nb(
        M_total, sub, dt,
        Hmin, H_ref, phi_max, theta_max, eta_p,
        x, U, vi_cache,
        boundary, fine,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max
    ):
        """Forward RK4 integration (with_jac=False) saving all fine substep states
        and computing trapezoidal continuous safety penalty Gamma_f and A_r_f
        for Continuous-Time Adjoint backpropagation.
        """
        k1 = np.empty(13); k2 = np.empty(13); k3 = np.empty(13); k4 = np.empty(13); tmp = np.empty(13)
        A1 = np.empty((1, 1)); A2 = np.empty((1, 1)); A3 = np.empty((1, 1)); A4 = np.empty((1, 1))
        B1 = np.empty((1, 1)); B2 = np.empty((1, 1)); B3 = np.empty((1, 1)); B4 = np.empty((1, 1))
        Mmat = np.empty((1, 1)); P2 = np.empty((1, 1)); P3 = np.empty((1, 1)); P4 = np.empty((1, 1))
        Q2 = np.empty((1, 1)); Q3 = np.empty((1, 1)); Q4 = np.empty((1, 1))
        Ak = np.empty((1, 1)); Bk = np.empty((1, 1))

        Q_tot = M_total * sub
        T_tot = float(Q_tot) * dt
        inv_T = 1.0 / T_tot
        inv_Href = 1.0 / H_ref
        inv_phi = 1.0 / phi_max
        inv_theta = 1.0 / theta_max

        gamma_f = 0.0
        ar_f = 0.0
        w0 = 0.5 * dt * inv_T
        r0 = (Hmin - x[2]) * inv_Href - eta_p
        r1 = (x[6] - phi_max) * inv_phi - eta_p
        r2 = (-x[6] - phi_max) * inv_phi - eta_p
        r3 = (x[7] - theta_max) * inv_theta - eta_p
        r4 = (-x[7] - theta_max) * inv_theta - eta_p
        if r0 > 0.0: gamma_f += w0 * r0 * r0; ar_f += w0 * r0
        if r1 > 0.0: gamma_f += w0 * r1 * r1; ar_f += w0 * r1
        if r2 > 0.0: gamma_f += w0 * r2 * r2; ar_f += w0 * r2
        if r3 > 0.0: gamma_f += w0 * r3 * r3; ar_f += w0 * r3
        if r4 > 0.0: gamma_f += w0 * r4 * r4; ar_f += w0 * r4

        idx = 0
        for m in range(M_total):
            u = U[m]
            for s in range(sub):
                rc = _rk4_substep_nb(
                    x, u, dt, False, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    k1, k2, k3, k4, tmp,
                    A1, A2, A3, A4, B1, B2, B3, B4,
                    Mmat, P2, P3, P4, Q2, Q3, Q4, Ak, Bk
                )
                if rc != 0:
                    return -1, m, s, rc, 0.0, 0.0
                for i in range(13):
                    if not math.isfinite(x[i]):
                        return -2, m, s, 0, 0.0, 0.0
                idx += 1
                fine[idx, :] = x

                wq = (0.5 * dt if idx == Q_tot else dt) * inv_T
                r0 = (Hmin - x[2]) * inv_Href - eta_p
                r1 = (x[6] - phi_max) * inv_phi - eta_p
                r2 = (-x[6] - phi_max) * inv_phi - eta_p
                r3 = (x[7] - theta_max) * inv_theta - eta_p
                r4 = (-x[7] - theta_max) * inv_theta - eta_p
                if r0 < 0.0: r0 = 0.0
                if r1 < 0.0: r1 = 0.0
                if r2 < 0.0: r2 = 0.0
                if r3 < 0.0: r3 = 0.0
                if r4 < 0.0: r4 = 0.0
                if r0 > 0.0 or r1 > 0.0 or r2 > 0.0 or r3 > 0.0 or r4 > 0.0:
                    gamma_f += wq * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4)
                    ar_f += wq * (r0 + r1 + r2 + r3 + r4)
            boundary[m + 1, :] = x
        return 0, -1, -1, 0, gamma_f, ar_f

    @njit(cache=True)
    def _safety_grad_nb(x, Hmin, inv_Href, phi_max, inv_phi, theta_max, inv_theta, eta_p, sc2, g_out):
        g_out.fill(0.0)
        r0 = (Hmin - x[2]) * inv_Href - eta_p
        r1 = (x[6] - phi_max) * inv_phi - eta_p
        r2 = (-x[6] - phi_max) * inv_phi - eta_p
        r3 = (x[7] - theta_max) * inv_theta - eta_p
        r4 = (-x[7] - theta_max) * inv_theta - eta_p
        if r0 > 0.0:
            g_out[2] = sc2 * r0 * (-inv_Href)
        if r1 < 0.0: r1 = 0.0
        if r2 < 0.0: r2 = 0.0
        if r1 > 0.0 or r2 > 0.0:
            g_out[6] = sc2 * (r1 - r2) * inv_phi
        if r3 < 0.0: r3 = 0.0
        if r4 < 0.0: r4 = 0.0
        if r3 > 0.0 or r4 > 0.0:
            g_out[7] = sc2 * (r3 - r4) * inv_theta

    @njit(cache=True)
    def integrate_backward_cont_adjoint_nb(
        M_total, sub, dt,
        Hmin, H_ref, phi_max, theta_max, eta_p, a_weight,
        U, fine, grad_xM_Phi_T, b_nodes,
        grad_U_out, with_term_jac, Lam_T, grad_U_term_out,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm,
        mass, g, Cr, J, arm, Jm, Ctau, omega_max
    ):
        """Backward RK4 integration of the continuous-time adjoint ODE
        -d(lam)/dt = A_f(t)^T lam + grad_x L(x(t), zeta)
        with internal SINR node jumps lam(t_m^-) = lam(t_m^+) + b_m,
        cubic Hermite midpoint trajectory reconstruction, and consistent 4th-order
        control-gradient quadrature g_m = int_{t_{m-1}}^{t_m} B_f(t)^T lam(t) dt.

        Optionally propagates the 4-column terminal constraint adjoint Lam(t)
        sharing the same BEMT/rigid-body Jacobian evaluations at no extra BEMT cost.
        """
        T_tot = float(M_total * sub) * dt
        sc2 = 2.0 * a_weight / T_tot
        inv_Href = 1.0 / H_ref
        inv_phi = 1.0 / phi_max
        inv_theta = 1.0 / theta_max
        h2 = 0.5 * dt
        h6 = dt / 6.0
        h8 = dt / 8.0

        vi_cache = np.full(4, hover_vi, dtype=np.float64)
        lam = np.empty(13); lam[:] = grad_xM_Phi_T + b_nodes[M_total]
        Lam = np.empty((13, 4))
        if with_term_jac:
            Lam[:] = Lam_T

        f_r = np.empty(13); f_m = np.empty(13); f_l = np.empty(13)
        A_r = np.empty((13, 13)); A_m = np.empty((13, 13)); A_l = np.empty((13, 13))
        B_r = np.empty((13, 4)); B_m = np.empty((13, 4)); B_l = np.empty((13, 4))
        gL_r = np.empty(13); gL_m = np.empty(13); gL_l = np.empty(13)
        x_mid = np.empty(13)

        k1 = np.empty(13); k2 = np.empty(13); k3 = np.empty(13); k4 = np.empty(13)
        l2 = np.empty(13); l3 = np.empty(13); l4 = np.empty(13)
        g_m = np.empty(4)

        K1 = np.empty((13, 4)); K2 = np.empty((13, 4)); K3 = np.empty((13, 4)); K4 = np.empty((13, 4))
        L2 = np.empty((13, 4)); L3 = np.empty((13, 4)); L4 = np.empty((13, 4))
        G_term = np.empty((4, 4))

        for m in range(M_total - 1, -1, -1):
            u = U[m]
            g_m.fill(0.0)
            if with_term_jac:
                G_term.fill(0.0)

            j_end = (m + 1) * sub
            rc = _flight_rhs_nb(
                fine[j_end], u, True, vi_cache,
                r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                f_r, A_r, B_r
            )
            if rc != 0:
                return rc
            _safety_grad_nb(fine[j_end], Hmin, inv_Href, phi_max, inv_phi, theta_max, inv_theta, eta_p, sc2, gL_r)

            for s in range(sub - 1, -1, -1):
                j0 = m * sub + s
                j1 = j0 + 1
                x0 = fine[j0]
                x1 = fine[j1]

                rc = _flight_rhs_nb(
                    x0, u, True, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    f_l, A_l, B_l
                )
                if rc != 0:
                    return rc
                _safety_grad_nb(x0, Hmin, inv_Href, phi_max, inv_phi, theta_max, inv_theta, eta_p, sc2, gL_l)

                for i in range(13):
                    x_mid[i] = 0.5 * (x0[i] + x1[i]) + h8 * (f_l[i] - f_r[i])

                rc = _flight_rhs_nb(
                    x_mid, u, True, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    f_m, A_m, B_m
                )
                if rc != 0:
                    return rc
                _safety_grad_nb(x_mid, Hmin, inv_Href, phi_max, inv_phi, theta_max, inv_theta, eta_p, sc2, gL_m)

                # Backward RK4 step for 13-D adjoint vector lam
                for i in range(13):
                    acc = gL_r[i]
                    for j in range(13):
                        acc += A_r[j, i] * lam[j]
                    k1[i] = acc
                    l2[i] = lam[i] + h2 * acc
                for i in range(13):
                    acc = gL_m[i]
                    for j in range(13):
                        acc += A_m[j, i] * l2[j]
                    k2[i] = acc
                    l3[i] = lam[i] + h2 * acc
                for i in range(13):
                    acc = gL_m[i]
                    for j in range(13):
                        acc += A_m[j, i] * l3[j]
                    k3[i] = acc
                    l4[i] = lam[i] + dt * acc
                for i in range(13):
                    acc = gL_l[i]
                    for j in range(13):
                        acc += A_l[j, i] * l4[j]
                    k4[i] = acc

                for c in range(4):
                    q1 = 0.0; q2 = 0.0; q3 = 0.0; q4 = 0.0
                    for j in range(13):
                        q1 += B_r[j, c] * lam[j]
                        q2 += B_m[j, c] * l2[j]
                        q3 += B_m[j, c] * l3[j]
                        q4 += B_l[j, c] * l4[j]
                    g_m[c] += h6 * (q1 + 2.0 * q2 + 2.0 * q3 + q4)

                for i in range(13):
                    lam[i] += h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])

                if with_term_jac:
                    for col in range(4):
                        for i in range(13):
                            acc = 0.0
                            for j in range(13):
                                acc += A_r[j, i] * Lam[j, col]
                            K1[i, col] = acc
                            L2[i, col] = Lam[i, col] + h2 * acc
                        for i in range(13):
                            acc = 0.0
                            for j in range(13):
                                acc += A_m[j, i] * L2[j, col]
                            K2[i, col] = acc
                            L3[i, col] = Lam[i, col] + h2 * acc
                        for i in range(13):
                            acc = 0.0
                            for j in range(13):
                                acc += A_m[j, i] * L3[j, col]
                            K3[i, col] = acc
                            L4[i, col] = Lam[i, col] + dt * acc
                        for i in range(13):
                            acc = 0.0
                            for j in range(13):
                                acc += A_l[j, i] * L4[j, col]
                            K4[i, col] = acc
                        for c in range(4):
                            q1 = 0.0; q2 = 0.0; q3 = 0.0; q4 = 0.0
                            for j in range(13):
                                q1 += B_r[j, c] * Lam[j, col]
                                q2 += B_m[j, c] * L2[j, col]
                                q3 += B_m[j, c] * L3[j, col]
                                q4 += B_l[j, c] * L4[j, col]
                            G_term[c, col] += h6 * (q1 + 2.0 * q2 + 2.0 * q3 + q4)
                        for i in range(13):
                            Lam[i, col] += h6 * (K1[i, col] + 2.0 * K2[i, col] + 2.0 * K3[i, col] + K4[i, col])

                # Shift left state derivatives to right of next substep
                for i in range(13):
                    f_r[i] = f_l[i]
                    gL_r[i] = gL_l[i]
                    for j in range(13):
                        A_r[i, j] = A_l[i, j]
                    for c in range(4):
                        B_r[i, c] = B_l[i, c]

            for c in range(4):
                grad_U_out[m, c] = g_m[c]
            if with_term_jac:
                for c in range(4):
                    for col in range(4):
                        grad_U_term_out[m, c, col] = G_term[c, col]
            if m > 0:
                for i in range(13):
                    lam[i] += b_nodes[m, i]
        return 0


    @njit(cache=True)
    def integrate_backward_cont_multi_nb(
        M_total, sub, dt,
        Hmin, H_ref, phi_max, theta_max, eta_p, a_weight,
        U, fine, grad_xM_Phi_T, b_nodes,
        grad_U_out,
        n_cols, Lam_T_mat, b_nodes_mat, col_active_node, grad_U_cols_out,
        r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
        kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
    ):
        """Fused single-pass continuous-time adjoint integration for objective col + n_cols constraints.

        Each constraint column `col` in 0..n_cols-1 starts at `Lam_T_mat[:, col] + b_nodes_mat[M_total, :, col]`
        and receives node jumps `b_nodes_mat[m, :, col]` at boundaries `m > 0`, skipping segments `m >= col_active_node[col]`.
        """
        T_tot = float(M_total * sub) * dt
        sc2 = 2.0 * a_weight / T_tot
        inv_Href = 1.0 / H_ref
        inv_phi = 1.0 / phi_max
        inv_theta = 1.0 / theta_max
        h2 = 0.5 * dt
        h6 = dt / 6.0
        h8 = dt / 8.0

        vi_cache = np.full(4, hover_vi, dtype=np.float64)
        lam = np.empty(13)
        lam[:] = grad_xM_Phi_T + b_nodes[M_total]
        Lam = np.empty((13, n_cols))
        for col in range(n_cols):
            for i in range(13):
                Lam[i, col] = Lam_T_mat[i, col] + b_nodes_mat[M_total, i, col]

        f_r = np.empty(13); f_m = np.empty(13); f_l = np.empty(13)
        A_r = np.empty((13, 13)); A_m = np.empty((13, 13)); A_l = np.empty((13, 13))
        B_r = np.empty((13, 4)); B_m = np.empty((13, 4)); B_l = np.empty((13, 4))
        gL_r = np.empty(13); gL_m = np.empty(13); gL_l = np.empty(13)
        x_mid = np.empty(13)

        k1 = np.empty(13); k2 = np.empty(13); k3 = np.empty(13); k4 = np.empty(13)
        l2 = np.empty(13); l3 = np.empty(13); l4 = np.empty(13)
        g_m = np.empty(4)

        K1 = np.empty(13); K2 = np.empty(13); K3 = np.empty(13); K4 = np.empty(13)
        L2 = np.empty(13); L3 = np.empty(13); L4 = np.empty(13)
        G_cols = np.empty((4, n_cols))

        grad_U_cols_out.fill(0.0)

        for m in range(M_total - 1, -1, -1):
            u = U[m]
            g_m.fill(0.0)
            G_cols.fill(0.0)

            j_end = (m + 1) * sub
            rc = _flight_rhs_nb(
                fine[j_end], u, True, vi_cache,
                r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                f_r, A_r, B_r
            )
            if rc != 0:
                return rc
            _safety_grad_nb(fine[j_end], Hmin, inv_Href, phi_max, inv_phi, theta_max, inv_theta, eta_p, sc2, gL_r)

            for s in range(sub - 1, -1, -1):
                j0 = m * sub + s
                j1 = j0 + 1
                x0 = fine[j0]
                x1 = fine[j1]

                rc = _flight_rhs_nb(
                    x0, u, True, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    f_l, A_l, B_l
                )
                if rc != 0:
                    return rc
                _safety_grad_nb(x0, Hmin, inv_Href, phi_max, inv_phi, theta_max, inv_theta, eta_p, sc2, gL_l)

                for i in range(13):
                    x_mid[i] = 0.5 * (x0[i] + x1[i]) + h8 * (f_l[i] - f_r[i])

                rc = _flight_rhs_nb(
                    x_mid, u, True, vi_cache,
                    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
                    kF, kQ, Ktau, I0, KV, Rm, mass, g, Cr, J, arm, Jm, Ctau, omega_max,
                    f_m, A_m, B_m
                )
                if rc != 0:
                    return rc
                _safety_grad_nb(x_mid, Hmin, inv_Href, phi_max, inv_phi, theta_max, inv_theta, eta_p, sc2, gL_m)

                # Column 0: augmented objective adjoint
                for i in range(13):
                    acc = gL_r[i]
                    for j in range(13):
                        acc += A_r[j, i] * lam[j]
                    k1[i] = acc
                    l2[i] = lam[i] + h2 * acc
                for i in range(13):
                    acc = gL_m[i]
                    for j in range(13):
                        acc += A_m[j, i] * l2[j]
                    k2[i] = acc
                    l3[i] = lam[i] + h2 * acc
                for i in range(13):
                    acc = gL_m[i]
                    for j in range(13):
                        acc += A_m[j, i] * l3[j]
                    k3[i] = acc
                    l4[i] = lam[i] + dt * acc
                for i in range(13):
                    acc = gL_l[i]
                    for j in range(13):
                        acc += A_l[j, i] * l4[j]
                    k4[i] = acc
                for c in range(4):
                    q1 = 0.0; q2 = 0.0; q3 = 0.0; q4 = 0.0
                    for j in range(13):
                        q1 += B_r[j, c] * lam[j]
                        q2 += B_m[j, c] * l2[j]
                        q3 += B_m[j, c] * l3[j]
                        q4 += B_l[j, c] * l4[j]
                    g_m[c] += h6 * (q1 + 2.0 * q2 + 2.0 * q3 + q4)
                for i in range(13):
                    lam[i] += h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])

                # Constraint columns (only active when m < col_active_node[col])
                for col in range(n_cols):
                    if m >= col_active_node[col]:
                        continue
                    for i in range(13):
                        acc = 0.0
                        for j in range(13):
                            acc += A_r[j, i] * Lam[j, col]
                        K1[i] = acc
                        L2[i] = Lam[i, col] + h2 * acc
                    for i in range(13):
                        acc = 0.0
                        for j in range(13):
                            acc += A_m[j, i] * L2[j]
                        K2[i] = acc
                        L3[i] = Lam[i, col] + h2 * acc
                    for i in range(13):
                        acc = 0.0
                        for j in range(13):
                            acc += A_m[j, i] * L3[j]
                        K3[i] = acc
                        L4[i] = Lam[i, col] + dt * acc
                    for i in range(13):
                        acc = 0.0
                        for j in range(13):
                            acc += A_l[j, i] * L4[j]
                        K4[i] = acc
                    for c in range(4):
                        q1 = 0.0; q2 = 0.0; q3 = 0.0; q4 = 0.0
                        for j in range(13):
                            q1 += B_r[j, c] * Lam[j, col]
                            q2 += B_m[j, c] * L2[j]
                            q3 += B_m[j, c] * L3[j]
                            q4 += B_l[j, c] * L4[j]
                        G_cols[c, col] += h6 * (q1 + 2.0 * q2 + 2.0 * q3 + q4)
                    for i in range(13):
                        Lam[i, col] += h6 * (K1[i] + 2.0 * K2[i] + 2.0 * K3[i] + K4[i])

                for i in range(13):
                    f_r[i] = f_l[i]
                    gL_r[i] = gL_l[i]
                    for j in range(13):
                        A_r[i, j] = A_l[i, j]
                    for c in range(4):
                        B_r[i, c] = B_l[i, c]

            for c in range(4):
                grad_U_out[m, c] = g_m[c]
            for col in range(n_cols):
                if m < col_active_node[col]:
                    for c in range(4):
                        grad_U_cols_out[m, c, col] = G_cols[c, col]
            if m > 0:
                for i in range(13):
                    lam[i] += b_nodes[m, i]
                for col in range(n_cols):
                    if m <= col_active_node[col]:
                        for i in range(13):
                            Lam[i, col] += b_nodes_mat[m, i, col]
        return 0
else:
    integrate_segments_nb = None
    integrate_with_safety_penalty_nb = None
    integrate_with_safety_penalty_adjoint_nb = None
    integrate_forward_cont_nb = None
    integrate_backward_cont_adjoint_nb = None
    integrate_backward_cont_multi_nb = None
    replay_tail_nb = None
