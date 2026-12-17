"""Continuous per-slot SINR value and analytic derivative on 3x3 half-wavelength arrays."""
from __future__ import annotations
from beams import *
from numba import njit
from p2._numba_flight import _flight_rhs_nb,_safety_grad_nb
from p2.flight import CandidateRejected
def link_args(model):
    p=model.plan
    assert model.p['alpha']==2 and model.p['spacing']==.5 and np.prod(model.p['Mt_xy'])==9
    scale=np.r_[np.sqrt(model.beta)*model.p['d0']/model.sigma_c,
       np.sqrt(model.pref*9*np.array(model.p['rcs']))/model.sigma_s]
    return (np.array([model.sc['bs'],*model.sc['targets']],float),scale,
       np.stack([p.delta_c.astype(int)-1,p.sense_target+1],1)*np.array([1,1])+
       np.stack([np.zeros(len(p.times),int),-1*(p.sense_target<0)],1),
       np.stack([p.w_c,p.w_s],1),np.stack([model.gamma_c_req,model.gamma_s_req],1))

@njit(cache=True)
def point(x,n,a,xyz,scale,ids,w,req,out):
    k=ids[n,a]
    if k<0:return 1e9
    dx=xyz[k,0]-x[0];dy=xyz[k,1]-x[1];dz=xyz[k,2]-x[2]
    d=np.sqrt(dx*dx+dy*dy+dz*dz)
    dx/=d;dy/=d;dz/=d
    cp=np.cos(x[6]);sp=np.sin(x[6]);ct=np.cos(x[7]);st=np.sin(x[7]);cy=np.cos(x[8]);sy=np.sin(x[8])
    X=cy*dx+sy*dy;Y=-sy*dx+cy*dy
    u=ct*X-st*dz;Z=st*X+ct*dz;v=cp*Y+sp*Z
    exponent=1 if k==0 else 2
    amp=scale[k]/d**exponent
    A=B=Au=Av=Bu=Bv=0j
    for i in range(9):
        q=i%3;r=i//3
        e=amp*np.exp(1j*np.pi*(q*u+r*v))
        s=e*w[n,a,i];b=e*w[n,1-a,i]
        A+=s;B+=b;Au+=q*s;Av+=r*s;Bu+=q*b;Bv+=r*b
    I=1+abs(B)**2
    g=abs(A)**2/I
    f=2/(I*req[n,a])
    gu=-np.pi*f*(A.conjugate()*Au-g*B.conjugate()*Bu).imag
    gv=-np.pi*f*(A.conjugate()*Av-g*B.conjugate()*Bv).imag
    gx=gu*ct+gv*sp*st;gy=gv*cp;gz=-gu*st+gv*sp*ct
    h=gu*u+gv*v+exponent*f*g
    out[0]=(h*dx-cy*gx+sy*gy)/d
    out[1]=(h*dy-sy*gx-cy*gy)/d
    out[2]=(h*dz-gz)/d
    out[3]=gv*(-sp*Y+cp*Z)
    out[4]=-gu*Z+gv*sp*u
    out[5]=gx*Y-gy*X
    return g/req[n,a]
@njit(cache=True)
def grid(fine,J,args):
    N=(len(fine)-1)//J
    values=np.empty((N,J+1,2))
    jac=np.zeros((N,J+1,2,6))
    for n in range(N):
        for j in range(J+1):
            for a in range(2):
                values[n,j,a]=point(fine[n*J+j],n,a,*args,jac[n,j,a])
    return values,jac
@njit(cache=True)
def add_source(x,n,args,eta,weight,grad):
    buf=np.zeros(6)
    for a in range(2):
        v=point(x,n,a,*args,buf)
        c=-2*weight*max(0.,1-v-eta)
        for i in range(3):
            grad[i]+=c*buf[i]
            grad[i+6]+=c*buf[i+3]
@njit(cache=True)
def integrate_backward_cont_adjoint_nb(
    M_total, sub, dt,
    Hmin, H_ref, phi_max, theta_max, eta_p, a_weight,
    U, fine, grad_xM_Phi_T, links,
    grad_U_out, with_term_jac, Lam_T, grad_U_term_out,
    r, theta, cL0, cD0, two_rho_A, vi_max, scan_n, root_tol, hover_vi,
    kF, kQ, Ktau, I0, KV, Rm,
    mass, g, Cr, J, arm, Jm, Ctau, omega_max
):
    """Backward RK4 integration of the continuous-time adjoint ODE
    -d(lam)/dt = A_f(t)^T lam + grad_x L(x(t), zeta)
    with continuous link cost and no node jumps,
    cubic Hermite midpoint trajectory reconstruction, and consistent 4th-order
    control-gradient quadrature g_m = int_{t_{m-1}}^{t_m} B_f(t)^T lam(t) dt.

    Optionally propagates the 4-column terminal constraint adjoint Lam(t)
    sharing the same BEMT/rigid-body Jacobian evaluations at no extra BEMT cost.
    """
    T_tot = float(M_total * sub) * dt
    link_weight = a_weight / T_tot
    sc2 = 2.0 * link_weight
    inv_Href = 1.0 / H_ref
    inv_phi = 1.0 / phi_max
    inv_theta = 1.0 / theta_max
    h2 = 0.5 * dt
    h6 = dt / 6.0
    h8 = dt / 8.0

    vi_cache = np.full(4, hover_vi, dtype=np.float64)
    lam = np.empty(13); lam[:] = grad_xM_Phi_T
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
        add_source(fine[j_end],m,links,eta_p,link_weight,gL_r)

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
            add_source(x0,m,links,eta_p,link_weight,gL_l)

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
            add_source(x_mid,m,links,eta_p,link_weight,gL_m)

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
    return 0
def run_backward_cont_adjoint(
    self,
    U: np.ndarray,
    fine: np.ndarray,
    grad_xM_Phi_T: np.ndarray,
    b_nodes: np.ndarray,
    *,
    eta_p: float = 0.0,
    H_ref: float | None = None,
    a_weight: float = 1.0,
    term_Lam_T: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Backward RK4 integration of the continuous-time adjoint ODE with
    continuous link forcing and optional 4-column terminal constraint adjoint.
    """
    U_c = np.ascontiguousarray(U, dtype=float)
    fine_c = np.ascontiguousarray(fine, dtype=float)
    gPhi_c = np.ascontiguousarray(grad_xM_Phi_T, dtype=float)
    bn_c = b_nodes
    fcfg = self.cfg['flight']
    Hmin = float(fcfg['Hmin'])
    Href = float(H_ref) if H_ref is not None else max(Hmin, 1.0)
    phi_max = float(fcfg['phi_max'])
    theta_max = float(fcfg['theta_max'])

    with_term = term_Lam_T is not None
    Lam_T_c = np.ascontiguousarray(term_Lam_T, dtype=float) if with_term else np.zeros((1, 1), dtype=float)
    grad_U_out = np.zeros((self.M, 4), dtype=float)
    grad_U_term_out = np.zeros((self.M, 4, 4), dtype=float) if with_term else np.zeros((1, 1, 1), dtype=float)

    if self._can_use_numba():
        bemt = self.flight.bemt; mot = bemt.motor
        rc = integrate_backward_cont_adjoint_nb(
            self.M, self.sub, float(self.dt),
            Hmin, Href, phi_max, theta_max, float(eta_p), float(a_weight),
            U_c, fine_c, gPhi_c, bn_c,
            grad_U_out, bool(with_term), Lam_T_c, grad_U_term_out,
            bemt.r, bemt.theta, bemt._cl0, bemt._c0, bemt._2rhoA,
            float(bemt.b['vi_max']), int(bemt.b['scan_n']), float(bemt.b['root_tol']), float(bemt.hover_vi),
            float(bemt.kF), float(bemt.kQ),
            float(mot['Ktau']), float(mot['I0']), float(mot['KV']), float(mot['Rm']),
            float(fcfg['mass']), float(fcfg['g']),
            self._Cr, self._J, float(fcfg['arm']), float(fcfg['Jm']), self._Ctau, float(fcfg['omega_max']),
        )
        if rc != 0:
            raise CandidateRejected(f'Continuous adjoint backward BEMT failure: rc={rc}')
        return grad_U_out, (grad_U_term_out if with_term else None)
