"""Continuous-adjoint penalty SQP with sparse linear state increments and feedback rollout.

The nonlinear decision is (r, zeta). State increments in the QP are auxiliary
variables determined by the local RK4 Jacobians. No cone for terminal speed.
"""
from copy import deepcopy
from itertools import product
import time

import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.spatial import ConvexHull

from .flight import Integrator, MIX, replay_tail, CandidateRejected
from .exact_penalty_sqp import (ExactPenaltyEvaluator, GEOM_STATE_IDX, PenaltyParams,
                                sample_node_indices, extract_geometry, u_to_r, validate_original)
from .fixed_beam import FixedBeamISAC, FixedP1WithBeams
from .tr_sqp import EndpointRestoration


def speed_facets():
    # Inscribed polyhedron; each vertex has unit norm. Audit the original norm separately.
    points = np.array(list(product(range(-2, 3), repeat=3)), float)
    points = points[np.max(abs(points), axis=1) == 2]
    points /= np.linalg.norm(points, axis=1)[:, None]
    return np.unique(ConvexHull(points).equations.round(12), axis=0)


def feedback(A, B):
    """Finite-horizon LQR tracking of the linearized step, in scaled units."""
    Q = np.diag([4.,4.,12., 2.,2.,2., 1.,1.,1., .1,.1,.1])
    P = Q.copy()
    P[:6,:6] *= 1e6
    K = np.empty((len(A),4,12))
    for m in reversed(range(len(A))):
        BT = B[m].T @ P
        K[m] = -np.linalg.solve(np.eye(4)*.01 + BT @ B[m], BT @ A[m])
        closed = A[m] + B[m] @ K[m]
        P = Q + closed.T @ P @ closed + .01 * K[m].T @ K[m]
    return K


class SparseSQP:
    objective_mode = "E_PROP_ONLY_SPARSE_SQP"
    speed_fraction = .999
    link_buffer = .001
    # Preconditioning of local increments, in physical units.
    xs = np.array([5.,5.,2., 1.,1.,.5, .05,.05,.05, .05,.05,.05])
    us = np.array([25000.,120.,120.,100.])

    def __init__(self, cfg, plan_csv, *, beams_npz=None, progress_log=None):
        self.cfg = cfg
        self.integ = Integrator(cfg)
        self.plan = FixedP1WithBeams(plan_csv, cfg, beams_npz=beams_npz)
        self.isac = FixedBeamISAC(cfg, self.plan)
        self.p = PenaltyParams.from_cfg(cfg)
        self.p.speed_tol_mps = min(self.p.speed_tol_mps, 1e-8)
        self.ev = ExactPenaltyEvaluator(cfg,self.integ,self.isac,self.p,grad_mode="continuous_adjoint")
        self.M = self.ev.M
        self.nodes = sample_node_indices(cfg)
        if not np.allclose(self.nodes*cfg['p2']['dt_control'], self.plan.times, atol=1e-7, rtol=0):
            raise ValueError("P1 slot starts do not coincide with P2 nodes")
        self.progress_log = progress_log
        self.facets = speed_facets()
        self.mix = MIX * self.us / self.ev.omega_max**2

    def geometry(self, rep):
        return extract_geometry(rep, self.cfg)

    def audit(self, rep, fb_eval=None):
        return validate_original(rep.controls,self.integ,self.isac,self.cfg,self.p,rep=rep,fb_eval=fb_eval)[0]

    def _linearization(self, U):
        _,_,_,seg = self.integ.run_with_safety_penalty_adjoint(U, with_jac=True)
        A = seg.Psi[:,:12,:12]*self.xs/self.xs[:,None]
        B = seg.Upsilon[:,:12,:]*self.us/self.xs[:,None]
        return A,B

    def _qp(self, data, gradient, A, B, mu, trust, buffers):
        M, xs, p = self.M, self.xs, self.p
        x, fb, zeta = data['rep'].boundary, data['fb'], data['zeta']
        # y = [scaled dx_1,...,dx_M, scaled du_0,...,du_(M-1), dzeta/zeta].
        n = 16*M+1
        ix = sp.eye(n,format='csr')
        X, D = ix[:12*M], ix[12*M:-1]
        dyn = X - sp.block_diag(B,format='csr') @ D
        if M > 1:
            dyn -= sp.vstack([sp.csr_matrix((12,n)),sp.block_diag(A[1:]) @ X[:-12]])
        eq = sp.vstack([dyn,X[-12:-9]])
        beq = np.r_[np.zeros(12*M), (self.ev.qe-x[-1,:3])/xs[:3]]
        # Positive diagonal metric on increments only. No smoothing cost in the objective.
        g = np.zeros(n)
        g[12*M:-1] = (gradient[:-1].reshape(M,4) @ self.mix).ravel()
        g[-1] = gradient[-1]*zeta
        g *= self.ev.Emax
        h = np.r_[np.tile([.015,.015,.02, 4.,4.,1., 2.,2.,.04, .4,.4,.04],M),
                  np.tile([.32,.05,.05,.02],M),
                  max(.00001,self.ev.Emax*(mu*p.theta_p*(p.theta_p-1)*zeta**p.theta_p +
                       p.kappa*(p.kappa+1)*zeta**(-p.kappa)*data['V']))]
        hi = np.tile([2,2,2, 2,2,2, 1,1,1, 2,2,2],(M,1))*trust
        lo = -hi.copy()
        f = self.cfg['flight']
        height = x[1:,2]-f['Hmin']
        # Leave clearance for sub-second dips. Do not force the terminal target up.
        guard = np.minimum(.025,height + .2*trust)
        guard[-1] = 0.
        lo[:,2] = np.maximum(lo[:,2],(guard-height)/xs[2])
        for k,key in [(6,'phi_max'),(7,'theta_max')]:
            hi[:,k] = np.minimum(hi[:,k],(f[key]-x[1:,k])/xs[k])
            lo[:,k] = np.maximum(lo[:,k],(-f[key]-x[1:,k])/xs[k])
        box = np.full(4*M,2*trust)
        rows = [ix,-ix]
        rhs = [np.r_[hi.ravel(),box,min(1.,p.zeta_max/zeta-1)],
               np.r_[-lo.ravel(),box,1-p.zeta_min/zeta]]
        rot = sp.kron(sp.eye(M),self.mix,format='csr') @ D
        r = u_to_r(data['U'],self.ev.omega_max).ravel()
        rows.extend([rot,-rot])
        rhs.extend([1-r,r-p.r_min])
        a = self.facets[:,:3]
        rows.append(sp.csr_matrix(a*xs[3:6]) @ X[-9:-6])
        rhs.append(-self.facets[:,3]*self.ev.v_T_max*self.speed_fraction - a @ x[-1,3:6])
        # All active links, including multiple links at a node. x_0 is fixed.
        for i,(active,val,req,jac) in enumerate([
                (fb.comm_active,fb.gamma_c,fb.gamma_c_req,fb.grad_z_c),
                (fb.sense_active,fb.gamma_s,fb.gamma_s_req,fb.grad_z_s)]):
            ids = np.flatnonzero(active & (self.nodes>0))
            if not ids.size:
                continue
            margin = val[ids]/req[ids]-1
            cols = (self.nodes[ids,None]-1)*12+GEOM_STATE_IDX
            vals = -jac[ids]*xs[GEOM_STATE_IDX]/req[ids,None]
            rows.append(sp.coo_matrix((vals.ravel(),(np.repeat(np.arange(len(ids)),6),cols.ravel())),
                                      shape=(len(ids),n)))
            rhs.append(margin-np.minimum(.8*np.maximum(margin,0.)+.001*trust,buffers[i,ids]))
        mat = sp.vstack([eq,*rows],format='csc')
        b = np.concatenate([beq,*rhs])
        cones = [clarabel.ZeroConeT(len(beq)),clarabel.NonnegativeConeT(len(b)-len(beq))]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = int(self.cfg['p2'].get('clarabel_max_iter',200))
        settings.tol_gap_rel = 1e-9
        H,g,mat = self._metric(h,g,mat,data)
        sol = clarabel.DefaultSolver(H,g,mat,b,cones,settings).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):
            return None,str(sol.status)
        y = np.asarray(sol.x)[:n]
        return (y[:12*M].reshape(M,12),y[12*M:-1].reshape(M,4),y[-1],float(g[:n]@y)),str(sol.status)

    def _metric(self,h,g,mat,data):
        return sp.diags(h,format='csc'),g,mat

    def _rollout(self, data, step, K, alpha):
        dx,du,dz,_ = step
        target = data['rep'].boundary[:,:12].copy()
        target[1:] += alpha*dx*self.xs
        U = data['U'] + alpha*du*self.us
        state = self.integ.start()
        for m in range(self.M):
            U[m] += self.us*(K[m] @ ((state[:12]-target[m])/self.xs))
            state = replay_tail(self.integ,state,U[m:m+1])
        z = np.clip(data['zeta']*(1+alpha*dz),self.p.zeta_min,self.p.zeta_max)
        r = u_to_r(U,self.ev.omega_max)
        if np.any(r<self.p.r_min) or np.any(r>1):
            raise CandidateRejected("feedback exceeded rotor bounds")
        return np.r_[r.ravel(),z]

    def run(self,U_init,max_outer_iters=None,*,sqp_max_iter=None,baseline_rep=None,baseline_eval=None):
        t0 = time.perf_counter()
        p = self.p
        num = int(sqp_max_iter or self.cfg['p2'].get('sparse_inner_iters',10))
        stages = min(int(max_outer_iters or p.O_max),p.O_max)
        baseline,rep,_ = validate_original(U_init,self.integ,self.isac,self.cfg,p)
        raw = baseline
        if rep is not None and not (baseline['pos_ok'] and baseline['vel_ok']):
            U_init,_ = EndpointRestoration(self.cfg,self.integ)._endpoint_repair(
                U_init,max_iters=15,rep0=rep,tol_m=p.endpoint_tol_m)
            baseline,rep,_ = validate_original(U_init,self.integ,self.isac,self.cfg,p)
        if not baseline['feasible']:
            raise ValueError(f"Sparse SQP requires an audited feasible seed: {baseline}")
        y = np.r_[u_to_r(U_init,self.ev.omega_max).ravel(),np.clip(p.zeta0,p.zeta_min,p.zeta_max)]
        archive = [(rep.Eprop,U_init.copy())]
        history = []
        trust = 1.
        buffers = np.full((2,len(self.nodes)),self.link_buffer)
        mu = p.mu0
        for stage in range(stages):
            for it in range(num):
                q,grad,data = self.ev.evaluate(y,mu)
                if data['bemt_failed']:
                    raise RuntimeError(data['error'])
                A,B = self._linearization(data['U'])
                K = feedback(A,B)
                step,status = self._qp(data,grad,A,B,mu,trust,buffers)
                rec = dict(stage=stage,iteration=it,mu=mu,trust=trust,zeta=float(y[-1]),
                           E_prop_J=data['E_prop_J'],qp=status,accepted=False,alpha=0.)
                history.append(rec)
                if step is None:
                    break
                rec['slope_J'] = step[-1]
                for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
                    try:
                        yc = self._rollout(data,step,K,alpha)
                        qc,_,trial = self.ev.evaluate(yc,mu,need_grad=False)
                    except (CandidateRejected,RuntimeError,ValueError):
                        continue
                    if trial['bemt_failed']:
                        continue
                    audit = self.audit(trial['rep'],trial['fb'])
                    if not audit['sinr_ok']:
                        fb = trial['fb']
                        for i,(active,val,req) in enumerate([
                                (fb.comm_active,fb.gamma_c,fb.gamma_c_req),
                                (fb.sense_active,fb.gamma_s,fb.gamma_s_req)]):
                            bad = active & (val<req)
                            buffers[i,bad] = np.maximum(buffers[i,bad],1.2*(1-val[bad]/req[bad]))
                    if not audit['feasible'] or audit['max_sinr_rel_violation']>0 or qc >= q + 1e-4*alpha*min(0.,step[-1])/self.ev.Emax:
                        rec['reject'] = [k for k,v in audit['checks'].items() if not v] or ['merit']
                        continue
                    y = yc
                    archive.append((trial['E_prop_J'],trial['U'].copy()))
                    rec.update(accepted=True,alpha=alpha,E_new_J=trial['E_prop_J'])
                    break
                print(f"[sparse] {stage}.{it} {rec}",flush=True)
                if self.progress_log:
                    import json
                    with open(self.progress_log,'a',encoding='utf8') as log:
                        log.write(json.dumps(rec)+'\n')
                trust = np.clip(trust*(1.35 if rec['alpha']>=.5 else .5),.01,1.5)
                if not rec['accepted'] and trust<=.01:
                    break
                if rec['accepted'] and abs(step[-1]) < p.improve_tol_J:
                    break
            if mu >= p.mu_max:
                break
            mu = min(p.mu_max,mu*p.mu_factor)
        U,final,rep,fine,extra = self._select(archive,baseline)
        drop = baseline['E_prop_J']-final['E_prop_J']
        result = dict(status="IMPROVED_FEASIBLE" if drop>p.improve_tol_J else "NO_IMPROVEMENT_FEASIBLE",
                      solver="SPARSE_SQP",raw_seed=raw,baseline=baseline,final=final,refined=fine,
                      refined_grid_verified=True,history=history,accepted=len(archive)-1,
                      E_prop_improvement_J=drop,elapsed_s=time.perf_counter()-t0)
        result.update(extra)
        return U,result,rep

    def _select(self,archive,baseline):
        p = self.p
        cfg = deepcopy(self.cfg)
        factor = max(2,p.refine_check_factor)
        cfg['p2']['dt_integrate'] /= factor
        refined = Integrator(cfg)
        for energy,U in sorted(archive,key=lambda pair:pair[0]):
            if energy > baseline['E_prop_J']:
                continue
            fine = validate_original(U,refined,self.isac,cfg,p)[0]
            final,rep,_ = validate_original(U,self.integ,self.isac,self.cfg,p)
            if fine['feasible'] and final['feasible']:
                break
        else:
            raise RuntimeError("No candidate passed original and refined grid verification")
        return U,final,rep,fine,{}
