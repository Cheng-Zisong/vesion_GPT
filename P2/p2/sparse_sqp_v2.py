"""Sparse SQP with a local timing metric and terminal correction across RK4 grids."""
from copy import deepcopy
import numpy as np
import scipy.sparse as sp

from .sparse_sqp import SparseSQP, feedback
from .flight import Integrator, replay_tail, CandidateRejected
from .exact_penalty_sqp import validate_original, GEOM_STATE_IDX


class GridSQP(SparseSQP):
    objective_mode = 'E_PROP_ONLY_SPARSE_SQP_V2'
    speed_fraction = .95
    link_buffer = .006

    def _metric(self,h,g,mat,data):
        # Auxiliary time shifts in seconds. Only the step metric changes, not
        # the physical time grid, controls, fixed schedule, or the merit function.
        m = self.M
        hs = h[:12*m].reshape(m,12)
        hs[:, :2] *= .55
        hs[:, 3:5] *= .65
        hs[:, 6:8] *= .75
        if m < 3 or not self.cfg['p2'].get('sparse_timing',True):
            return super()._metric(h,g,mat,data)
        dt = self.cfg['p2']['dt_control']
        x = data['rep'].boundary[:,:12]
        tangent = np.gradient(x,dt,axis=0)[1:] / self.xs
        # Zero clock shift at 0 and T. Penalize differences of adjacent shifts.
        t = sp.block_diag([a[:,None] for a in tangent[:-1]],format='csc')
        t = sp.vstack([t,sp.csc_matrix((len(h)-t.shape[0],m-1))],format='csc')
        d = sp.diags([1.,-1.],[0,-1],shape=(m,m-1),format='csc') / dt
        H = sp.diags(h,format='csc')
        ht = H @ t
        # ||dx - xdot*tau||_H^2 + damping + change-rate cost.
        reg = .16*(t.T@ht) + .018*sp.eye(m-1) + .55*(d.T@d)
        mat = sp.hstack([mat,sp.csc_matrix((mat.shape[0],m-1))],format='csc')
        P = sp.bmat([[H,-ht],[-ht.T,t.T@ht+reg]],format='csc')
        return sp.triu(P,format='csc'),np.r_[g,np.zeros(m-1)],mat

    def _grids(self):
        factor = max(2,self.p.refine_check_factor)
        grids = [self.integ]
        for f in (factor,2*factor,4*factor,8*factor):
            cfg = deepcopy(self.cfg)
            cfg['p2']['dt_integrate'] /= f
            grids.append(Integrator(cfg))
        return grids

    def _sweep(self,U,grids):
        rows = []
        for integ in grids:
            rep,_,_,seg = integ.run_with_safety_penalty_adjoint(U,with_jac=True)
            A = seg.Psi[:,:12,:12]*self.xs/self.xs[:,None]
            B = seg.Upsilon[:,:12,:]*self.us/self.xs[:,None]
            rows.append((rep,A,B))
        return rows

    def _correction(self,rows):
        # Terminal sensitivities to scaled feedforward increments in a
        # nominal closed-loop rollout. Every grid receives identical controls.
        X,A,B = rows[0]
        K = feedback(A,B)
        J,err = [],[]
        for rep,Ag,Bg in rows:
            L = np.diag(self.xs)[:6]
            S = np.zeros_like(L)
            jac = np.empty((6,self.M,4))
            for k in reversed(range(self.M)):
                jac[:,k] = L@Bg[k] + S@B[k]
                S = S@A[k] + jac[:,k]@K[k]
                L = L@Ag[k]
            q = rep.boundary[-1,:3] - self.ev.qe
            v = rep.boundary[-1,3:6]
            goal = X.boundary[-1,3:6]
            goal = goal*min(1.,.95*self.ev.v_T_max/max(np.linalg.norm(goal),1.e-10))
            err.append(np.r_[q, (v-goal)*3.])
            jac[3:] *= 3.
            J.append(jac.reshape(6,-1))
        # Keep nearly active links and low altitude nodes away from the
        # boundary. S maps feedforward increments to the current scaled state.
        fb = self.isac.evaluate(self.geometry(X),need_grad=True)
        S = np.zeros((12,4*self.M))
        links = {}
        for active,val,req,grad in [(fb.comm_active,fb.gamma_c,fb.gamma_c_req,fb.grad_z_c),
                                    (fb.sense_active,fb.gamma_s,fb.gamma_s_req,fb.grad_z_s)]:
            for i in np.flatnonzero(active & (val < 1.025*req)):
                links.setdefault(self.nodes[i],[]).append((grad[i]/req[i],val[i]/req[i]-1))
        for k in range(self.M):
            S = (A[k]+B[k]@K[k])@S
            S[:,4*k:4*k+4] += B[k]
            for jac,margin in links.get(k+1,()):
                J.append((jac*self.xs[GEOM_STATE_IDX])@S[GEOM_STATE_IDX])
                err.append(np.array([min(margin-.003,0.)]))
            dz = X.boundary[k+1,2] - self.cfg['flight']['Hmin']
            if dz < .05 and k+1 < self.M:
                J.append(S[2]*self.xs[2])
                err.append(np.array([min(dz-.015,0.)]))
        J = np.vstack(J)
        e = np.concatenate(err)
        w = -J.T @ np.linalg.solve(J@J.T + 1.e-5*np.eye(len(e)),e)
        return w.reshape(self.M,4),K

    def _repair_step(self,rep,w,K,scale):
        u = rep.controls.copy()
        x = rep.boundary[0]
        for k in range(self.M):
            u[k] += self.us*(scale*w[k]+K[k]@((x[:12]-rep.boundary[k,:12])/self.xs))
            x = replay_tail(self.integ,x,u[k:k+1])
        return u

    def _select(self,archive,baseline):
        grids = self._grids()
        records = []
        ordered = sorted(archive[1:],key=lambda pair:pair[0])
        order = sorted(set([0,1,3,6,len(ordered)//2,len(ordered)-1]))
        choices = [ordered[i] for i in order if 0<=i<len(ordered)]
        for energy,seed in choices+[archive[0]]:
            if energy > baseline['E_prop_J']:
                continue
            U = seed
            for it in range(7):
                try:
                    rows = self._sweep(U,grids[:3])
                except (CandidateRejected,ValueError,RuntimeError):
                    break
                checks = [validate_original(U,g,self.isac,g.cfg,self.p,rep=row[0])
                          for g,row in zip(grids,rows)]
                if all(a['feasible'] for a,_,_ in checks):
                    checks.extend(validate_original(U,g,self.isac,g.cfg,self.p) for g in grids[3:])
                aud = [a for a,_,_ in checks]
                records.append(dict(seed_J=energy,iteration=it,
                    pos=[a.get('terminal_pos_error_m') for a in aud],
                    bad=[[k for k,v in a.get('checks',{}).items() if not v] for a in aud]))
                print('[grid]',records[-1],flush=True)
                if all(a['feasible'] for a in aud) and aud[0]['E_prop_J'] <= baseline['E_prop_J']:
                    return U,aud[0],checks[0][1],aud[1],dict(solver='SPARSE_SQP_V2',
                        grid_checks={str(g.dt):a for g,a in zip(grids,aud)},corrections=records)
                if it==6 or any(r is None for _,r,_ in checks):
                    break
                try:
                    w,K = self._correction(rows)
                    U = self._repair_step(rows[0][0],w,K,1.)
                except (CandidateRejected,ValueError,RuntimeError,np.linalg.LinAlgError):
                    break
        raise RuntimeError('No candidate passed the multi-grid audit')
