"""Timing metric and multi-grid correction adapted from V35 GridSQP."""
from copy import deepcopy
import numpy as np
import pandas as pd
import scipy.sparse as sp
from continuous import grid
from p2.sparse_sqp import SparseSQP, feedback
from p2.flight import Integrator, replay_tail, CandidateRejected


def valid(rr):
    s = rr.stats
    return (s['terminal_pos_error'] <= .05 and s['terminal_speed'] <= .1
            and s['alt_min'] >= 60-1e-6 and max(s['roll_abs_max'], s['pitch_abs_max']) <= 1
            and s['rotor_max'] <= 640 and s['rotor_min'] >= .64)


def vertical_weights(cfg, records):
    """Use only completed AO rounds. The last row stores the filter state."""
    p = cfg['p2']['vertical_step_adaptive']
    low, high, beta = p['eta_low'], p['eta_high'], p['smoothing']
    lv, la = p['lambda_v_max'], p['lambda_a_max']
    if not (np.isfinite([low, high, beta, lv, la]).all() and
            0 < low < high and 0 < beta <= 1 and min(lv, la) >= 0):
        raise ValueError('Invalid adaptive weight parameters')
    eta, target, scale = None, 0., 0.
    if len(records) >= 2:
        before, after = records[-2]['J'], records[-1]['J']
        previous = records[-1]['weight_scale']
        if not (np.isfinite([before, after, previous]).all() and
                0 < after <= before and 0 <= previous <= 1):
            raise ValueError('Invalid joint history for adaptive weight update')
        eta = float((before - after) / before)
        # A zero improvement requests maximum damping. Smooth both rises and falls.
        target = float(np.log(high / np.clip(eta, low, high)) / np.log(high / low))
        scale = float((1 - beta) * previous + beta * target)
    return dict(eta_prev=eta, weight_target=target, weight_scale=scale,
                lambda_v=lv*scale, lambda_a=la*scale)


class GridSQP(SparseSQP):
    def _metric(self,h,g,mat,data):
        H, g, mat = self._timing_metric(h, g, mat, data)
        lv, la = self.step_weights['lambda_v'], self.step_weights['lambda_a']
        if lv == la == 0:
            return H, g, mat
        # Physical delta-vz at nodes 1,...,M; exclude auxiliary time shifts.
        t = np.arange(self.M)
        V = sp.csr_matrix((np.full(self.M, self.xs[5]), (t, 12*t+5)), shape=(self.M, len(g)))
        D = V[1:] - V[:-1]
        P = lv * (V.T @ V) + la * (D.T @ D)
        return H + sp.triu(P, format='csc'), g, mat

    def _timing_metric(self,h,g,mat,data):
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
        factor = 2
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
        # Protect the worst sample of each nearly active slot/link. Include the
        # current input's direct effect, including at the right endpoint.
        G, H = grid(X.fine, self.integ.sub, self.links)
        loc = self.linear(X.controls)[2]
        S = np.zeros((12,4*self.M))
        for k in range(self.M):
            for a in range(2):
                j = G[k,:,a].argmin()
                if G[k,j,a] > 1.025:
                    continue
                v = H[k,j,a] @ loc[j,k,[0,1,2,6,7,8]]
                row = (v[:12] + v[12:] @ K[k]) @ S
                row[4*k:4*k+4] += v[12:]
                J.append(row)
                err.append(np.array([min(G[k,j,a]-1.003,0.)]))
            S = (A[k]+B[k]@K[k])@S
            S[:,4*k:4*k+4] += B[k]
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

    def _select(self, archive, directory):
        """Try low-energy steps first. Audit identical open-loop controls on all grids."""
        grids = self._grids()
        baseline, initial = archive[0]
        ordered = sorted(((e,u) for e,u in archive[1:] if e < baseline), key=lambda pair: pair[0])
        priority = [0, 1, 3, 6, len(ordered)//2, len(ordered)-1]
        repair = sorted(set(i for i in priority if 0 <= i < len(ordered)))
        # Preserve the continuous solver's fallback for other unmodified steps.
        order = repair + [i for i in range(len(ordered)) if i not in repair]
        checks = []
        for idx in order + [len(ordered)]:
            energy, U = ordered[idx] if idx < len(ordered) else (baseline, initial)
            limit = 6 if idx in repair else 0
            for it in range(limit+1):
                ok = True
                try:
                    rows = self._sweep(U, grids[:3]) if it < limit else []
                    for j, integ in enumerate(grids):
                        rr = rows[j][0] if j < len(rows) else integ.run_forward_cont(U)[0]
                        if j == 0:
                            primary = rr.Eprop
                        G = grid(rr.fine, integ.sub, self.links)[0]
                        passed = (valid(rr) and G.min() >= 1-1e-6 and
                                  rr.Eprop+self.svc <= self.ev.Emax and primary <= baseline)
                        checks.append(dict(rank=idx, seed_J=energy, correction=it, dt=integ.dt,
                            E=rr.Eprop, err=rr.stats['terminal_pos_error'], speed=rr.stats['terminal_speed'],
                            height=rr.stats['alt_min'], comm=G[:,:,0].min()-1,
                            sense=G[:,:,1].min()-1, passed=passed))
                        ok = ok and passed
                        if j >= 2 and not ok:
                            break
                    if ok:
                        pd.DataFrame(checks).to_csv(directory/'corrections.csv', index=False)
                        print(f'Grid acceptance: rank={idx}, corrections={it}, E={primary:.6f}', flush=True)
                        return U
                    if it < limit:
                        w, K = self._correction(rows)
                        U = self._repair_step(rows[0][0], w, K, 1.)
                except (CandidateRejected, np.linalg.LinAlgError) as exc:
                    checks.append(dict(rank=idx, seed_J=energy, correction=it, passed=False, error=str(exc)))
                    break
        pd.DataFrame(checks).to_csv(directory/'corrections.csv', index=False)
        raise ValueError('no audited candidate')
