"""Continuous-adjoint penalty SQP with sparse linear state increments and feedback rollout.

The nonlinear decision is (r, zeta). State increments in the QP are auxiliary
variables determined by the local RK4 Jacobians. No cone for terminal speed.
"""
from itertools import product
import numpy as np
import scipy.sparse as sp
from scipy.spatial import ConvexHull

from .flight import Integrator, MIX, replay_tail, CandidateRejected
from .fixed_beam import FixedBeamISAC, FixedP1WithBeams
from .controls import u_to_r
from types import SimpleNamespace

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
    # Preconditioning of local increments, in physical units.
    xs = np.array([5.,5.,2., 1.,1.,.5, .05,.05,.05, .05,.05,.05])
    us = np.array([25000.,120.,120.,100.])


    def __init__(self, cfg, plan_csv):
        self.cfg = cfg
        self.integ = Integrator(cfg)
        self.plan = FixedP1WithBeams(plan_csv, cfg)
        self.isac = FixedBeamISAC(cfg, self.plan)
        self.p = SimpleNamespace(**cfg['p2']['exact_penalty_sqp'])
        self.ev = SimpleNamespace(qe=np.asarray(cfg['scenario']['qe'], dtype=float),
            omega_max=cfg['flight']['omega_max'], Emax=cfg['scenario']['Emax'],
            v_T_max=cfg['flight']['terminal_speed_max'])
        self.M = cfg['p2']['M']
        if not np.allclose(np.arange(self.M)*cfg['p2']['dt_control'], self.plan.times, atol=1e-7, rtol=0):
            raise ValueError("P1 slot starts do not coincide with P2 nodes")
        self.facets = speed_facets()
        self.mix = MIX * self.us / self.ev.omega_max**2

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

