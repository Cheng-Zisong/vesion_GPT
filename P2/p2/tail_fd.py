from __future__ import annotations
import numpy as np
from .flight import replay_tail


def tail_fd_restore(integ, baseline, candidate_U, cfg):
    """Emergency terminal position restoration using final 60 segments/240 controls.

    This is NOT used for the main propulsion-energy or SOCP gradients. For each
    of the 240 controls, make independent physical perturbations over the tail
    window, build the terminal-position Jacobian, then solve a damped scaled
    minimum-norm correction. A complete TRUE-BEMT replay must verify result.
    """
    M=cfg['p2']['M'];tail=cfg['p2']['tail_segments']
    if tail<=0 or tail>M:raise ValueError('invalid tail segment count')
    a=M-tail
    x0=baseline.boundary[a].copy();u=np.asarray(candidate_U[a:],dtype=float)
    qtarget=np.asarray(cfg['scenario']['qe']);qbase=replay_tail(integ,x0,u)[:3]
    err=qbase-qtarget
    J=np.zeros((3,4*tail));sc=np.asarray(cfg['p2']['scales'])
    for j in range(4):
        h=max(1e-6,1e-4*sc[j])
        for m in range(tail):
            up=u.copy();um=u.copy();up[m,j]+=h;um[m,j]-=h
            try:
                qp=replay_tail(integ,x0,up)[:3]
                qm=replay_tail(integ,x0,um)[:3]
                deriv=(qp-qm)/(2*h)
            except Exception:
                qp=replay_tail(integ,x0,up)[:3]
                deriv=(qp-qbase)/h
            J[:,j*tail+m]=deriv
    dscale=np.repeat(sc,tail)
    V=J*dscale[None,:]
    z=-V.T@np.linalg.solve(V@V.T+1e-8*np.eye(3),err)
    maxabs=float(np.max(abs(z)))
    if maxabs>0.005:z=z*(0.005/maxabs)
    upd=(z*dscale).reshape(4,tail).T
    result=np.asarray(candidate_U,dtype=float).copy();result[a:]+=upd
    qafter=replay_tail(integ,x0,result[a:])[:3]
    return result,{'tail_segments':tail,'tail_variables':4*tail,
                   'before_m':float(np.linalg.norm(err)),
                   'after_m':float(np.linalg.norm(qafter-qtarget)),
                   'max_scaled_correction':float(maxabs)}
