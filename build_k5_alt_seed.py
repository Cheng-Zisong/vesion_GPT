"""Build an independent K=5 initialization by tracking a rounded route from hover.

No previous optimized controls, beams, or PPO checkpoint are used. Use with the
180 s K=5 configuration only. Route anchors are for initialization only.
"""
from pathlib import Path
import sys, json
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'P2'))
from run_p2 import save_trajectory,save,load_seed
from p2.flight import Integrator, replay_tail
from p2.sparse_sqp import SparseSQP


def track(integ,rep,goal):
    xs,us=SparseSQP.xs,SparseSQP.us
    _,_,_,seg=integ.run_with_safety_penalty_adjoint(rep.controls,with_jac=True)
    A=seg.Psi[:,:12,:12]*xs/xs[:,None]
    B=seg.Upsilon[:,:12,:]*us/xs[:,None]
    M=len(A)
    Q=np.diag([30.,30.,40., .1,.1,.1, .03,.03,.1, .05,.05,.2])
    R=np.diag([.05,.01,.01,.03])
    K=np.zeros((M,4,12))
    u=rep.controls.copy()
    delta=(rep.boundary[:,:12]-goal)/xs
    P=Q.copy()
    P[:6,:6]*=1e6
    p=P@delta[-1]
    for i in reversed(range(M)):
        b=B[i].T@P
        inv=np.linalg.solve(R+b@B[i],B[i].T)
        K[i]=-inv@P@A[i]
        u[i]-=us*(inv@p)
        closed=A[i]+B[i]@K[i]
        P=Q+closed.T@P@closed+K[i].T@R@K[i]
        p=Q@delta[i]+closed.T@p
    x=integ.start()
    for i in range(M):
        u[i]+=us*(K[i]@((x[:12]-rep.boundary[i,:12])/xs))
        x=replay_tail(integ,x,u[i:i+1])
    return integ.run(u)


def build(cfg,folder,width=5.):
    integ=Integrator(cfg)
    assert integ.M==180 and integ.dt_control==1 and len(cfg['scenario']['targets'])==5
    anchors=np.array([[0,50,50],[4,50,50],[45,146,300],[94,301,151],
                      [132,463,348],[151,535,439],[176,550,550],[180,550,550]],float)
    goal=np.zeros((181,12))
    goal[:,2]=80.
    for j in range(2):
        q=np.interp(np.arange(181),anchors[:,0],anchors[:,j+1])
        goal[:,j]=gaussian_filter1d(q,width,mode='nearest')
        goal[[0,-1],j]=q[[0,-1]]
    goal[1:-1,3:6]=np.gradient(goal[:,:3],axis=0)[1:-1]
    u=np.zeros((180,4))
    u[:,0]=4.*integ.flight.bemt.omega_hover**2
    rep=integ.run(u)
    origin=rep.boundary[:,:12].copy()
    for a in [*np.linspace(.1,1.,10),1.,1.,1.]:
        rep=track(integ,rep,(1-a)*origin+a*goal)
    folder.mkdir(exist_ok=True,parents=True)
    save_trajectory(folder,rep,cfg,'route')
    u=load_seed(folder/'route_controls.csv',cfg)
    checks={}
    for step in [.05,.025,.0125,.00625,.003125]:
        cc={**cfg,'p2':{**cfg['p2'],'dt_integrate':step}}
        r=Integrator(cc).run(u,guard_paths=True)
        print(step,r.Eprop,r.stats['terminal_pos_error'],r.stats['terminal_speed'])
        checks[str(step)]=r.stats
        assert r.stats['terminal_pos_error']<.05 and r.stats['terminal_speed']<=.1
    save(folder/'seed_checks.json',dict(anchors=anchors,width=width,grids=checks))

if __name__=='__main__':
    source=Path(sys.argv[1])
    build(json.loads((source/'config/P2_effective.json').read_text(encoding='utf8')),source/'analysis/alt_seed',
          float(sys.argv[2]) if len(sys.argv)>2 else 5.)
