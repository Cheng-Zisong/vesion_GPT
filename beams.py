"""Whole-slot beamforming and hybrid PPO for five targets."""
import os, sys, json
from pathlib import Path
from experiment import Experiment
base = Path(__file__).resolve().parent
paths = Experiment(Path(os.environ['CT_RUN_DIR'])) if 'CT_RUN_DIR' in os.environ else None
config_dir = paths.config if paths else base/'config'
os.environ.setdefault('NUMBA_CACHE_DIR', str(base / '.cache' / 'numba'))
sys.path[:0]=[str(base/'P2'),str(base/'P1')]
import numpy as np, pandas as pd, scipy.sparse as sp, clarabel as cl
from p2.flight import Integrator
from p2.fixed_beam import FixedBeamISAC,FixedP1WithBeams
from isac.config import ISACConfig
from dataclasses import replace
cfg=json.loads((config_dir/'P2_effective.json').read_text('utf8'))
config1=config_dir/'P1_effective.yaml'
seed=paths.config/'initial_controls.csv' if paths else base/'data/original.csv'
def controls(path=seed):
    return pd.read_csv(path,float_precision='round_trip').values[:,2:].copy()
def replay(U,J=20):
    c=dict(cfg,p2=dict(cfg['p2'],dt_integrate=1/J))
    return Integrator(c).run_forward_cont(U)[0]
def solve(H,threshold):
    # Real and imaginary coefficient matrices for h^H w; normalized noise power 1.
    L,T,M=H.shape
    refvec=H[:,T//2]
    phase=np.angle((H.conj()*refvec[:,None]).sum(-1))
    D=H.conj()*np.exp(-1j*phase[:,:,None])/np.sqrt(threshold[:,None,None])
    re=np.concatenate([D.real,-D.imag],-1)
    h=np.concatenate([H.real,H.imag],-1)
    im=np.concatenate([-H.imag,H.real],-1)
    n=2*M*L
    opt=cl.DefaultSettings();opt.verbose=False
    opt.tol_feas=opt.tol_gap_abs=opt.tol_gap_rel=1e-9
    idx=[0,T//2,T-1]
    for _ in range(6):
        m=len(idx)
        if L==1:
            A=-re[0,idx];b=-np.ones(m);cones=[cl.NonnegativeConeT(m)]
        else:
            B=np.zeros((2,m,4,n));v=np.zeros((2,m,4));v[:,:,3]=1
            for a in range(2):
                B[a,:,0,a*18:a*18+18]=re[a,idx]
                sl=slice((1-a)*18,(2-a)*18)
                B[a,:,1,sl]=h[a,idx];B[a,:,2,sl]=im[a,idx]
            A=-B.reshape(-1,n);b=v.ravel();cones=[cl.SecondOrderConeT(4) for i in range(2*m)]
        sol=cl.DefaultSolver(sp.eye(n,format='csc'),np.zeros(n),sp.csc_matrix(A),b,cones,opt).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):return
        x=np.array(sol.x).reshape(L,18)
        W=x[:,:9]+1j*x[:,9:]
        power=np.sum(abs(W)**2)
        if power>1:return
        interference=abs((H.conj()*W[::-1,None]).sum(-1))**2 if L==2 else 0
        lower=(re*x[:,None]).sum(-1)/np.sqrt(1+interference)
        if lower.min()>=1-1e-7:
            return W,power
        idx=sorted(set(idx+lower.argmin(1).tolist()))
def table(U,d,margin):
    d.mkdir(exist_ok=True,parents=True)
    rep=replay(U)
    pd.DataFrame(np.c_[np.arange(181),np.arange(181),rep.boundary[:,[0,1,2,6,7,8]]],
        columns='n t_s x_m y_m z_m phi_rad theta_rad psi_rad'.split()).to_csv(d/'input_trajectory.csv',index=False)
    (d/'input_trajectory_metrics.json').write_text(json.dumps(dict(propulsion_energy_J=rep.Eprop)))
    p=replace(ISACConfig.from_yaml(config1),sinr_margin_db=margin)
    from types import SimpleNamespace
    model=FixedBeamISAC(cfg,SimpleNamespace(times=[]))
    z=rep.fine[:,[0,1,2,6,7,8]]
    C=np.array([model._comm_channel(q,False)[0] for q in z])
    S=np.array([[model._sense_channel(q,k,False)[0] for q in z] for k in range(5)])
    sh=(180,12)
    ok=np.zeros(sh,bool);ok[:,0]=True
    P,cap,gc,gs=np.zeros((4,*sh));sens=np.zeros((*sh,5))
    wc,ws=np.zeros((2,*sh,9),complex)
    for t in range(179):
        sl=slice(20*t,20*t+21)
        for a in range(1,12):
            c,k=divmod(a,6)
            hs=[];th=[]
            if c:hs.append(C[sl]);th.append(p.gamma_c_design)
            if k:hs.append(S[k-1,sl]);th.append(p.gamma_s_design)
            # On failure reduce the design margin only, never the QoS thresholds.
            bound=np.min(np.sum(abs(np.array(hs))**2,axis=2),axis=1)
            res=None
            for db in np.unique(np.r_[np.arange(margin,0,-.5),0])[::-1]:
                goal=np.array(th)*10**((db-margin)/10)
                if np.any(bound<goal):continue
                res=solve(np.asarray(hs),goal)
                if res is not None:
                    th=goal
                    break
            if res is None:continue
            W,powr=res
            ok[t,a]=True;P[t,a]=powr
            if c:
                wc[t,a]=W[0];gc[t,a]=th[0];cap[t,a]=1e7*np.log2(1+p.gamma_c_base)
            if k:
                ws[t,a]=W[-1];gs[t,a]=th[-1];sens[t,a,k-1]=5e5*np.log2(1+120*p.gamma_s_base)
    np.savez_compressed(d/'socp_table.npz',feasible=ok,p_tx_w=P,capacity_bits=cap,sensing_bits=sens,
       gamma_c=gc,gamma_s=gs,w_c=wc,w_s=ws,features=np.concatenate([ok[...,None].astype(float),P[...,None],cap[...,None],sens],axis=-1),metadata_json=json.dumps(dict(
       schema_version='base_qos_v2',qos_policy='margined_socp_base_rate_v32',sampling='21 points including both ends',margin_db=margin)))
    assert np.all(sens.max(1).sum(0)>=7e7)
    print('SOCP',d,margin,ok.sum(0),rep.stats,flush=True)
def p1(U,d,margin,warm=None,iteration=0):
    table(U,d,margin)
    from rl.trainer import train
    return train(base/'P1',updates=100 if warm else 200,episodes_per_update=32,seed=2026+iteration,device='cpu',
       config_path=config1,table_path=d/'socp_table.npz',trajectory_path=d/'input_trajectory.csv',
       metrics_path=d/'input_trajectory_metrics.json',results_dir=d,warm_start_from=warm)
