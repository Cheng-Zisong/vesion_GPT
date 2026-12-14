import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from p2.flight import Integrator,Flight,MIX,mixer

def cfg():return json.loads((ROOT/'config'/'p2_360.json').read_text())

def test_hover_calibration():
    f=Flight(cfg());b=f.bemt
    assert abs(b.hover_vi-3.740474646)<1e-5
    assert abs(b.kF*b.raw(b.omega_hover,0,b.hover_vi)[0]-7.35)<1e-8

def test_mix_and_implicit_dynamics():
    c=cfg();f=Flight(c);omega=f.bemt.omega_hover;u=np.array([4*omega**2,0,0,0])
    np.testing.assert_allclose(mixer(u),np.ones(4)*omega,rtol=1e-13)
    x=np.zeros(13);x[:3]=c['scenario']['q0']
    v,A,B,diag=f.rhs(x,u,True)
    assert np.max(abs(v[3:6]))<1e-5
    assert max(abs(diag['vi']-f.bemt.hover_vi))<1e-8
    assert A.shape==(13,13) and B.shape==(13,4)

def test_local_control_derivative():
    c=cfg();f=Flight(c);w=f.bemt.omega_hover
    u=np.array([4*w*w,0,0,0]);x=np.array([150,160,100,5,2,.1,.1,-.05,.02,.01,-.02,.003,1234.])
    y,A,B,_=f.rhs(x,u,True)
    eps=0.1; up=u.copy();um=u.copy();up[1]+=eps;um[1]-=eps
    yp,_=f.rhs(x,up);ym,_=f.rhs(x,um)
    fd=(yp-ym)/(2*eps)
    assert np.linalg.norm(fd-B[:,1])/max(1,np.linalg.norm(fd))<3e-4

def test_short_replay_and_reversed_adjoint():
    c=cfg();c['p2']['M']=2;c['p2']['dt_control']=0.5;c['p2']['dt_integrate']=0.1
    ig=Integrator(c);w=ig.flight.bemt.omega_hover;u=np.array([4*w*w,0,0,0]);U=np.tile(u,(2,1))
    r=ig.run(U,True)
    assert r.A.shape==(2,13,13)
    from p2.optimizer import P2
    G=P2.jac_endpoint(r)
    np.testing.assert_allclose(G[0],r.terminal_J[12],rtol=1e-8,atol=1e-8)
