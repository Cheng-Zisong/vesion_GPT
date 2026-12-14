"""Small deterministic tests of the new v3 candidate safeguards."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
from p2.flight import Integrator, CandidateRejected
from p2.optimizer import P2


def make_config():
    config=json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))
    config['p2']['M']=2
    config['p2']['dt_integrate']=0.05
    return config


def test_candidate_violates_hard_path_and_stops_early():
    cfg=make_config()
    cfg['flight']['Hmin']=100.1  # hover starts at 100 m
    integrator=Integrator(cfg)
    omega=integrator.flight.bemt.omega_hover
    U=np.tile([4*omega**2,0.,0.,0.],(2,1))
    with pytest.raises(CandidateRejected,match='Hard path violation'):
        integrator.run(U,False,guard_paths=True)


def test_candidate_unrealizable_rotor_is_rejected_before_integration():
    cfg=make_config()
    integrator=Integrator(cfg)
    U=np.zeros((2,4))
    with pytest.raises(CandidateRejected,match='control-domain violation'):
        integrator.run(U,False,guard_paths=True)


def test_candidate_backtracking_rejects_alpha_one_accepts_half_without_extra_socp():
    cfg=make_config()
    cfg['p2']['line_search_factors']=[1.0,0.5,0.25]
    cfg['p2']['epsilon_prop_J']=0.05
    P=object.__new__(P2)
    P.cfg=cfg
    P.M=2
    P.scales=np.array(cfg['p2']['scales'])
    P.progress_log=None
    P.plan=SimpleNamespace(Ecpu=0.)
    P.Emax=float(cfg['scenario']['Emax'])
    P.Pmax=1.
    P.delta=2.
    P._event=lambda event:None
    P.geometry=lambda rep:np.zeros((90,6))
    # First alpha is intentionally rejected as a physical root failure.
    # Half-step is feasible, and must be the only evaluation of ISAC recourse.
    class FakeIntegrator:
        def __init__(self):self.alphas=[]
        def run(self,U,with_jac=False,**kwargs):
            alpha=float(U[0,0])
            self.alphas.append(alpha)
            assert kwargs['guard_paths']
            if alpha>0.75:
                raise CandidateRejected('mock unique-positive-root failure')
            stats={'terminal_pos_error':0.001,'terminal_speed':0.01,
                   'alt_min':100.,'roll_abs_max':0.1,'pitch_abs_max':0.1,
                   'rotor_max':440.}
            return SimpleNamespace(Eprop=90.0,stats=stats)
    class FakeRecourse:
        def __init__(self):self.calls=0
        def all(self,geom):
            self.calls+=1
            return np.full(90,0.1),['OPTIMAL']*90
    P.integ=FakeIntegrator()
    P.isac=FakeRecourse()
    P.audit=lambda cand,pp,stat:{'feasible':True,'E_total_J':cand.Eprop+pp.sum()*2.,
                                 'checks':{'recourse_Pmax':True}}
    U=np.zeros((2,4))
    step=np.zeros_like(U)
    step[:,0]=1.
    rep=SimpleNamespace(Eprop=100.)
    out=list(P._candidate_backtracking(U,step,rep,1,1,0.01,{'predicted_drop_J':10.}))
    assert len(out)==2
    assert not out[0]['accepted']
    assert out[1]['accepted']
    assert out[1]['alpha']==0.5
    assert P.isac.calls==1
    assert P.integ.alphas==[1.0,0.5]
