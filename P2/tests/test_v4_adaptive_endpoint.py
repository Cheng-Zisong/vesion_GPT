"""v4 regression: physically measured curvature contracts the line search."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from p2.optimizer import P2

ROOT=Path(__file__).resolve().parents[1]


def make_mock_p2():
    cfg=json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))
    cfg['p2']['M']=2
    cfg['p2']['line_search_factors']=[1.0,0.5,0.25,0.125]
    cfg['p2']['epsilon_prop_J']=0.05
    cfg['p2']['minimum_line_search_alpha']=1e-7
    cfg['p2']['max_endpoint_adaptive_insertions']=4
    # This v4 regression isolates the legacy physical alpha insertion logic.
    cfg['p2']['model_defect_rebuild_enabled']=False
    P=object.__new__(P2)
    P.cfg=cfg;P.M=2;P.scales=np.asarray(cfg['p2']['scales'],float)
    P.progress_log=None;P.plan=SimpleNamespace(Ecpu=0.)
    P.Emax=cfg['scenario']['Emax'];P.Pmax=1.;P.delta=2.
    events=[];P._event=events.append
    P.geometry=lambda replay:np.zeros((90,6))
    class MockI:
        def __init__(self):self.alphas=[]
        def run(self,U,with_jac=False,**kwargs):
            a=float(U[0,0]); self.alphas.append(a)
            # At a=0.125, the terminal error is ~100 m, despite a perfectly
            # feasible QP linearization. At 0.0013 it becomes ~1 cm.
            err=100.0*(a/0.125)**2
            stats={'terminal_pos_error':err,'terminal_speed':0.01,
                   'alt_min':100.,'roll_abs_max':0.1,
                   'pitch_abs_max':0.1,'rotor_max':440.}
            return SimpleNamespace(Eprop=100.0-100.0*a,stats=stats)
    class MockISAC:
        def __init__(self):self.calls=0
        def all(self,geom):
            self.calls+=1
            return np.full(90,0.1),['OPTIMAL']*90
    P.integ=MockI();P.isac=MockISAC()
    P.audit=lambda cand,pp,ss:{'feasible':True,'E_total_J':cand.Eprop+pp.sum()*2.,
                               'checks':{'recourse_Pmax':True}}
    return P,events


def test_adaptive_backtracking_finds_safe_microstep():
    P,events=make_mock_p2()
    U=np.zeros((2,4));step=np.zeros_like(U);step[:,0]=1.0
    rep=SimpleNamespace(Eprop=100.0)
    attempts=list(P._candidate_backtracking(U,step,rep,1,1,0.005,{'predicted_drop_J':100.}))
    assert attempts[-1]['accepted'], attempts
    assert 0.0<attempts[-1]['alpha']<0.01
    assert attempts[-1]['physical_drop_J']>=0.05
    assert any(e['stage']=='endpoint_backtracking_auto_alpha' for e in events)
    assert P.isac.calls==1  # no SOCP for any terminal-infeasible candidate


def test_adaptive_alpha_decreases_with_terminal_error():
    P,_=make_mock_p2()
    a=P._endpoint_adaptive_alpha(0.125,100.0)
    b=P._endpoint_adaptive_alpha(0.125,400.0)
    assert 0<b<a<0.125
    assert P._endpoint_adaptive_alpha(0.125,0.0001) is None
