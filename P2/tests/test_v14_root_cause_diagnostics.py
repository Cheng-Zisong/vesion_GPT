from types import SimpleNamespace
import json
from pathlib import Path
import numpy as np
import pytest
from p2.optimizer import P2

ROOT=Path(__file__).resolve().parents[1]

def cfg():
    c=json.loads((ROOT/'config/p2_360.json').read_text(encoding='utf-8'))
    c['p2']['M']=2
    c['p2']['line_search_factors']=[1.0]
    c['p2']['adaptive_endpoint_backtracking']=False
    return c

def stats():
    return {'terminal_pos_error':0.001,'terminal_speed':0.01,'alt_min':100.,
            'roll_abs_max':0.1,'pitch_abs_max':0.1,'rotor_min':390.,'rotor_max':440.}

def test_legacy_object_without_init_defaults_to_paper_propulsion_objective():
    p=object.__new__(P2)
    assert p.objective_mode=='PROPULSION'

def test_rfaware_gradient_adds_physical_fd_recourse_chain():
    p=object.__new__(P2);p._objective_mode_name='PROPULSION_PLUS_RF';p.delta=2.
    g=np.array([1.,2.,3.]);jp=np.array([[.1,.2,.3],[.4,.5,.6]])
    assert np.allclose(p._objective_gradient(g,jp),g+2*jp.sum(axis=0))

def test_rfaware_physical_acceptance_can_accept_total_drop_with_small_propulsion_increase():
    p=object.__new__(P2);p.cfg=cfg();p._objective_mode_name='PROPULSION_PLUS_RF'
    p.M=2;p.scales=np.array(p.cfg['p2']['scales']);p.progress_log=None
    p.plan=SimpleNamespace(Ecpu=0.);p.Emax=70000.;p.Pmax=1.;p.delta=2.
    p._event=lambda e:None;p.geometry=lambda r:np.zeros((90,6))
    candidate=SimpleNamespace(Eprop=100.2,stats=stats())
    p.integ=SimpleNamespace(run=lambda *a,**k:candidate)
    p.isac=SimpleNamespace(all=lambda g:(np.full(90,0.05),['optimal']*90))
    p.audit=lambda r,pmin,status:{'feasible':True,'checks':{'recourse_Pmax':True},
        'E_prop_J':r.Eprop,'E_RF_J':2*float(np.sum(pmin)),
        'E_total_J':r.Eprop+2*float(np.sum(pmin))}
    incumbent=SimpleNamespace(Eprop=100.0,terminal_J=None)
    U=np.zeros((2,4));step=np.zeros_like(U);step[:,0]=1.
    # incumbent physical objective = 110 J; candidate = 109.2 J
    out=list(p._candidate_backtracking(U,step,incumbent,1,1,.005,
             {'predicted_drop_J':1.0,'incumbent_objective_J':110.0},enable_true_repair=False))
    assert len(out)==1 and out[0]['accepted']
    assert out[0]['physical_drop_J']==pytest.approx(-0.2)
    assert out[0]['physical_objective_drop_J']==pytest.approx(0.8)

def test_tight_recourse_cap_is_a_real_physical_audit_constraint():
    p=object.__new__(P2);p.cfg=cfg();p.Pmax=.8;p.Emax=70000.;p.delta=2.;p.plan=SimpleNamespace(Ecpu=0.)
    rep=SimpleNamespace(Eprop=100.,stats={**stats(),'alt_min':100.})
    power=np.zeros(90);power[7]=.801
    a=p.audit(rep,power,['optimal']*90)
    assert not a['checks']['recourse_Pmax']
    assert not a['feasible']
