"""v8: terminal repair effort controls next SCP trust growth.

Deterministic policy and wiring tests; they do not claim a new SOCP solve.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from p2.optimizer import P2

ROOT=Path(__file__).resolve().parents[1]


def obj():
    p=object.__new__(P2)
    p.cfg=json.loads((ROOT/'config/p2_360.json').read_text(encoding='utf-8'))
    return p


def meta(err=0.8,iterations=1,mode='STANDARD',gamma=1.0):
    return {'initial_terminal_error_m':err,'repair_iterations':iterations,
            'trigger_mode':mode,'repair_gamma':gamma,
            'final_terminal_error_m':0.014}


def test_normal_single_pass_repair_can_still_expand():
    p=obj();t=7e-5
    updated,reason=p._updated_trust_after_accept(t,0.99,1.,t,meta(0.67))
    assert updated==pytest.approx(1.4*t)
    assert reason=='MODEL_AGREEMENT_EXPAND'


def test_v7_iter5_two_pass_no_longer_expands():
    p=obj();t=0.0001372
    updated,reason=p._updated_trust_after_accept(t,0.95,1.,t,meta(0.804,iterations=2))
    assert updated==pytest.approx(t)
    assert 'MULTI_ITER' in reason


def test_v7_iter6_extended_two_pass_shrinks_despite_good_ratio():
    p=obj();t=0.00019208
    updated,reason=p._updated_trust_after_accept(
        t,0.96,1.,t,meta(3.035483856,iterations=2,mode='EXTENDED_GUARDED'))
    # Previous version expanded 1.4 times to 0.000268912.
    assert 0 < updated < t
    assert updated < 0.00015
    assert 'EXTENDED' in reason and 'LARGE_TERMINAL_DEFECT' in reason


def test_large_defect_standard_repair_restricts_next_trust():
    p=obj();t=0.00017
    updated,reason=p._updated_trust_after_accept(t,0.99,1.,t,meta(2.7))
    assert updated < t
    assert 'LARGE_TERMINAL_DEFECT' in reason


def test_repair_line_search_damps_growth():
    p=obj();t=0.0001
    updated,reason=p._updated_trust_after_accept(t,0.98,1.,t,meta(0.3,gamma=0.5))
    assert updated==pytest.approx(0.9*t)
    assert 'REPAIR_LINE_SEARCH' in reason


def test_no_repair_full_step_uses_old_v5_behavior():
    p=obj();t=0.0001
    updated,reason=p._updated_trust_after_accept(t,0.99,1.,t)
    assert updated==pytest.approx(1.4*t)
    assert reason=='MODEL_AGREEMENT_EXPAND'


def test_microstep_does_not_expand_even_when_metadata_is_present():
    p=obj();t=0.005
    updated,reason=p._updated_trust_after_accept(t,1.0,0.005,2.5e-5,meta(3.,2,'EXTENDED_GUARDED'))
    expected=max(p.cfg['p2']['trust_min'],min(t,1.5*2.5e-5))
    assert updated==pytest.approx(expected)
    assert reason=='PHYSICAL_ACCEPTED_STEP_CONTRACT'


def test_bad_metadata_is_conservative():
    p=obj();t=0.0001
    for bad in (meta(float('nan')),meta(mode='UNKNOWN'),meta(iterations=0),meta(gamma=float('inf'))):
        updated,reason=p._updated_trust_after_accept(t,1.,1.,t,bad)
        assert updated <= t
        assert reason=='REPAIR_UNKNOWN_EFFORT_HOLD'


def test_repair_preexisting_shrink_not_overridden():
    p=obj();t=0.0001
    updated,reason=p._updated_trust_after_accept(t,0.1,1.,t,meta(0.5,iterations=2))
    assert updated==pytest.approx(0.5*t)
    assert reason=='LOW_AGREEMENT_CONTRACT'


def test_run_propagates_repair_metadata_and_exposes_reason():
    p=obj();p.cfg['p2']['M']=2;p.M=2;p.scales=np.array(p.cfg['p2']['scales'])
    p.progress_log=None;p.delta=2.;p.Pmax=1.;p.Emax=70000.
    p.plan=SimpleNamespace(Ecpu=0.)
    events=[];p._event=events.append
    p.geometry=lambda rep:np.zeros((90,6))
    boundary=np.zeros((3,13));boundary[-1,:3]=p.cfg['scenario']['qe']
    rep=SimpleNamespace(boundary=boundary,terminal_J=None,
                        G=np.zeros((90,6,8)),Eprop=99.,controls=np.zeros((2,4)),
                        stats={'terminal_pos_error':0.0})
    p.integ=SimpleNamespace(run=lambda U,with_jac=False,**kw:rep)
    p.isac=SimpleNamespace(all=lambda geom:(np.zeros(90),['SILENT']*90),
                    geometry_fd=lambda geom,pmin,**kw:(np.zeros((90,6)),0))
    p.audit=lambda r,pmin,status:{'feasible':True,'checks':{'terminal_position':True},
                            'E_total_J':100.0}
    p.jac_endpoint=lambda rep:np.zeros((5,8))
    step=np.zeros((2,4));step[0,0]=2.
    p._build_qp=lambda *args:(step,{'status':'optimal','solver':'CLARABEL','predicted_drop_J':2.,'elapsed_s':0.})
    repaired_control=np.ones((2,4))
    repair=meta(3.035483856,2,'EXTENDED_GUARDED')
    def generator(*args,**kwargs):
        yield {'accepted':True,'alpha':1.,'reason':'TRUE_ENDPOINT_REPAIR_BEMT_ISAC_ACCEPTED',
               'trust_ratio':0.98,'physical_drop_J':1.9,
               'candidate_terminal_error':0.014,'candidate_total_energy':100.,
               'controls':repaired_control,'candidate':rep,'repair_metadata':repair}
    p._candidate_backtracking=generator
    _,result,_=p.run(np.zeros((2,4)),iterations=1,skip_fd_check=True,restore_initial=False)
    assert result['accepted']==1
    tr=[e for e in events if e['stage']=='scp_next_trust']
    assert len(tr)==1
    assert tr[0]['repair_metadata']==repair
    assert tr[0]['trust_after']<tr[0]['trust_before']
    assert 'REPAIR_EFFORT_GUARD' in tr[0]['trust_update_reason']
    assert result['history'][0]['repair_metadata']==repair


def test_true_repair_returns_fresh_physical_effort_metadata(monkeypatch):
    import p2.endpoint_repair as repair_module
    p=obj();p.cfg['p2']['M']=2;p.M=2;p.scales=np.array(p.cfg['p2']['scales'])
    p.progress_log=None;p.plan=SimpleNamespace(Ecpu=0.)
    p.cfg['p2']['repair_max_iterations']=3
    events=[];p._event=events.append
    inc=SimpleNamespace(Eprop=100.)
    control=np.zeros((2,4));boundary=np.zeros((3,13))
    boundary[-1,:3]=np.asarray(p.cfg['scenario']['qe'])+[1.,0,0]
    initial=SimpleNamespace(Eprop=99.,controls=control,boundary=boundary,
                   stats={'terminal_pos_error':1.0,'terminal_speed':0.,
                          'alt_min':100.,'roll_abs_max':0.,'pitch_abs_max':0.,
                          'rotor_max':400.,'rotor_min':390.})
    def replay(U,with_jac=False,**kw):
        if with_jac:return initial
        final_boundary=boundary.copy();final_boundary[-1,0]-=0.99
        return SimpleNamespace(Eprop=98.5,controls=U,boundary=final_boundary,
                stats={'terminal_pos_error':0.01,'terminal_speed':0.,
                       'alt_min':100.,'roll_abs_max':0.,'pitch_abs_max':0.,
                       'rotor_max':400.,'rotor_min':390.})
    p.integ=SimpleNamespace(run=replay)
    p.geometry=lambda rep:np.zeros((90,6))
    p.isac=SimpleNamespace(all=lambda geom:(np.zeros(90),['SILENT']*90))
    p.audit=lambda r,pmin,status:{'feasible':True,'E_total_J':r.Eprop+25.}
    def fake_qp(*args,**kwargs):
        du=np.zeros((2,4));du[0,0]=1.
        return du,{'status':'REPAIR_QP_OK'}
    monkeypatch.setattr(repair_module,'solve_true_endpoint_repair_qp',fake_qp)
    result=p._try_true_endpoint_repair(control,initial,inc,1,1,1.,0.0001,{'predicted_drop_J':2.})
    assert result and result['accepted']
    assert result['repair_metadata']==meta(1.,1,'STANDARD',1.) | {'final_terminal_error_m':0.01}
    assert len([e for e in events if e['stage']=='endpoint_repair_accepted'])==1
