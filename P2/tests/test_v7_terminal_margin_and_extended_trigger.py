"""v7: deterministic safety regressions for guarded 3-3.5 m repair and 0.025 m inner acceptance.

The mock tests isolate acceptance policy; they are not a substitute for the
full CVXPY+TRUE-BEMT+SOCP experiment on the Windows host.
"""
from types import SimpleNamespace
import numpy as np
import pytest
from p2.endpoint_repair import endpoint_repair_eligible, endpoint_repair_trigger_mode
from test_v6_true_endpoint_repair import flight_rep, setup_fake_P, fake_solver
import p2.endpoint_repair as repair_module


def test_extended_trigger_is_bounded_and_does_not_bypass_physical_guards():
    P, _ = setup_fake_P()
    cfg=P.cfg
    assert endpoint_repair_trigger_mode(flight_rep(err=2.5),cfg)=='STANDARD'
    assert endpoint_repair_trigger_mode(flight_rep(err=3.035484),cfg)=='EXTENDED_GUARDED'
    assert endpoint_repair_eligible(flight_rep(err=3.035484),100.,cfg)
    assert endpoint_repair_trigger_mode(flight_rep(err=3.6),cfg)=='ROBUST_DAMPED'
    assert endpoint_repair_eligible(flight_rep(err=3.6),100.,cfg)
    assert endpoint_repair_trigger_mode(flight_rep(err=8.1),cfg) is None
    assert not endpoint_repair_eligible(flight_rep(err=8.1),100.,cfg)
    assert not endpoint_repair_eligible(flight_rep(err=3.035484,alt=59.),100.,cfg)
    assert not endpoint_repair_eligible(flight_rep(err=3.035484,E=100.),100.,cfg)
    velocity_bad=flight_rep(err=3.035484)
    velocity_bad.stats['terminal_speed']=1.1
    assert not endpoint_repair_eligible(velocity_bad,100.,cfg)
    bad_rotor=flight_rep(err=3.035484)
    bad_rotor.stats['rotor_min']=-1
    assert not endpoint_repair_eligible(bad_rotor,100.,cfg)
    cfg['p2']['repair_extended_trigger_enabled']=False
    assert not endpoint_repair_eligible(flight_rep(err=3.035484),100.,cfg)


def make_policy_simulator(initial_error, residual):
    """A U-dependent replay with a deterministic 0.045->0.014 true correction sequence."""
    P,events=setup_fake_P()
    def current_error(U):
        u=float(U[0,0])
        if u>=1.99:return residual[1]
        if u>=0.99:return residual[0]
        if u>=0.49:return 0.8*initial_error
        return initial_error
    class Integrator:
        def __init__(self):self.jac_calls=0;self.replay_calls=0
        def run(self,U,with_jac=False,**kwargs):
            if with_jac:self.jac_calls+=1
            else:self.replay_calls+=1
            u=float(U[0,0]);err=current_error(U)
            energy=99. if u<0.5 else 98.9-0.01*min(u,2.)
            return flight_rep(err=err,E=energy,U=U)
    class ISAC:
        def __init__(self):self.calls=0
        def all(self,geom):
            self.calls+=1
            return np.full(90,0.1), ['optimal']*90
    P.integ=Integrator();P.isac=ISAC()
    P.audit=lambda r,p,s:{'feasible':True,'E_total_J':r.Eprop+30.,'checks':{'all':True}}
    return P,events


def test_inner_margin_forces_second_true_relinearization(monkeypatch):
    fake_solver(monkeypatch,correction=1.)
    P,events=make_policy_simulator(0.88,[0.0455565,0.0140599])
    incumbent=flight_rep(err=0.,E=100.)
    cand=flight_rep(err=0.88,E=99.)
    result=P._try_true_endpoint_repair(cand.controls,cand,incumbent,
                                       8,1,1.,7e-5,{'predicted_drop_J':1.67})
    assert result is not None and result['accepted']
    assert result['candidate_terminal_error']==pytest.approx(.0140599)
    assert result['repair_iterations']==2
    assert P.integ.jac_calls==2
    assert P.isac.calls==1  # no premature SOCP for the 0.0456 m candidate
    assert any(e['stage']=='endpoint_repair_replay' and
               .04<e['terminal_error_m']<.05 and not e['inside_inner_target'] for e in events)
    assert any(e['stage']=='endpoint_repair_relinearize' for e in events)
    assert any(e['stage']=='endpoint_repair_accepted' and
               e['terminal_error_m']<=.025 for e in events)


def test_extended_mode_reduces_repair_trust_cap_and_can_pass(monkeypatch):
    fake_solver(monkeypatch,correction=1.)
    P,events=make_policy_simulator(3.035484,[.014,.014])
    inc=flight_rep(err=0.,E=100.)
    cand=flight_rep(err=3.035484,E=99.)
    result=P._try_true_endpoint_repair(cand.controls,cand,inc,6,1,1.,.00019208,
                                       {'predicted_drop_J':3.5})
    assert result and result['accepted']
    start=next(e for e in events if e['stage']=='endpoint_repair_start')
    assert start['trigger_mode']=='EXTENDED_GUARDED'
    assert start['repair_trust_cap']==pytest.approx(.00019208*.25*.75)
    assert start['inner_accept_target_m']==pytest.approx(.025)


def test_repair_rejects_legal_but_not_interior_error(monkeypatch):
    fake_solver(monkeypatch,correction=1.)
    P,events=make_policy_simulator(0.88,[.0455565,.0455565])
    inc=flight_rep(err=0.,E=100.)
    cand=flight_rep(err=0.88,E=99.)
    result=P._try_true_endpoint_repair(cand.controls,cand,inc,8,1,1.,7e-5,
                                       {'predicted_drop_J':1.67})
    assert result is None
    assert not any(e['stage']=='endpoint_repair_accepted' for e in events)
    assert P.isac.calls==0
    assert any(e['stage']=='endpoint_repair_failed' for e in events)


def test_invalid_inner_margin_fails_closed(monkeypatch):
    fake_solver(monkeypatch,correction=1.)
    P,events=make_policy_simulator(0.88,[.01,.01])
    P.cfg['p2']['repair_accept_position_m']=.01
    assert P._try_true_endpoint_repair(flight_rep(err=.88).controls,
             flight_rep(err=.88),flight_rep(err=0,E=100),8,1,1.,7e-5,
             {'predicted_drop_J':1.}) is None
    assert P.integ.jac_calls==0
    assert any(e.get('reason')=='INVALID_REPAIR_INNER_TARGET' for e in events)
