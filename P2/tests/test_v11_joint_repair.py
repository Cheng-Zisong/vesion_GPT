from types import SimpleNamespace
import numpy as np
import pytest
import p2.endpoint_repair as repair_module
from p2.optimizer import P2
from test_v6_true_endpoint_repair import config, flight_rep


def _rep(err,E,zfine,zbound,U=None):
    if U is None:U=np.zeros((2,4))
    r=flight_rep(err=err,E=E,U=U)
    r.boundary[:,2]=np.asarray(zbound,float)
    r.boundary[-1,0]=550+err
    r.boundary[-1,1]=550
    r.fine=np.zeros((len(zfine),13));r.fine[:,2]=np.asarray(zfine,float)
    r.A=None;r.B=None
    return r


def _joint_solver(monkeypatch):
    P=object.__new__(P2);P.cfg=config();P.M=2;P.scales=np.asarray(P.cfg['p2']['scales'])
    P.progress_log=None;P.Emax=70000.;P.Pmax=1.;P.delta=2.;P.plan=SimpleNamespace(Ecpu=0.)
    P.altitude_lock_tolerance_m=1.0
    P.altitude_reference_boundary=np.array([100.,100.,100.])
    P.altitude_reference_fine=np.array([100.,100.,100.,100.,100.])
    events=[];P._event=events.append;P.geometry=lambda r:np.zeros((90,6))
    cand=_rep(.8,99.,[100,100.3,101.3,100.4,100.2],[100,101.1,100.2])
    local=cand
    repaired=_rep(.01,99.2,[100,100.2,100.8,100.3,100.1],[100,100.7,100.1])
    class I:
        def run(self,U,with_jac=False,**kw):return local if with_jac else repaired
    class S:
        def all(self,g):return np.full(90,.1),['optimal']*90
    P.integ=I();P.isac=S();P.audit=lambda r,p,s:{'feasible':True,'E_total_J':130.,'checks':{'all':True}}
    def qp(local,cfg,scales,incumbent_E,max_scaled_change,event_callback=None,adjoint_rows=None,
           altitude_reference=None,altitude_lock_tolerance_m=None):
        assert altitude_reference is not None
        assert altitude_lock_tolerance_m==pytest.approx(.95)
        du=np.zeros_like(local.controls);du[0,0]=1.
        return du,{'status':'REPAIR_QP_OK','predicted_position_m':.01}
    monkeypatch.setattr(repair_module,'solve_true_endpoint_repair_qp',qp)
    return P,events,cand,repaired


def test_joint_altitude_endpoint_repair_accepts_true_feasible_candidate(monkeypatch):
    P,events,cand,repaired=_joint_solver(monkeypatch)
    inc=_rep(0.,100.,[100]*5,[100]*3)
    out=P._try_true_endpoint_repair(cand.controls,cand,inc,4,1,1.,0.001,
                                    {'predicted_drop_J':1.0},
                                    allow_altitude_lock_failure=True)
    assert out is not None and out['accepted']
    assert out['reason']=='TRUE_ALTITUDE_ENDPOINT_REPAIR_BEMT_ISAC_ACCEPTED'
    assert out['candidate_terminal_error']==pytest.approx(.01)
    assert out['repair_metadata']['trigger_mode']=='ALTITUDE_LOCK_JOINT'
    start=next(e for e in events if e['stage']=='endpoint_repair_start')
    assert start['trigger_mode']=='ALTITUDE_LOCK_JOINT'
    assert start['repair_trust_cap']==pytest.approx(.00075)


def test_joint_repair_does_not_expand_trust_after_accept():
    P=object.__new__(P2);P.cfg=config()
    nxt,reason=P._updated_trust_after_accept(
        .001,.95,1.0,.001,
        {'trigger_mode':'ALTITUDE_LOCK_JOINT','initial_terminal_error_m':.8,
         'repair_iterations':1,'repair_gamma':1.0})
    assert nxt<=.001+1e-15
    assert 'ALTITUDE_JOINT' in reason


def test_joint_repair_rejects_nonlocal_altitude_overshoot(monkeypatch):
    P,events,cand,_=_joint_solver(monkeypatch)
    cand.fine[:,2]=[100,100,104,100,100]
    inc=_rep(0.,100.,[100]*5,[100]*3)
    out=P._try_true_endpoint_repair(cand.controls,cand,inc,4,1,1.,0.001,
                                    {'predicted_drop_J':1.0},
                                    allow_altitude_lock_failure=True)
    assert out is None
    assert any(e['stage']=='altitude_endpoint_repair_skipped' for e in events)
