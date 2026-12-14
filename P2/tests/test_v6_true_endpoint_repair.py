"""v6: R113-style TRUE candidate-local endpoint correction safety regressions.

All tests are deterministic; no claim of a complete 180 s SOCP/SCP solve.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from p2.optimizer import P2
from p2.endpoint_repair import endpoint_repair_eligible,predict_min_norm_scaled_step
import p2.endpoint_repair as repair_module

ROOT=Path(__file__).resolve().parents[1]


def config():
    cfg=json.loads((ROOT/'config/p2_360.json').read_text(encoding='utf-8'))
    cfg['p2']['M']=2
    return cfg


def flight_rep(err=1.0,E=99.0,alt=100.0,U=None):
    if U is None:U=np.zeros((2,4))
    boundary=np.zeros((3,13));boundary[-1,:3]=[550+err,550,100]
    stats={'terminal_pos_error':err,'terminal_speed':0.01,
           'alt_min':alt,'roll_abs_max':0.1,'pitch_abs_max':0.1,
           'rotor_min':390.,'rotor_max':440.}
    return SimpleNamespace(Eprop=E,stats=stats,controls=U,boundary=boundary,
                           terminal_J=np.zeros((13,8)),path_J=np.zeros((3,3,8)))


def fake_solver(monkeypatch,correction=1.0):
    def f(local,cfg,scales,incumbent_E,trust,event_callback=None,adjoint_rows=None):
        du=np.zeros_like(local.controls)
        du[0,0]=correction
        return du,{'status':'REPAIR_QP_OK','predicted_position_m':0.010}
    monkeypatch.setattr(repair_module,'solve_true_endpoint_repair_qp',f)


def setup_fake_P(energy_at_repaired=98.9, audit_feasible=True):
    P=object.__new__(P2)
    P.cfg=config();P.M=2;P.scales=np.asarray(P.cfg['p2']['scales'])
    P.progress_log=None;P.Emax=70000.;P.Pmax=1.;P.delta=2.
    P.plan=SimpleNamespace(Ecpu=0.)
    events=[];P._event=events.append
    P.geometry=lambda rep:np.zeros((90,6))
    class IntegratorMock:
        def __init__(self):self.jac_calls=0;self.physical_calls=0
        def run(self,U,with_jac=False,**kwargs):
            if with_jac:
                self.jac_calls+=1
                return flight_rep(err=1.,E=99.,U=U)
            self.physical_calls+=1
            return flight_rep(err=0.01,E=energy_at_repaired,U=U)
    class ISACMock:
        def __init__(self):self.calls=0
        def all(self,geom):
            self.calls+=1
            return np.full(90,0.1),['optimal']*90
    P.integ=IntegratorMock();P.isac=ISACMock()
    P.audit=lambda r,p,s:{'feasible':audit_feasible,'E_total_J':r.Eprop+30.,
                           'checks':{'recourse_Pmax':audit_feasible}}
    return P,events


def test_repair_eligibility_requires_endpoint_only_and_energy_gain():
    cfg=config()
    assert endpoint_repair_eligible(flight_rep(),100.,cfg)
    assert not endpoint_repair_eligible(flight_rep(err=8.1),100.,cfg)
    assert not endpoint_repair_eligible(flight_rep(E=99.999),100.,cfg)
    assert not endpoint_repair_eligible(flight_rep(alt=59.),100.,cfg)
    assert not endpoint_repair_eligible(flight_rep(err=0.01),100.,cfg)


def test_true_repair_relinearizes_and_accepts_only_after_full_socp(monkeypatch):
    fake_solver(monkeypatch)
    P,events=setup_fake_P()
    cand=flight_rep();inc=flight_rep(err=0.0,E=100.)
    result=P._try_true_endpoint_repair(cand.controls,cand,inc,1,1,1.,0.005,{'predicted_drop_J':1.})
    assert result is not None and result['accepted']
    assert result['reason']=='TRUE_ENDPOINT_REPAIR_BEMT_ISAC_ACCEPTED'
    assert result['physical_drop_J']==pytest.approx(1.1)
    assert result['candidate_terminal_error']==pytest.approx(0.01)
    assert P.integ.jac_calls==1 and P.integ.physical_calls==1
    assert P.isac.calls==1
    assert any(e['stage']=='endpoint_repair_accepted' for e in events)


def test_true_repair_energy_loss_is_rejected_before_socp(monkeypatch):
    fake_solver(monkeypatch)
    P,events=setup_fake_P(energy_at_repaired=100.5)
    cand=flight_rep();inc=flight_rep(err=0.0,E=100.)
    result=P._try_true_endpoint_repair(cand.controls,cand,inc,1,1,1.,0.005,{'predicted_drop_J':1.})
    assert result is None
    assert P.isac.calls==0
    assert any(e['stage']=='endpoint_repair_failed' for e in events)


def test_true_repair_requires_socp_audit_even_for_accurate_endpoint(monkeypatch):
    fake_solver(monkeypatch)
    P,events=setup_fake_P(audit_feasible=False)
    cand=flight_rep();inc=flight_rep(err=0.0,E=100.)
    result=P._try_true_endpoint_repair(cand.controls,cand,inc,1,1,1.,0.005,{'predicted_drop_J':1.})
    assert result is None
    assert P.isac.calls>=1
    assert not any(e['stage']=='endpoint_repair_accepted' for e in events)


def test_candidate_does_not_run_repair_on_other_path_failure():
    P,events=setup_fake_P()
    cfg=P.cfg
    cfg['p2']['adaptive_endpoint_backtracking']=False
    cfg['p2']['line_search_factors']=[1.0]
    P.integ.run=lambda U,with_jac=False,**k: flight_rep(err=1.,E=99.,alt=59.,U=U)
    def forbidden(*a,**kw):raise AssertionError('Nonendpoint failure must never trigger repair')
    P._try_true_endpoint_repair=forbidden
    step=np.zeros((2,4));step[:,0]=1.
    results=list(P._candidate_backtracking(np.zeros((2,4)),step,flight_rep(err=0.,E=100.),
                                           1,1,0.005,{'predicted_drop_J':1.},
                                           enable_true_repair=True))
    assert len(results)==1 and not results[0]['accepted']
    assert P.isac.calls==0


def test_true_repair_can_be_disabled_for_matched_ab_comparison():
    P,events=setup_fake_P()
    cfg=P.cfg
    cfg['p2']['adaptive_endpoint_backtracking']=False
    cfg['p2']['line_search_factors']=[1.0]
    P.integ.run=lambda U,with_jac=False,**k:flight_rep(err=1.,E=99.,U=U)
    def forbidden(*a,**kw):raise AssertionError('Repair must be disabled')
    P._try_true_endpoint_repair=forbidden
    step=np.zeros((2,4));step[:,0]=1.
    results=list(P._candidate_backtracking(np.zeros((2,4)),step,flight_rep(err=0.,E=100.),
                                           1,1,0.005,{'predicted_drop_J':1.},
                                           enable_true_repair=False))
    assert len(results)==1 and not results[0]['accepted']
    assert P.isac.calls==0


def test_minimum_norm_predictor_is_only_an_affine_preconditioner():
    cfg=config();M=2;scales=np.asarray(cfg['p2']['scales'])
    r=flight_rep(err=1.0)
    r.boundary[-1,:3]=np.asarray(cfg['scenario']['qe'])+[1,.3,-.4]
    scale=np.repeat(scales,M)
    r.terminal_J[0,0]=1/scale[0]
    r.terminal_J[1,2]=2/scale[2]
    r.terminal_J[2,4]=4/scale[4]
    z,error=predict_min_norm_scaled_step(r,cfg,scales)
    affine=np.array([1,.3,-.4])+(r.terminal_J[:3]*scale[None,:])@z
    assert error==pytest.approx(np.linalg.norm([1,.3,-.4]))
    assert np.linalg.norm(affine)<1e-8
    assert z.shape==(8,)


def test_repair_qp_real_cvxpy_backend_if_available():
    pytest.importorskip('cvxpy')
    from p2.endpoint_repair import solve_true_endpoint_repair_qp
    cfg=config();M=2;scales=np.asarray(cfg['p2']['scales'],float)
    U=np.tile([4*400.0**2,0.,0.,0.],(M,1))
    rep=flight_rep(err=1.,E=99.,U=U)
    rep.boundary[:,2]=100.
    rep.terminal_J[0,0]=1e4/scales[0]
    dU,info=solve_true_endpoint_repair_qp(rep,cfg,scales,100.,0.005)
    assert dU is not None,info
    dz=np.asarray(dU).T.reshape(-1)
    physical_q=rep.boundary[-1,:3]+rep.terminal_J[:3]@dz
    assert np.linalg.norm(physical_q-np.asarray(cfg['scenario']['qe']))<0.0151
    assert info['status']=='REPAIR_QP_OK'


def test_physical_rk4_fresh_adjoint_matches_forward_terminal_sensitivities():
    from p2.flight import Integrator
    cfg=config();integ=Integrator(cfg)
    omega=integ.flight.bemt.omega_hover
    U=np.tile([4*omega**2,0.,0.,0.],(cfg['p2']['M'],1))
    r=integ.run(U,True)
    backward=P2.jac_endpoint(r)[:4]
    forward=np.vstack([r.terminal_J[12],r.terminal_J[:3]])
    assert np.allclose(backward,forward,rtol=1e-10,atol=1e-10)
