from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from p2.optimizer import P2
from p2.endpoint_repair import endpoint_repair_trigger_mode

ROOT=Path(__file__).resolve().parents[1]

def cfg():
    return json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))

def rep(err):
    return SimpleNamespace(stats={'terminal_pos_error':float(err)})

def bare_p2():
    P=object.__new__(P2)
    P.cfg=cfg()
    return P

def test_robust_damped_repair_fills_old_3p5m_cliff_but_stays_bounded():
    c=cfg()
    assert endpoint_repair_trigger_mode(rep(3.49),c)=='EXTENDED_GUARDED'
    assert endpoint_repair_trigger_mode(rep(3.587484),c)=='ROBUST_DAMPED'
    assert endpoint_repair_trigger_mode(rep(8.0),c)=='ROBUST_DAMPED'
    assert endpoint_repair_trigger_mode(rep(8.0001),c) is None

def test_gross_defect_shrinks_trust_before_qp_rebuild():
    P=bare_p2()
    # The v14 first full step had ~265 m endpoint defect at trust=0.005.
    t=P._suggest_trust_from_nonlinear_defect(0.005,265.0)
    assert 5e-5 <= t < 0.001
    assert t == 0.0005  # bounded 0.1 shrink factor by design
    # Moderate defects do not collapse directly to the minimum trust.
    t2=P._suggest_trust_from_nonlinear_defect(0.000192,3.587484)
    assert 5e-5 <= t2 < 0.000192

def test_convergence_rejects_microstep_even_when_physical_drop_is_small():
    P=bare_p2()
    ok,info=P._convergence_observation(0.02,2.0,0.01,None)
    assert not ok
    assert info['effective_predicted_drop_J']==0.02

def test_convergence_requires_small_physical_and_model_drop_for_full_step():
    P=bare_p2()
    ok,_=P._convergence_observation(0.04,0.08,1.0,None)
    assert ok
    ok2,_=P._convergence_observation(0.04,0.2,1.0,None)
    assert not ok2

def test_robust_multistep_repair_not_counted_as_convergence():
    P=bare_p2()
    ok,_=P._convergence_observation(0.01,0.02,1.0,
                                    {'trigger_mode':'ROBUST_DAMPED','repair_iterations':2})
    assert not ok
