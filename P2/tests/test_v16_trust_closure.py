from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from p2.optimizer import P2

ROOT=Path(__file__).resolve().parents[1]

def cfg():
    return json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))

def bare_p2():
    P=object.__new__(P2)
    P.cfg=cfg()
    P.state_trust_position_m=0.25
    return P

def test_gross_rebuild_covers_terminal_position_plus_speed_failure():
    assert P2._endpoint_related_failure_set({'terminal_position'})
    assert P2._endpoint_related_failure_set({'terminal_position','terminal_speed'})
    assert not P2._endpoint_related_failure_set({'terminal_speed'})
    assert not P2._endpoint_related_failure_set({'terminal_position','pitch'})

def test_state_tube_checks_every_scheduler_slot():
    assert cfg()['p2']['state_tube_slot_stride']==1

def test_true_state_trust_gate_rebuilds_when_repaired_step_escapes_tube():
    P=bare_p2()
    P._state_trust_diagnostics=lambda *a,**k:{
        'available':True,'max_actual_component_step_m':1.0,
        'max_actual_step_m':1.0,'rms_actual_step_m':0.5,
        'max_linear_step_m':0.2,'max_linear_component_step_m':0.2,
        'max_linearization_defect_m':0.8,'max_defect_component_m':0.8,
        'rms_linearization_defect_m':0.3,
        'max_active_target_away_m':0.0,'max_active_target_reference_excess_m':0.0}
    rebuild,suggested,diag=P._physical_state_trust_rebuild(None,None,None,None,0.001)
    assert rebuild
    assert 5e-5 <= suggested < 0.001
    assert diag['max_actual_component_step_m']==1.0

def test_true_state_trust_gate_accepts_step_inside_tube_tolerance():
    P=bare_p2()
    P._state_trust_diagnostics=lambda *a,**k:{
        'available':True,'max_actual_component_step_m':0.26}
    rebuild,suggested,_=P._physical_state_trust_rebuild(None,None,None,None,0.001)
    assert not rebuild
    assert suggested is None

def test_material_endpoint_repair_cannot_expand_control_trust():
    P=bare_p2()
    nxt,reason=P._updated_trust_after_accept(
        1e-4,1.0,1.0,9e-5,
        {'trigger_mode':'STANDARD','repair_iterations':1,
         'initial_terminal_error_m':1.5,'repair_gamma':1.0})
    assert nxt <= 1e-4 + 1e-15
    assert 'REPAIR_DEFECT_NO_EXPAND' in reason
