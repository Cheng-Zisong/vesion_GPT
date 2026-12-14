from __future__ import annotations
import json
from pathlib import Path
from p2.optimizer import P2

ROOT=Path(__file__).resolve().parents[1]

def cfg():
    return json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))

def bare():
    p=object.__new__(P2)
    p.cfg=cfg()
    p.state_trust_position_m=0.05
    return p

def good_raw(defect=0.005):
    return {'available':True,'constraint_model_defect_m':defect,
            'max_linearization_defect_m':defect,'max_actual_step_m':0.04}

def good_comp(defect=0.004):
    return {'available':True,'max_composite_defect_m':defect}

def test_v19_config_enables_constraint_model_gate():
    p2=cfg()['p2']
    assert p2['control_trust_constraint_model_gate_enabled'] is True
    assert p2['control_trust_constraint_expand_defect_ratio'] == 0.25
    assert p2['control_trust_constraint_contract_defect_ratio'] == 1.0
    assert p2['control_trust_composite_expand_defect_ratio'] == 0.25

def test_energy_agreement_cannot_expand_when_raw_constraint_model_is_bad():
    p=bare();t=1e-4
    nxt,reason=p._updated_trust_after_accept(
        t,1.0,1.0,t,
        raw_state_diagnostics=good_raw(0.08),
        composite_state_diagnostics=good_comp(0.005),
        state_trust_position_m=0.05)
    assert nxt < t
    assert reason == 'CONSTRAINT_MODEL_DEFECT_CONTRACT'

def test_good_energy_and_constraint_models_can_expand():
    p=bare();t=1e-4
    nxt,reason=p._updated_trust_after_accept(
        t,1.0,1.0,t,
        raw_state_diagnostics=good_raw(0.005),
        composite_state_diagnostics=good_comp(0.004),
        state_trust_position_m=0.05)
    assert nxt > t
    assert reason == 'MODEL_AGREEMENT_EXPAND'

def test_bad_composite_repair_model_blocks_expansion():
    p=bare();t=1e-4
    nxt,reason=p._updated_trust_after_accept(
        t,1.0,1.0,t,
        raw_state_diagnostics=good_raw(0.005),
        composite_state_diagnostics=good_comp(0.08),
        state_trust_position_m=0.05)
    assert nxt < t
    assert reason == 'COMPOSITE_REPAIR_MODEL_DEFECT_CONTRACT'

def test_optimizer_logs_raw_and_composite_accounting():
    src=(ROOT/'p2'/'optimizer.py').read_text(encoding='utf-8')
    assert 'projected_scp_model_accounting' in src
    assert 'raw_stage1_diagnostics' in src
    assert 'composite_repair_diagnostics' in src
    assert '_stage1_constraint_model_diagnostics' in src
    assert '_composite_repair_model_diagnostics' in src
