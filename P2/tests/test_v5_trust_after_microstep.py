"""v5 regression: a physical microstep must not expand the next trust region."""
from pathlib import Path
import json
import numpy as np
import pytest
from p2.optimizer import P2

ROOT=Path(__file__).resolve().parents[1]


def cfg():
    return json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))


def make_p2():
    obj=object.__new__(P2)
    obj.cfg=cfg()
    return obj


def test_v4_run_evidence_tiny_alpha_contracts_even_if_ratio_is_near_one():
    obj=make_p2()
    alpha=0.005738154700716954
    trust,reason=obj._updated_trust_after_accept(0.005,1.0016029667544888,alpha,alpha*0.005)
    assert reason=='PHYSICAL_ACCEPTED_STEP_CONTRACT'
    assert trust<=0.005
    floor=obj.cfg['p2']['trust_min']
    assert trust==pytest.approx(max(floor,min(0.005,1.5*alpha*0.005)))
    assert trust<=1e-4


def test_near_full_well_predicted_steps_can_expand():
    obj=make_p2()
    trust,reason=obj._updated_trust_after_accept(0.005,0.99,1.0,0.004)
    assert reason=='MODEL_AGREEMENT_EXPAND'
    assert abs(trust-0.007)<1e-12


def test_small_alpha_only_decreases_trust():
    obj=make_p2()
    for a in [0.0001,0.01,0.1,0.499]:
        trust,reason=obj._updated_trust_after_accept(0.005,1.0,a,max(1e-9,a*0.002))
        assert 0.0<trust<=0.005
        assert reason=='PHYSICAL_ACCEPTED_STEP_CONTRACT'


def test_floor_is_kept_and_bad_step_cannot_expand():
    obj=make_p2()
    trust,reason=obj._updated_trust_after_accept(0.005,1.0,0.001,float('nan'))
    assert trust==0.0025
    assert reason=='INVALID_STEP_CONTRACT'
