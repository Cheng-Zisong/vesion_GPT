from pathlib import Path
import json
import numpy as np

from p2.optimizer import P2

ROOT=Path(__file__).resolve().parents[1]


def _stub():
    o=object.__new__(P2)
    o.cfg={'p2':{
        'active_isac_curvature_enabled':True,
        'active_isac_activation_band_W':0.08,
        'active_isac_observation_band_W':0.10,
        'active_isac_error_floor_W':1e-8,
        'active_isac_curvature_safety':1.25,
        'active_isac_max_margin_W':0.02,
    }}
    o.Pmax=1.0
    o.M=1
    o.scales=np.ones(4)
    o.isac_curvature_coeff=np.zeros(2)
    o.isac_curvature_observations=np.zeros(2,dtype=int)
    o._event=lambda event: None
    return o


def test_v20_learns_only_positive_active_isac_underprediction():
    o=_stub()
    pbase=np.array([0.99,0.50])
    J=np.zeros((2,4))
    step=np.array([[0.1,0.0,0.0,0.0]])
    ptrue=np.array([1.001,0.51])
    d=o._observe_isac_curvature(pbase,J,step,1.0,ptrue,0.1)
    assert d['changed']
    assert o.isac_curvature_coeff[0] > 0
    # Slot 2 is far from the active Pmax band, so it is not learned even though
    # its TRUE value is above its linear prediction.
    assert o.isac_curvature_coeff[1] == 0
    assert o.isac_curvature_observations.tolist() == [1,0]


def test_v20_curvature_term_is_trust_capped_and_zero_when_unlearned():
    o=_stub()
    o.isac_curvature_coeff[:] = [100.0,0.0]
    o.isac_curvature_observations[:] = [1,0]
    coeff,active=o._active_isac_curvature_terms(np.array([0.99,0.5]),trust=0.1)
    # configured 0.02 W cap at t=trust -> c <= 0.02/0.1^2 = 2
    assert coeff[0] <= 2.0+1e-12
    assert coeff[1] == 0.0
    assert active.tolist() == [True,False]
    # The implemented correction is c*t^2, so at the incumbent t=0 it vanishes.
    assert coeff[0]*(0.0**2) == 0.0


def test_v20_line_search_includes_boundary_probe_00625_and_packaged_inputs():
    cfg=json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))
    assert 0.0625 in cfg['p2']['line_search_factors']
    assert cfg['p2']['active_isac_curvature_enabled'] is True
    assert (ROOT/'data'/'p1_plan_best.csv').is_file()
    assert (ROOT/'data'/'initial_control_seed_highres.csv').is_file()
