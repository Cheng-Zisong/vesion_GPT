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
    p.M=p.cfg['p2']['M']
    p.scales=np.asarray(p.cfg['p2']['scales'],float)
    p.Pmax=float(p.cfg['isac']['Pmax'])
    p.state_trust_position_m=float(p.cfg['p2']['state_trust_initial_m'])
    return p


def test_adaptive_state_trust_contracts_on_true_linearization_defect():
    p=obj();cur=1.0
    diag={'available':True,'max_linearization_defect_m':0.50,'max_actual_step_m':0.8}
    nxt,reason=p._updated_state_trust_after_accept(cur,diag,0.95,{'max_pmin_W':0.8})
    assert nxt==pytest.approx(0.75)
    assert 'NONLINEAR_DEFECT' in reason


def test_adaptive_state_trust_contracts_near_isac_power_boundary():
    p=obj();cur=1.0
    diag={'available':True,'max_linearization_defect_m':0.02,'max_actual_step_m':0.8}
    nxt,reason=p._updated_state_trust_after_accept(cur,diag,0.98,{'max_pmin_W':0.97})
    assert nxt==pytest.approx(0.75)
    assert 'LOW_ISAC_MARGIN' in reason


def test_adaptive_state_trust_expands_only_for_good_model_and_healthy_margin():
    p=obj();cur=1.0
    diag={'available':True,'max_linearization_defect_m':0.03,'max_actual_step_m':0.8}
    nxt,reason=p._updated_state_trust_after_accept(cur,diag,0.98,{'max_pmin_W':0.80})
    assert nxt==pytest.approx(1.15)
    assert reason=='STATE_TRUST_EXPAND_GOOD_MODEL'


def test_multi_iteration_repair_holds_state_trust_even_with_good_ratio():
    p=obj();cur=1.0
    diag={'available':True,'max_linearization_defect_m':0.03,'max_actual_step_m':0.8}
    meta={'trigger_mode':'STANDARD','repair_iterations':2}
    nxt,reason=p._updated_state_trust_after_accept(cur,diag,0.99,{'max_pmin_W':0.8},meta)
    assert nxt==pytest.approx(cur)
    assert reason=='STATE_TRUST_REPAIR_HOLD'


def test_sensing_distance_row_positive_means_moving_away():
    p=obj();p.M=2;p.scales=np.array([1.,1.,1.,1.])
    p.cfg['scenario']['targets']=[[0.,0.,0.]]
    p.plan=SimpleNamespace(sensing=np.array([[1.],[0.]]),times=np.array([0.,2.]))
    # q=(10,0,0), so +x is moving farther. Only first raw control changes x.
    p.geometry=lambda rep:np.array([[10.,0.,0.,0.,0.,0.],[10.,0.,0.,0.,0.,0.]])
    G=np.zeros((2,6,8));G[0,0,0]=2.0
    rep=SimpleNamespace(G=G)
    invD=np.ones(8)
    rows,meta,offsets=p._sensing_distance_rows_scaled(rep,invD)
    assert rows.shape==(1,8)
    assert rows[0,0]==pytest.approx(2.0)
    assert meta[0]['target']==1
    assert offsets[0]==pytest.approx(0.0)
    assert float(rows[0]@np.array([1.,0,0,0,0,0,0,0]))>0


def test_lexicographic_metrics_detect_target_away_and_position_step():
    p=obj();p.M=2;p.scales=np.array([1.,1.,1.,1.])
    p.cfg['scenario']['targets']=[[0.,0.,0.]]
    p.plan=SimpleNamespace(sensing=np.array([[1.],[0.]]),times=np.array([0.,2.]))
    p.geometry=lambda rep:np.array([[10.,0,0,0,0,0],[10.,0,0,0,0,0]])
    G=np.zeros((2,6,8));G[0,0,0]=1.;G[1,1,0]=1.
    rep=SimpleNamespace(G=G)
    m=p._lexicographic_stage1_metrics(rep,np.ones(8),np.array([1.,0,0,0,0,0,0,0]))
    assert m['max_target_away_m']==pytest.approx(1.0)
    assert m['max_position_step_m']>=1.0


def test_state_trust_diagnostic_uses_true_minus_linear_state_step():
    p=obj();p.M=2
    p.plan=SimpleNamespace(sensing=np.zeros((2,1)),times=np.array([0.,2.]))
    p.cfg['scenario']['targets']=[[0.,0.,0.]]
    # Two scheduler points from geometry helper.
    p.geometry=lambda rep:np.asarray(rep.geom,float)
    G=np.zeros((2,6,8));G[0,0,0]=1.;G[1,0,0]=2.
    parent=SimpleNamespace(G=G,geom=np.zeros((2,6)))
    cand=SimpleNamespace(geom=np.array([[1.1,0,0,0,0,0],[2.3,0,0,0,0,0]]))
    U0=np.zeros((2,4));U1=U0.copy();U1[0,0]=1.0
    d=p._state_trust_diagnostics(parent,cand,U0,U1)
    assert d['available']
    assert d['max_linear_step_m']==pytest.approx(2.0)
    assert d['max_actual_step_m']==pytest.approx(2.3)
    assert d['max_linearization_defect_m']==pytest.approx(0.3)
