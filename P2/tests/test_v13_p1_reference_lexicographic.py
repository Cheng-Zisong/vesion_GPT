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
    p.M=2
    p.scales=np.ones(4)
    p.Pmax=float(p.cfg['isac']['Pmax'])
    p.state_trust_position_m=1.0
    p.plan=SimpleNamespace(
        sensing=np.array([[1.0],[0.0]]),
        times=np.array([0.0,2.0]),
    )
    p.cfg['scenario']['targets']=[[0.0,0.0,0.0]]
    return p


def test_reference_offset_detects_cumulative_drift_even_if_local_step_is_zero():
    p=obj()
    # P1 reference is x=10 m from target. Current SCP iterate has already drifted
    # to x=12 m. With z=0, local away is zero but cumulative reference excess is 2 m.
    p.lexicographic_reference_geometry=np.array([[10.,0,0,0,0,0],[10.,0,0,0,0,0]])
    p.geometry=lambda rep: np.array([[12.,0,0,0,0,0],[10.,0,0,0,0,0]])
    G=np.zeros((2,6,8)); G[0,0,0]=1.0
    rep=SimpleNamespace(G=G)
    m=p._lexicographic_stage1_metrics(rep,np.ones(8),np.zeros(8))
    assert m['max_target_away_m']==pytest.approx(0.0)
    assert m['current_max_target_reference_excess_m']==pytest.approx(2.0)
    assert m['max_target_reference_excess_m']==pytest.approx(2.0)


def test_moving_closer_reduces_reference_excess():
    p=obj()
    p.lexicographic_reference_geometry=np.array([[10.,0,0,0,0,0],[10.,0,0,0,0,0]])
    p.geometry=lambda rep: np.array([[12.,0,0,0,0,0],[10.,0,0,0,0,0]])
    G=np.zeros((2,6,8)); G[0,0,0]=1.0
    rep=SimpleNamespace(G=G)
    z=np.zeros(8); z[0]=-1.5
    m=p._lexicographic_stage1_metrics(rep,np.ones(8),z)
    assert m['max_target_away_m']==pytest.approx(0.0)
    assert m['max_target_reference_excess_m']==pytest.approx(0.5)


def test_local_away_is_not_penalized_if_candidate_stays_inside_p1_reference_distance():
    p=obj()
    # Current trajectory is 2 m closer than P1. A +1 m local-away step is still
    # 1 m closer than the P1 reference and should have zero reference excess.
    p.lexicographic_reference_geometry=np.array([[10.,0,0,0,0,0],[10.,0,0,0,0,0]])
    p.geometry=lambda rep: np.array([[8.,0,0,0,0,0],[10.,0,0,0,0,0]])
    G=np.zeros((2,6,8)); G[0,0,0]=1.0
    rep=SimpleNamespace(G=G)
    z=np.zeros(8); z[0]=1.0
    m=p._lexicographic_stage1_metrics(rep,np.ones(8),z)
    assert m['max_target_away_m']==pytest.approx(1.0)
    assert m['max_target_reference_excess_m']==pytest.approx(0.0)


def test_reference_distance_model_handles_multiple_active_targets():
    p=obj()
    p.cfg['scenario']['targets']=[[0.,0.,0.],[20.,0.,0.]]
    p.plan=SimpleNamespace(sensing=np.array([[1.0,1.0],[0.0,0.0]]),times=np.array([0.,2.]))
    p.lexicographic_reference_geometry=np.array([[10.,0,0,0,0,0],[10.,0,0,0,0,0]])
    p.geometry=lambda rep: np.array([[11.,0,0,0,0,0],[10.,0,0,0,0,0]])
    G=np.zeros((2,6,8)); G[0,0,0]=1.0
    rep=SimpleNamespace(G=G)
    rows,meta,offsets=p._sensing_distance_rows_scaled(rep,np.ones(8))
    assert rows.shape==(2,8)
    assert len(meta)==2
    # From x=10 to x=11: farther from target 1 by +1 m, closer to target 2 by -1 m.
    assert sorted(offsets.tolist())==pytest.approx([-1.0,1.0])


def test_state_diagnostic_reports_reference_excess_of_true_candidate():
    p=obj()
    p.geometry=lambda rep:np.asarray(rep.geom,float)
    p.lexicographic_reference_geometry=np.array([[10.,0,0,0,0,0],[10.,0,0,0,0,0]])
    G=np.zeros((2,6,8)); G[0,0,0]=1.; G[1,0,0]=2.
    parent=SimpleNamespace(G=G,geom=np.array([[10.,0,0,0,0,0],[10.,0,0,0,0,0]]))
    cand=SimpleNamespace(geom=np.array([[11.5,0,0,0,0,0],[10.,0,0,0,0,0]]))
    U0=np.zeros((2,4)); U1=U0.copy(); U1[0,0]=1.0
    d=p._state_trust_diagnostics(parent,cand,U0,U1)
    assert d['max_active_target_reference_excess_m']==pytest.approx(1.5)
