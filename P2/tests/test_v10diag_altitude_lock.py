import numpy as np
from types import SimpleNamespace
from p2.optimizer import P2


def _solver_with_ref(tol=1.0):
    s=P2.__new__(P2)
    s.altitude_lock_tolerance_m=float(tol)
    s.altitude_reference_boundary=np.array([100.,101.,100.])
    s.altitude_reference_fine=np.array([100.,100.5,101.,100.5,100.])
    return s


def test_altitude_lock_metrics_accept_inside_full_fine_tube():
    s=_solver_with_ref(1.0)
    rep=SimpleNamespace(boundary=np.column_stack([np.zeros(3),np.zeros(3),np.array([100.2,100.4,99.6])]),
                        fine=np.column_stack([np.zeros(5),np.zeros(5),np.array([100.2,100.9,101.8,99.7,99.3])]))
    m=s._altitude_lock_metrics(rep)
    assert m['enabled']
    assert m['ok']
    assert abs(m['max_abs_fine_deviation_m']-0.8)<1e-12


def test_altitude_lock_metrics_reject_fine_grid_overshoot_even_if_boundaries_ok():
    s=_solver_with_ref(0.5)
    rep=SimpleNamespace(boundary=np.column_stack([np.zeros(3),np.zeros(3),np.array([100.1,101.2,99.8])]),
                        fine=np.column_stack([np.zeros(5),np.zeros(5),np.array([100.1,100.8,101.7,100.4,99.8])]))
    m=s._altitude_lock_metrics(rep)
    assert m['max_abs_boundary_deviation_m']<=0.5
    assert m['max_abs_fine_deviation_m']>0.5
    assert not m['ok']
