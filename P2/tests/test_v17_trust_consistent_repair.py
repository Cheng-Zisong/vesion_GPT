from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]

def test_v17_config_enables_repair_state_trust():
    cfg=json.loads((ROOT/'config'/'p2_360.json').read_text())
    p2=cfg['p2']
    assert p2['repair_state_trust_enabled'] is True
    assert p2['repair_state_trust_inner_factor'] == 1.0


def test_endpoint_repair_has_parent_state_trust_constraints():
    src=(ROOT/'p2'/'endpoint_repair.py').read_text()
    assert 'state_trust_reference_geometry' in src
    assert 'state_trust_position_m' in src
    assert 'state_trust_constraint_rows' in src
    assert "pred=offset[ns,kk]+radius*(row@y)" in src


def test_optimizer_passes_parent_geometry_to_repair():
    src=(ROOT/'p2'/'optimizer.py').read_text()
    assert 'state_trust_reference_geometry=np.asarray(self.geometry(incumbent),float)[:,:3]' in src
    assert "state_trust_position_m=(self._state_trust_axes_m() if p2.get('v25_expand_xy_trust',False) else float(self._current_state_trust_position_m()))" in src


def test_trust_floor_backtracks_instead_of_rebuilding_same_qp():
    src=(ROOT/'p2'/'optimizer.py').read_text()
    assert 'BACKTRACK_AT_TRUST_FLOOR' in src
    assert "'request_qp_rebuild':bool(can_rebuild)" in src

def test_run_p2_clears_stale_error_report():
    src=(ROOT/'run_p2.py').read_text()
    assert "stale_error=out/'error_report.json'" in src
    assert 'stale_error.unlink()' in src
