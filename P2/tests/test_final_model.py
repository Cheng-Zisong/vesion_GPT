from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]

def test_final_config_uses_formal_joint_objective():
    cfg=json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))
    p2=cfg['p2']
    assert p2['objective_mode'] == 'PROPULSION_PLUS_RF'
    assert 'diagnostic_objective_mode' not in p2
    assert p2['objective_epsilon_J'] == 0.005
    assert p2['convergence_objective_drop_J'] == 0.05
    assert cfg['model_revision']['name'] == 'P2_FINAL_QOS_AUTORUN'
    assert cfg['model_revision']['formal_p2_objective'] == 'E_PROP_PLUS_RF_RECOURSE'

def test_zero_path_inputs_present():
    assert (ROOT/'data'/'p1_plan_best.csv').is_file()
    assert (ROOT/'data'/'initial_control_seed_highres.csv').is_file()

def test_final_entrypoint_writes_formal_metadata():
    text=(ROOT/'run_p2.py').read_text(encoding='utf-8')
    assert "p2_model_mode.json" in text
    assert "E_PROP_PLUS_RF_RECOURSE" in text
    assert "p2_diagnostic_mode.json" not in text
    assert "--objective-mode" not in text
    assert "--recourse-pmax-W" not in text
    assert "--plan-search-root" in text
    assert "p2_qos_thresholds.csv" in text
    assert "result/<YYYYMMDD_HHMMSS>/" in text
