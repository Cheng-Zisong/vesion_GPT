from pathlib import Path
import json
import numpy as np

from p2.recourse import FixedP1, ISAC
from run_p2 import create_run_output, _timestamp_score

ROOT=Path(__file__).resolve().parents[1]


def test_active_services_preserve_base_qos():
    cfg=json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))
    plan=FixedP1(ROOT/'data'/'p1_plan_best.csv',cfg)
    isac=ISAC(cfg,plan)
    for n in range(cfg['scenario']['N']):
        d=isac.threshold_details(n)
        if d['offload_bits']>1e-6:
            assert d['gamma_c_required'] >= isac.gamma_c_base*(1-1e-12)
            assert d['gamma_c_required'] >= d['gamma_c_service']*(1-1e-12)
        else:
            assert d['gamma_c_required'] == 0.0
        if d['sensing_bits']>1e-6:
            assert d['gamma_s_required'] >= isac.gamma_s_base*(1-1e-12)
            assert d['gamma_s_required'] >= d['gamma_s_service']*(1-1e-12)
        else:
            assert d['gamma_s_required'] == 0.0


def test_base_qos_matches_p1_final_config():
    cfg=json.loads((ROOT/'config'/'p2_360.json').read_text(encoding='utf-8'))
    assert cfg['isac']['gamma_c_base_dB'] == -2.0
    assert cfg['isac']['gamma_s_base_dB'] == -3.0
    plan=FixedP1(ROOT/'data'/'p1_plan_best.csv',cfg)
    isac=ISAC(cfg,plan)
    assert np.isclose(isac.gamma_c_base,10**(-2/10))
    assert np.isclose(isac.gamma_s_base,10**(-3/10))


def test_timestamped_output_directory(tmp_path):
    out=create_run_output(tmp_path/'result')
    assert out.parent == tmp_path/'result'
    assert out.is_dir()
    # Normal case is YYYYMMDD_HHMMSS; collision fallback appends _NN.
    assert len(out.name)>=15 and out.name[8]=='_'


def test_timestamp_score_prefers_newer_timestamp_folder(tmp_path):
    a=tmp_path/'results'/'20260101_000000'/'p1_plan_best.csv'
    b=tmp_path/'results'/'20261118_120000'/'p1_plan_best.csv'
    a.parent.mkdir(parents=True);b.parent.mkdir(parents=True)
    a.write_text('x\n1\n');b.write_text('x\n1\n')
    assert _timestamp_score(b) > _timestamp_score(a)
