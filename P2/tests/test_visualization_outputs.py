import json
from pathlib import Path

import numpy as np
import pandas as pd

from p2.visualization import generate_comparison_plots


def _traj(path: Path, shift: float):
    t=np.arange(0.0,2.5,0.5)
    x=10*t + shift*np.sin(t)
    y=2*t + shift*np.cos(t)
    z=100 + shift*np.sin(2*t)
    vx=np.gradient(x,t);vy=np.gradient(y,t);vz=np.gradient(z,t)
    p=300 + shift*3*np.sin(t[:-1])
    E=np.concatenate(([0.0],np.cumsum(p*np.diff(t))))
    pd.DataFrame({
        'time_s':t,'x_m':x,'y_m':y,'z_m':z,
        'vx_m_s':vx,'vy_m_s':vy,'vz_m_s':vz,
        'phi_rad':0.0,'theta_rad':0.0,'psi_rad':0.0,
        'phi_dot':0.0,'theta_dot':0.0,'psi_dot':0.0,'Eprop_J':E,
    }).to_csv(path,index=False)


def test_generate_all_comparison_outputs(tmp_path):
    b=tmp_path/'baseline_trajectory.csv';f=tmp_path/'p2_final_trajectory.csv'
    _traj(b,0.0);_traj(f,1.0)
    cfg={'scenario':{'bs':[4,5,0],'targets':[[1,2,0],[3,4,0]]}}
    metrics=generate_comparison_plots(b,f,tmp_path,cfg)
    for name in ('height_compare.png','trajectory2d_compare.png','speed_compare.png',
                 'power_compare.png','position_deviation.png','trajectory_comparison_metrics.json'):
        p=tmp_path/name
        assert p.exists() and p.stat().st_size>0
    loaded=json.loads((tmp_path/'trajectory_comparison_metrics.json').read_text())
    assert loaded['max_3d_position_deviation_m']>0
    assert metrics['max_abs_altitude_change_m']>0


def test_later_round_plot_keeps_original_initial_trajectory_dashed(tmp_path, monkeypatch):
    import matplotlib.axes

    previous = tmp_path / "previous_round.csv"
    final = tmp_path / "final_round.csv"
    initial = tmp_path / "original_initial.csv"
    _traj(previous, 0.6)
    _traj(final, 1.2)
    _traj(initial, 0.0)

    original_plot = matplotlib.axes.Axes.plot
    dashed_reference_styles = []

    def tracking_plot(self, *args, **kwargs):
        if kwargs.get("label") == "Original initial trajectory":
            dashed_reference_styles.append(kwargs.get("linestyle"))
        return original_plot(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", tracking_plot)
    metrics = generate_comparison_plots(previous, final, tmp_path, reference_csv=initial)

    assert dashed_reference_styles
    assert all(style == "--" for style in dashed_reference_styles)
    assert metrics["reference_is_same_as_current_input"] is False
    copied = pd.read_csv(tmp_path / "initial_reference_trajectory.csv")
    expected = pd.read_csv(initial)
    assert np.allclose(copied[["x_m", "y_m", "z_m"]], expected[["x_m", "y_m", "z_m"]])
