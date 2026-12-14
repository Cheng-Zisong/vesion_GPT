from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate_initial_trajectory import build_model
from flight.config import load_config
from flight.dynamics import hover_initial_state, hover_control, control_to_rotor_speeds, rotor_speeds_to_control


def get_model():
    cfg = load_config(ROOT / "config" / "baseline_k3.yaml")
    dynamics, cal = build_model(cfg)
    return cfg, dynamics, cal


def test_hover_calibration_matches_tex_reference():
    cfg, dynamics, cal = get_model()
    f = cfg.flight
    expected_omega = 0.5 * np.sqrt(f["mass_kg"] * f["g"] / f["Ct"])
    assert abs(cal.omega_hover - expected_omega) < 1e-10
    assert abs(cal.thrust_reference - f["mass_kg"] * f["g"] / 4.0) < 1e-10
    assert abs(cal.kF * cal.raw_thrust_hover - cal.thrust_reference) < 1e-10
    assert abs(cal.kQ * cal.raw_torque_hover - cal.torque_reference) < 1e-10


def test_initial_hover_is_equilibrium_and_has_positive_power():
    cfg, dynamics, cal = get_model()
    x0 = hover_initial_state(np.asarray(cfg.scenario["q0_m"]))
    u0 = hover_control(cal.omega_hover)
    dx = dynamics.rhs(0.0, x0, u0)
    assert np.linalg.norm(dx[3:12]) < 1e-7
    assert dx[12] > 0.0


def test_control_mapping_round_trip():
    cfg, _, cal = get_model()
    omega = np.array([cal.omega_hover, cal.omega_hover + 2.0,
                      cal.omega_hover - 1.0, cal.omega_hover + 0.5])
    u = rotor_speeds_to_control(omega)
    recovered = control_to_rotor_speeds(u, cfg.flight["omega_max_rad_s"])
    assert np.max(np.abs(recovered - omega)) < 1e-10


def test_hover_bemt_unique_positive_root():
    _, dynamics, cal = get_model()
    roots = dynamics.bemt.count_positive_roots(cal.omega_hover, 0.0, vi_max=30.0, scan_points=300)
    assert len(roots) == 1
    assert abs(roots[0] - cal.vi_hover) < 1e-5


def test_state_dimension_is_thirteen():
    cfg, dynamics, cal = get_model()
    x0 = hover_initial_state(np.asarray(cfg.scenario["q0_m"]))
    dx = dynamics.rhs(0.0, x0, hover_control(cal.omega_hover))
    assert x0.shape == (13,)
    assert dx.shape == (13,)


def test_bemt_hover_calibration_converges_with_radial_quadrature_order():
    from flight.bemt import AxialBEMT, BEMTParams
    cfg = load_config(ROOT / "config" / "baseline_k3.yaml")
    b = cfg.bemt; f = cfg.flight
    calibrations = []
    for order in (32, 64, 128):
        model = AxialBEMT(BEMTParams(
            rho=float(b["rho_air"]), rotor_radius=float(b["rotor_R_m"]),
            pitch=float(b["prop_pitch_m"]), blades=int(b["blades"]),
            kappa_root=float(b["kappa_root"]), kappa_eff=float(b["kappa_eff"]),
            kappa_chord=float(b["kappa_chord"]), lift_slope=float(b["lift_slope_per_rad"]),
            cd0=float(b["Cd0"]), quadrature_order=order,
        ))
        calibrations.append(model.calibrate_hover(f["mass_kg"], f["g"], f["Ct"], f["Ctau"]))
    base = calibrations[0]
    for cal in calibrations[1:]:
        assert abs(cal.vi_hover - base.vi_hover) < 1e-9
        assert abs(cal.kF - base.kF) < 1e-10
        assert abs(cal.kQ - base.kQ) < 1e-10
