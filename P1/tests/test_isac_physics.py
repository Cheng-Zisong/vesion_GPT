from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isac.array import upa_steering_vector
from isac.config import ISACConfig
from isac.geometry import euler_rotation_body_to_earth, earth_direction_to_body_angles
from isac.channel import build_isac_channels
from isac.rates import communication_rate_bps, radar_information_rate_bps

CFG = ISACConfig.from_yaml(ROOT / "config" / "baseline_k3.yaml")


def test_rotation_is_orthogonal_and_right_handed():
    R = euler_rotation_body_to_earth(0.23, -0.17, 0.71)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_upa_non_normalized_norms_and_order():
    a = upa_steering_vector(0.2, -0.4, 3, 3, CFG.dx_m, CFG.dy_m, CFG.wavelength_m)
    assert a.shape == (9,)
    np.testing.assert_allclose(np.vdot(a, a).real, 9.0, atol=1e-12)
    # Broadside: all entries are one, with x-index changing fastest.
    a0 = upa_steering_vector(np.pi / 2.0, 0.0, 3, 3, CFG.dx_m, CFG.dy_m, CFG.wavelength_m)
    np.testing.assert_allclose(a0, np.ones(9, dtype=complex), atol=1e-12)


def test_reference_rate_calibration_from_tex():
    rc = communication_rate_bps(CFG.gamma_c_base, CFG)
    rs = radar_information_rate_bps(CFG.gamma_s_base, CFG)
    assert abs(rc / 1e6 - 7.057) < 0.01
    assert abs(rs / 1e6 - 2.967) < 0.01


def test_channel_dimensions_and_no_duplicate_array_gain():
    q = np.array([150.0, 330.0, 100.0])
    euler = np.zeros(3)
    bs = np.array([300.0, 600.0, 0.0])
    targets = np.array([[150.0, 330.0, 0.0], [300.0, 120.0, 0.0], [470.0, 360.0, 0.0]])
    ch = build_isac_channels(q, euler, bs, targets, CFG)
    assert ch.h_b.shape == (9,)
    assert ch.g_targets.shape == (3, 9)
    assert np.all(np.isfinite(ch.h_b))
    assert np.all(np.isfinite(ch.g_targets))
    # The steering vector contributes Mt once; eta itself is the single-element
    # two-way link gain and matched receive gain contributes Mr once.
    expected_norm2 = ch.eta_targets[0] * CFG.mr * CFG.mt
    np.testing.assert_allclose(np.vdot(ch.g_targets[0], ch.g_targets[0]).real,
                               expected_norm2, rtol=1e-12)


def test_los_angle_conversion_uses_body_frame_rotation():
    q = np.array([0.0, 0.0, 100.0])
    point = np.array([100.0, 0.0, 0.0])
    euler = np.zeros(3)
    u_e, u_b, d, az, el = earth_direction_to_body_angles(q, point, euler)
    np.testing.assert_allclose(u_e, u_b, atol=1e-12)
    np.testing.assert_allclose(d, np.sqrt(20000.0), rtol=1e-12)
    np.testing.assert_allclose(az, 0.0, atol=1e-12)
    assert el < 0.0
