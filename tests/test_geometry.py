"""sst.geometry contract testleri. Çalıştırma (proje kökünden): python -m pytest -v"""

import numpy as np
import pytest

from sst.geometry import (Rx, Ry, Rz, euler_zyx_to_R, R_to_euler_zyx,
                          make_T, invert_T, transform, wrap_deg, R_to_quat, quat_to_R)

NOSE_B = np.array([1417.3, 0.0, 0.0])   # Eglin: CG burundan 1417,3 mm geride -> burun ucu body frame'de


def test_elementary_rotations_send_axes_to_expected_directions():
    x, y, z = np.eye(3)
    assert np.allclose(Rz(90) @ x, y)       # yaw +90: burun sağa (+y)
    assert np.allclose(Ry(90) @ x, -z)      # pitch +90: burun yukarı (z aşağı olduğu için -z)
    assert np.allclose(Rx(90) @ y, z)       # roll +90: sağ kanat aşağı (+z)


def test_nose_position_at_yaw_30():
    """Kâğıt-kalem sorusu 1: yalnızca yaw = 30°, translation yok."""
    T = make_T(euler_zyx_to_R(0, 0, 30), [0, 0, 0])
    expected = [1417.3 * np.cos(np.radians(30)), 1417.3 * np.sin(np.radians(30)), 0]
    assert np.allclose(transform(T, NOSE_B), expected)     # ≈ (1227.4, 708.7, 0): burun sağa döndü


def test_rotation_order_matters():
    """Kâğıt-kalem sorusu 2: önce yaw sonra pitch ile önce pitch sonra yaw aynı yere gitmez."""
    x = np.array([1.0, 0, 0])
    assert np.allclose(Rz(90) @ Ry(90) @ x, [0, 0, -1])     # burun yukarı bakıyor
    assert np.allclose(Ry(90) @ Rz(90) @ x, [0, 1, 0])      # burun sağa bakıyor


@pytest.fixture
def random_angles():
    rng = np.random.default_rng(0)     # sabit seed: test her çalıştırmada aynı sayılarla koşar
    n = 100
    return np.column_stack([rng.uniform(-180, 180, n),      # roll
                            rng.uniform(-89, 89, n),        # pitch (gimbal lock'tan uzak)
                            rng.uniform(-180, 180, n)])     # yaw


def test_euler_R_euler_round_trip(random_angles):
    for roll, pitch, yaw in random_angles:
        back = R_to_euler_zyx(euler_zyx_to_R(roll, pitch, yaw))
        assert np.allclose(wrap_deg(np.subtract(back, (roll, pitch, yaw))), 0, atol=1e-9)


def test_R_is_a_proper_rotation(random_angles):
    for a in random_angles:
        R = euler_zyx_to_R(*a)
        assert np.allclose(R @ R.T, np.eye(3))      # orthonormal: uzunlukları ve açıları korur
        assert np.isclose(np.linalg.det(R), 1.0)    # +1: reflection değil, gerçek rotation


def test_inverse_and_chain():
    T_PC = make_T(euler_zyx_to_R(5, -20, 90), [500, -1200, 300])     # örnek camera pose
    T_CB = make_T(euler_zyx_to_R(10, 3, -7), [0, 0, 4000])          # örnek PnP sonucu
    assert np.allclose(invert_T(T_PC) @ T_PC, np.eye(4))
    # Zincir: kameradan geçerek taşımak, doğrudan T_PB ile taşımakla aynı sonucu vermeli
    T_PB = T_PC @ T_CB
    assert np.allclose(transform(T_PB, NOSE_B), transform(T_PC, transform(T_CB, NOSE_B)))


def test_angle_wrapping():
    assert np.isclose(wrap_deg(179 - (-179)), -2)
    assert np.isclose(wrap_deg(-179 - 179), 2)
    assert np.isclose(wrap_deg(360), 0)
    assert np.isclose(wrap_deg(-180), -180)       # aralık [-180, 180)


def test_quaternion_round_trip(random_angles):
    for a in random_angles:
        R = euler_zyx_to_R(*a)
        q = R_to_quat(R)
        assert np.isclose(np.linalg.norm(q), 1) and q[0] >= 0
        assert np.allclose(quat_to_R(q), R)
    # 180° rotation (tr = -1): en zor dal
    assert np.allclose(quat_to_R(R_to_quat(Rx(180))), Rx(180))
