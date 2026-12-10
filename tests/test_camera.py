"""sst.camera testleri: K, look-at, Blender <-> OpenCV / platform frame dönüşümleri ve projection."""

import numpy as np

from sst.camera import (R_WP, R_CbC, intrinsics_from_blender, fov_deg, look_at_R, look_at_T,
                        blender_matrix_from_T_P, blender_camera_matrix, project)
from sst.geometry import euler_zyx_to_R, make_T


def test_intrinsics_match_step3_hand_calculation():
    """Adım 3: lens 24 mm, sensor 36 mm, 1920x1080 -> fx = fy = 1280, FOV_x = 73,74° (Blender'ın gösterdiği)."""
    K = intrinsics_from_blender(24, 36, 1920, 1080)
    assert np.isclose(K[0, 0], 1280) and np.isclose(K[1, 1], 1280)
    assert np.isclose(K[0, 2], 959.5) and np.isclose(K[1, 2], 539.5)    # OpenCV: pixel merkezi convention'ı
    fx_deg, fy_deg = fov_deg(K, 1920, 1080)
    assert np.isclose(fx_deg, 73.74, atol=0.01)


def test_platform_to_blender_world_flips_y_and_z():
    """P'de aşağı (+z) Blender'da aşağı (-z) olmalı; ileri (+x) iki frame'de de ileri."""
    assert np.allclose(R_WP @ [0, 0, 1], [0, 0, -1])
    assert np.allclose(R_WP @ [1, 0, 0], [1, 0, 0])
    assert np.isclose(np.linalg.det(R_WP), 1)                 # reflection değil, rotation


def test_look_at_points_optical_axis_at_target_and_is_a_rotation():
    pos, target = [0, -4000, -300], [0, 0, 2500]
    R = look_at_R(pos, target, image_down_hint=[1, 0, 0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    z_C = R[:, 2]
    expected = np.subtract(target, pos) / np.linalg.norm(np.subtract(target, pos))
    assert np.allclose(z_C, expected)


def test_target_projects_to_principal_point_and_hint_points_down_in_image():
    K = intrinsics_from_blender(24, 36, 1920, 1080)
    T_PC = look_at_T([0, -4000, -300], [0, 0, 2500], image_down_hint=[1, 0, 0])
    uv, depth = project(K, T_PC, [[0, 0, 2500],            # target: görüntünün tam ortası
                                  [500, 0, 2500]])         # target'ın 0,5 m "hint" yönünde ötesi
    assert depth[0] > 0
    assert np.allclose(uv[0], K[:2, 2])
    assert uv[1, 1] > uv[0, 1]                             # hint yönü görüntüde aşağıda (v büyük)
    assert np.isclose(uv[1, 0], uv[0, 0], atol=1e-6)       # ve yatayda kaymamış


def test_point_behind_camera_has_negative_depth():
    K = intrinsics_from_blender(24, 36, 1920, 1080)
    T_PC = look_at_T([0, -4000, 0], [0, 0, 0], image_down_hint=[0, 0, 1])
    _, depth = project(K, T_PC, [[0, -8000, 0]])
    assert depth[0] < 0


def test_blender_camera_looks_along_its_minus_z():
    """Blender kamerasının -z ekseni (W frame'de), OpenCV z_C'nin W'deki karşılığı olmalı; +y'si de -y_C."""
    T_PC = look_at_T([0, -4000, -300], [0, 0, 2500], image_down_hint=[1, 0, 0])
    M = blender_camera_matrix(T_PC)
    R_W_Cb = M[:3, :3]
    assert np.allclose(R_W_Cb @ [0, 0, -1], R_WP @ T_PC[:3, 2])
    assert np.allclose(R_W_Cb @ [0, 1, 0], R_WP @ -T_PC[:3, 1])
    assert np.allclose(M[:3, 3], R_WP @ np.array([0, -4000, -300]) / 1000)   # metre, W frame
    assert np.isclose(np.linalg.det(R_W_Cb), 1)


def test_store_pose_to_blender_matrix():
    """Store 1 m aşağı inmiş ve 30° yaw yapmış: Blender'da z = -1 m, burun W'de (cos30, -sin30, 0) yönünde."""
    T_PB = make_T(euler_zyx_to_R(0, 0, 30), [0, 0, 1000])
    M = blender_matrix_from_T_P(T_PB)
    assert np.allclose(M[:3, 3], [0, 0, -1])
    nose_dir_W = M[:3, :3] @ [1, 0, 0]
    assert np.allclose(nose_dir_W, [np.cos(np.radians(30)), -np.sin(np.radians(30)), 0])  # sağa dönüş, W'de -y
