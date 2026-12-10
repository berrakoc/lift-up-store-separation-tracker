"""sst.pose testleri: bilinen pose'dan üretilen ideal noktalar geri aynı pose'u vermeli; outlier, az nokta."""

from pathlib import Path

import numpy as np
import pytest

from sst.camera import intrinsics_from_blender, look_at_T, project
from sst.geometry import euler_zyx_to_R, make_T, transform
from sst.markers import load_layout, readable_tags, tag_corners_B
from sst.pose import Camera, correspondences, pose_row, solve_pose
from sst.pose_eval import continuous_duration, pose_error, pose_vector

CFG, TAGS = load_layout(Path(__file__).resolve().parents[1] / "configs" / "markers.toml")
MARKERS = {t.id: tag_corners_B(CFG, t) for t in TAGS}
CAMERA = Camera(intrinsics_from_blender(24, 36, 1920, 1080), np.zeros(5),
                look_at_T([0, -4500, -500], [-300, 0, 1400], [0, 0, 1]))
TRUTH = make_T(euler_zyx_to_R(12.0, -6.0, 9.0), [-300.0, 80.0, 1500.0])


def ideal(ids, T=TRUTH):
    return {i: project(CAMERA.K, CAMERA.T_PC, transform(T, MARKERS[i]))[0] for i in ids}


def visible_ids(n):
    ids = readable_tags(CFG, TAGS, TRUTH, CAMERA.T_PC[:3, 3], max_angle_deg=55)
    assert len(ids) >= n, f"bu pose'da yalnızca {len(ids)} tag görünür"
    return ids[:n]


@pytest.mark.parametrize("n_tags", [2, 6])
def test_ideal_points_recover_the_pose(n_tags):
    r = solve_pose(*correspondences(MARKERS, ideal(visible_ids(n_tags))), CAMERA)
    assert r.status == "ok" and r.n_inliers == 4 * n_tags
    e = pose_error(pose_vector(r.T_PB), pose_vector(TRUTH))
    assert np.abs(e[:3]).max() < 0.01 and np.abs(e[3:]).max() < 0.001      # mm, derece


def test_ransac_rejects_a_wrongly_identified_tag():
    """Bir tag'in pixel'leri başka bir ID ile etiketlenmiş (yanlış okuma): pose bozulmamalı."""
    ids = visible_ids(6)
    det = ideal(ids)
    wrong_id = next(i for i in MARKERS if i not in ids)
    det[wrong_id] = det.pop(ids[0])
    r = solve_pose(*correspondences(MARKERS, det), CAMERA)
    assert r.status == "ok" and r.n_inliers == 20
    assert np.abs(pose_error(pose_vector(r.T_PB), pose_vector(TRUTH))).max() < 0.01


def test_no_pose_without_enough_points_and_csv_stays_empty():
    r = solve_pose(np.zeros((0, 3)), np.zeros((0, 2)), np.empty(0, int), CAMERA)
    assert r.status == "too_few_points" and r.T_PB is None
    row = pose_row(7, r)
    assert row[:2] == [7, "too_few_points"] and row[2:12] == [""] * 10      # uydurma sayı yok


def test_same_input_gives_same_output():
    obj, img, ids = correspondences(MARKERS, ideal(visible_ids(5)))
    img = img + np.random.default_rng(1).normal(0, 0.5, img.shape)
    assert np.array_equal(solve_pose(obj, img, ids, CAMERA).T_PB, solve_pose(obj, img, ids, CAMERA).T_PB)


def test_single_marker_gives_no_pose_even_with_ideal_points():
    r = solve_pose(*correspondences(MARKERS, ideal(visible_ids(1))), CAMERA)
    assert r.status == "single_marker" and r.T_PB is None and r.n_points == 4


def test_two_markers_but_one_rejected_by_ransac_is_still_single_marker():
    """İki tag detect edildi ama biri yanlış ID: RANSAC onu atınca pose tek tag'den kalır."""
    ids = visible_ids(2)
    det = ideal(ids)
    wrong_id = next(i for i in MARKERS if i not in ids)
    det[wrong_id] = det.pop(ids[1])
    r = solve_pose(*correspondences(MARKERS, det), CAMERA)
    assert r.status in ("single_marker", "pnp_failed", "high_reprojection") and r.T_PB is None


def test_angle_error_wraps():
    assert np.isclose(pose_error([0, 0, 0, 179, 0, 0], [0, 0, 0, -179, 0, 0])[3], -2)


def test_continuous_duration():
    t = np.arange(5) * 0.1
    assert np.isclose(continuous_duration(t, np.array([1, 1, 1, 0, 1], bool)), 0.2)
    assert np.isclose(continuous_duration(t, np.ones(5, bool)), 0.4)
    assert continuous_duration(t, np.array([0, 1, 1, 1, 1], bool)) is None
