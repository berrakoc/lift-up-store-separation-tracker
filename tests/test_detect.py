"""sst.detect testleri: CSV round trip, gerçek bir tag görüntüsünde corner sırası, whitelist, evaluation."""

import cv2
import numpy as np

from sst.camera import intrinsics_from_blender, look_at_T, project
from sst.detect import read_detections_csv, write_detections_csv
from sst.detect.apriltag import detect_apriltags, split_by_layout
from sst.detect.evaluate import evaluate_frame

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def test_csv_round_trip(tmp_path):
    data = {1: {7: np.array([[1.5, 2.0], [3.0, 4.25], [5.0, 6.0], [7.0, 8.0]])}, 2: {},
            3: {0: np.ones((4, 2)), 12: np.zeros((4, 2))}}
    write_detections_csv(tmp_path / "d.csv", data)
    back = read_detections_csv(tmp_path / "d.csv")
    assert sorted(back) == [1, 3]                                  # markersız frame'in satırı yok
    for frame, markers in back.items():
        assert sorted(markers) == sorted(data[frame])
        for marker_id, points in markers.items():
            assert np.allclose(points, data[frame][marker_id])


def canvas_with_tags(placements, size=(400, 700)):
    img = np.full(size, 255, np.uint8)
    for tag_id, x, y in placements:
        img[y:y + 160, x:x + 160] = cv2.aruco.generateImageMarker(DICT, tag_id, 160)
    return img


def test_id_and_corner_order_on_synthetic_image():
    det = detect_apriltags(canvas_with_tags([(5, 100, 80)]), linearize=False)
    assert list(det) == [5]
    expected = np.array([[100, 80], [259, 80], [259, 239], [100, 239]])   # TL, TR, BR, BL (pixel merkezleri)
    assert np.abs(det[5] - expected).max() < 1.5


def test_duplicate_id_is_rejected():
    det = detect_apriltags(canvas_with_tags([(5, 60, 80), (5, 400, 80), (9, 230, 80)], size=(400, 700)),
                           linearize=False)
    assert 5 not in det


def test_whitelist_splits_unknown_ids():
    kept, unknown = split_by_layout({3: 0, 449: 0}, known_ids={1, 2, 3})
    assert list(kept) == [3] and unknown == [449]


def test_evaluation_counts_correct_wrong_and_missed():
    K = intrinsics_from_blender(24, 36, 1920, 1080)
    T_PC = look_at_T([0, 0, -3000], [0, 0, 0], image_down_hint=[0, 1, 0])      # yukarıdan aşağı bakıyor
    # z = 0 düzleminde, kameraya (yukarı, -z) dönük iki kare marker: down × right = -z
    square = np.array([[-60, -60, 0], [60, -60, 0], [60, 60, 0], [-60, 60, 0]], float)
    corners = {1: square, 2: square + [400, 0, 0], 3: square + [-400, 0, 0]}
    uv = {i: project(K, T_PC, c)[0] for i, c in corners.items()}
    detections = {1: uv[1] + [0.3, 0.4], 2: uv[2] + 50.0}                     # 1 doğru, 2 yanlış, 3 yok
    row, errors = evaluate_frame(K, T_PC, corners, np.eye(4), detections, 1920, 1080)
    assert (row["n_visible"], row["n_correct"], row["n_wrong"]) == (3, 1, 1)
    assert row["missed_ids"] == [2, 3]
    assert np.isclose(row["mean_err_px"], 0.5) and errors.shape == (4, 2)
