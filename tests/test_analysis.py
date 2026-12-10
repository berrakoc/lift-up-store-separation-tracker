"""Uçtan uca zincir testi: render GEREKTİRMEZ. Tag'ler OpenCV ile bilinen pose'dan görüntüye çizilir."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sst.camera import intrinsics_from_blender, look_at_T, project
from sst.cli import analyze
from sst.geometry import euler_zyx_to_R, make_T, transform
from sst.markers import load_layout, markers_3d, readable_tags
from sst.trajectory import GT_COLUMNS

CFG, TAGS = load_layout(Path(__file__).resolve().parents[1] / "configs" / "markers.toml")
K = intrinsics_from_blender(24, 36, 1920, 1080)
T_PC = look_at_T([0, -4500, -500], [-300, 0, 1400], [0, 0, 1])
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
FIELDS = {"X_mm": 0, "Y_mm": 1, "Z_mm": 2}


def draw_frame(T_PB, corners_B):
    """Kameraya dönük tag'leri homography ile düz kare olarak çizer (yeterince yaklaşık bir görüntü)."""
    img = np.full((1080, 1920), 200, np.uint8)
    for i in readable_tags(CFG, TAGS, T_PB, T_PC[:3, 3], max_angle_deg=30):
        uv = project(K, T_PC, transform(T_PB, corners_B[i]))[0].astype(np.float32)
        tag = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(DICT, i, 160), 20, 20, 20, 20,
                                 cv2.BORDER_CONSTANT, value=255)
        src = np.float32([[19.5, 19.5], [179.5, 19.5], [179.5, 179.5], [19.5, 179.5]])
        H = cv2.getPerspectiveTransform(src, uv)
        warped = cv2.warpPerspective(tag, H, (1920, 1080), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(tag, 255), H, (1920, 1080), flags=cv2.INTER_NEAREST)
        img[mask > 0] = warped[mask > 0]
    return img


def make_scenario(d, with_reference):
    (d / "frames").mkdir(parents=True)
    layout = markers_3d(CFG, TAGS)
    corners_B = {t["id"]: np.array(t["corners_mm"]) for t in layout["tags"]}
    (d / "markers_3d.json").write_text(json.dumps(layout))
    (d / "camera.json").write_text(json.dumps({"width": 1920, "height": 1080, "K": K.tolist(), "dist": [0] * 5,
                                               "T_PC_mm": T_PC.tolist()}))
    rows = []
    for k in range(3):                                     # 3 frame: küçük bir hareket
        pose = [-20.0 * k, 5.0 * k, 600.0 + 100 * k, 3.0 * k, -2.0 * k, 4.0 * k]
        cv2.imwrite(str(d / "frames" / f"{k + 1:04d}.png"),
                    draw_frame(make_T(euler_zyx_to_R(*pose[3:]), pose[:3]), corners_B))
        row = dict.fromkeys(GT_COLUMNS, 0.0)
        row.update(frame=k + 1, t_s=k / 800, X_mm=pose[0], Y_mm=pose[1], Z_mm=pose[2], roll_deg=pose[3],
                   pitch_deg=pose[4], yaw_deg=pose[5], qw=1.0)
        rows.append(row)
    if with_reference:
        lines = [",".join(GT_COLUMNS)] + [",".join(str(r[c]) for c in GT_COLUMNS) for r in rows]
        (d / "ground_truth.csv").write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def with_reference(tmp_path_factory):
    d = tmp_path_factory.mktemp("seq")
    make_scenario(d, with_reference=True)
    analyze(d, log=lambda *_: None)
    return d


def test_chain_produces_report_files_and_accurate_pose(with_reference):
    out = with_reference / "report"
    for name in ("report.md", "results.csv", "summary.csv", "settings.json", "pose_timeseries.png",
                 "pose_errors.png", "quality.png"):
        assert (out / name).stat().st_size > 0, name
    m = json.loads((with_reference / "pose_metrics.json").read_text())["windows"][-1]
    assert m["frames_with_pose"] == 3
    assert all(m[a]["max_abs"] < 15 for a in FIELDS)       # mm: yaklaşık çizilmiş görüntü, zincir kontrolü


def test_same_inputs_give_identical_results(with_reference):
    """Aynı girdi ve ayarlarla yeniden çalıştırınca sonuç dosyaları birebir aynı."""
    files = ["detections.csv", "pose_estimates.csv", "report/results.csv", "report/summary.csv",
             "report/settings.json"]
    before = {f: (with_reference / f).read_bytes() for f in files}
    analyze(with_reference, log=lambda *_: None)
    assert {f: (with_reference / f).read_bytes() for f in files} == before


def test_without_reference_reports_measurement_only(tmp_path):
    """Gerçek test görüntüsü: ground truth yok. Error üretilmez ama ölçüm ve rapor çıkar."""
    make_scenario(tmp_path, with_reference=False)
    analyze(tmp_path, log=lambda *_: None)
    out = tmp_path / "report"
    assert (out / "pose_timeseries.png").exists() and not (out / "summary.csv").exists()
    assert not (tmp_path / "pose_errors.csv").exists()
    assert "No reference data" in (out / "report.md").read_text()
    header = (out / "results.csv").read_text().splitlines()[0]
    assert "err_X_mm" not in header and "X_mm" in header
