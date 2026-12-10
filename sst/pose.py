"""PnP ile frame bazında 6DoF pose kestirimi.

Her frame BAĞIMSIZ çözülür (önceki frame'den bilgi alınmaz, filtre yok). Ground truth KULLANILMAZ.
Ground truth ile karşılaştırma sst/pose_eval.py'dedir.

Girdi : detections.csv (2D), markers_3d.json (3D, body frame), camera.json (K, dist, T_PC)
Çıktı : pose_estimates.csv  (B'nin P'ye göre pose'u, docs/DATA_CONTRACT.md bölüm 3)

Bir frame'in zinciri:
    1. Correspondence: (marker_id, point_id) -> 3D nokta (body frame, mm) ve 2D pixel
    2. RANSAC (minimal çözücü AP3P): yanlış eşleşmeleri (outlier) ayıklar
    3. SQPnP: yalnızca inlier'larla pose
    4. Levenberg-Marquardt: aynı inlier'larda reprojection error'u en aza indirerek iyileştirir
    5. PnP'nin verdiği T_CB (body -> camera) platform frame'ine çevrilir:  T_PB = T_PC · T_CB

En az 2 marker kuralı (26.11.2026 kararı): tek bir düz ve küçük marker'da iki farklı pose pixel'leri noise
düzeyinde aynı iyilikte açıklar (planar pose ambiguity; ölçülen: roll error 90°'ye kadar, reprojection error ise
< 0,5 px). Pose yalnızca en az MIN_MARKERS marker DESTEKLİYORSA kabul edilir; aksi halde status "single_marker"
ve pose boş. "Destekliyor" = marker'ın noktalarının yarısından fazlası inlier. Kural detect edilen sayıya değil
inlier'lara uygulanır: RANSAC ikinci marker'ı tamamen atarsa pose yine tek marker'dan çözülmüş olur.

Çalıştırma (.venv, proje kökünden; önce: python -m sst.detect <dir>):
    python -m sst.pose data/<name>
"""

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sst.detect import read_detections_csv
from sst.frames import list_frames
from sst.geometry import R_to_euler_zyx, R_to_quat, make_T

MIN_POINTS = 4                     # PnP için en az nokta (1 AprilTag = 4 corner)
MIN_MARKERS = 2                    # pose'u destekleyen en az marker sayısı (planar pose ambiguity)
RANSAC_THRESHOLD_PX = 3.0          # bu eşikten büyük reprojection error'lu nokta outlier
RANSAC_ITERATIONS = 300
RANSAC_CONFIDENCE = 0.999
MAX_REPROJ_RMS_PX = 3.0            # çözümün kendisi tutarsızsa pose kabul edilmez

COLUMNS = ["frame", "status", "X_mm", "Y_mm", "Z_mm", "roll_deg", "pitch_deg", "yaw_deg",
           "qw", "qx", "qy", "qz", "n_markers", "n_points", "n_inliers", "reproj_rms_px"]


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    T_PC: np.ndarray               # camera -> platform, mm


@dataclass
class PoseResult:
    status: str                    # "ok" | "too_few_points" | "single_marker" | "pnp_failed" | "high_reprojection"
    T_PB: np.ndarray | None = None
    n_markers: int = 0
    n_points: int = 0
    n_inliers: int = 0
    reproj_rms_px: float = np.nan


def load_camera(path):
    c = json.loads(Path(path).read_text())
    return Camera(np.array(c["K"], float), np.array(c["dist"], float), np.array(c["T_PC_mm"], float))


def load_markers_3d(path):
    """-> {marker_id: N×3 (body frame, mm)}; satır numarası = point_id."""
    m = json.loads(Path(path).read_text())
    return {t["id"]: np.array(t["corners_mm"], float) for t in m["tags"]}


def reproject_markers(camera, markers_3d, T_PB, marker_ids):
    """Verilen pose ile marker noktalarını görüntüye project eder: {id: N×2}. Görsel kontrol için (GUI)."""
    T_CB = np.linalg.inv(camera.T_PC) @ T_PB
    rvec = cv2.Rodrigues(T_CB[:3, :3])[0]
    return {i: cv2.projectPoints(markers_3d[i], rvec, T_CB[:3, 3], camera.K, camera.dist)[0].reshape(-1, 2)
            for i in marker_ids if i in markers_3d}


def correspondences(markers_3d, detections):
    """{marker_id: N×2} -> (object points M×3, image points M×2, her noktanın marker_id'si M).

    Layout'ta olmayan ID atlanır.
    """
    obj, img, ids = [], [], []
    for marker_id in sorted(detections):
        if marker_id in markers_3d:
            obj.append(markers_3d[marker_id][:len(detections[marker_id])])
            img.append(detections[marker_id])
            ids += [marker_id] * len(detections[marker_id])
    if not obj:
        return np.empty((0, 3)), np.empty((0, 2)), np.empty(0, int)
    return np.concatenate(obj), np.concatenate(img), np.array(ids)


def reprojection_errors(obj, img, rvec, tvec, camera):
    projected, _ = cv2.projectPoints(obj, rvec, tvec, camera.K, camera.dist)
    return np.linalg.norm(projected.reshape(-1, 2) - img, axis=1)


def supporting_markers(point_ids, inlier_idx):
    """Noktalarının yarısından fazlası inlier olan marker sayısı."""
    inlier = np.zeros(len(point_ids), bool)
    inlier[inlier_idx] = True
    return sum(inlier[point_ids == m].mean() > 0.5 for m in np.unique(point_ids))


def solve_pose(obj, img, point_ids, camera):
    """3D-2D eşleşmelerden tek bir frame'in pose'u. point_ids: her noktanın marker_id'si."""
    n_markers = len(np.unique(point_ids))
    result = PoseResult("too_few_points", n_markers=n_markers, n_points=len(obj))
    if len(obj) < MIN_POINTS:
        return result
    if n_markers < MIN_MARKERS:
        result.status = "single_marker"
        return result
    obj, img = np.ascontiguousarray(obj, float), np.ascontiguousarray(img, float)
    cv2.setRNGSeed(0)                                  # RANSAC rastgele örnekler: aynı girdi, aynı sonuç
    ok, _, _, inliers = cv2.solvePnPRansac(
        obj, img, camera.K, camera.dist, flags=cv2.SOLVEPNP_AP3P, reprojectionError=RANSAC_THRESHOLD_PX,
        iterationsCount=RANSAC_ITERATIONS, confidence=RANSAC_CONFIDENCE)
    if not ok or inliers is None or len(inliers) < MIN_POINTS:
        result.status = "pnp_failed"
        return result
    idx = inliers.ravel()
    if supporting_markers(point_ids, idx) < MIN_MARKERS:
        result.status, result.n_inliers = "single_marker", len(idx)
        return result
    ok, rvec, tvec = cv2.solvePnP(obj[idx], img[idx], camera.K, camera.dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        result.status = "pnp_failed"
        return result
    rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], camera.K, camera.dist, rvec, tvec)

    errors = reprojection_errors(obj[idx], img[idx], rvec, tvec, camera)
    result.n_inliers = len(idx)
    result.reproj_rms_px = float(np.sqrt(np.mean(errors ** 2)))
    if result.reproj_rms_px > MAX_REPROJ_RMS_PX:
        result.status = "high_reprojection"
        return result
    T_CB = make_T(cv2.Rodrigues(rvec)[0], tvec.ravel())        # rvec: rotation vector -> rotation matrix
    result.T_PB = camera.T_PC @ T_CB
    result.status = "ok"
    return result


def estimate_sequence(camera, markers_3d, detections_per_frame, frames, progress=None):
    """-> {frame: PoseResult}. frames: işlenecek bütün frame numaraları (detection'ı olmayanlar dahil)."""
    results = {}
    for done, frame in enumerate(frames, start=1):
        det = detections_per_frame.get(frame, {})
        results[frame] = solve_pose(*correspondences(markers_3d, det), camera)
        if progress:
            progress("pose", done, len(frames))
    return results


def pose_row(frame, r):
    if r.status == "ok":
        R, t = r.T_PB[:3, :3], r.T_PB[:3, 3]
        roll, pitch, yaw = R_to_euler_zyx(R)
        values = [f"{v:.6f}" for v in (*t, roll, pitch, yaw, *R_to_quat(R))]
    else:
        values = [""] * 10                              # pose yoksa sayı uydurulmaz: boş
    return [frame, r.status, *values, r.n_markers, r.n_points, r.n_inliers,
            "" if np.isnan(r.reproj_rms_px) else f"{r.reproj_rms_px:.4f}"]


def write_pose_csv(path, results):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(pose_row(frame, results[frame]) for frame in sorted(results))


def sequence_frames(scenario_dir, detections):
    """İşlenecek frame numaraları: görüntüler varsa onlardan, yoksa detections.csv'den."""
    frames = list_frames(scenario_dir)
    return [n for n, _ in frames] if frames else sorted(detections)


def run_pose(scenario_dir, progress=None):
    """pose_estimates.csv üretir ve özetini yazdırır."""
    d = Path(scenario_dir)
    if not (d / "detections.csv").exists():
        raise ValueError(f"detections.csv not found. Run first: python -m sst.detect {d}")
    detections = read_detections_csv(d / "detections.csv")
    results = estimate_sequence(load_camera(d / "camera.json"), load_markers_3d(d / "markers_3d.json"),
                                detections, sequence_frames(d, detections), progress)
    write_pose_csv(d / "pose_estimates.csv", results)

    ok = [r for r in results.values() if r.status == "ok"]
    failed = {}
    for r in results.values():
        if r.status != "ok":
            failed[r.status] = failed.get(r.status, 0) + 1
    outliers = sum(r.n_points - r.n_inliers for r in ok)
    print(f"[pose] {d.name}: {len(ok)}/{len(results)} frames with pose, failed: {failed or 'none'}")
    if ok:
        print(f"[pose]   mean reprojection RMS {np.mean([r.reproj_rms_px for r in ok]):.3f} px, rejected outlier"
              f" points {outliers}  -> {d / 'pose_estimates.csv'}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run_pose(sys.argv[1])


if __name__ == "__main__":
    main()
