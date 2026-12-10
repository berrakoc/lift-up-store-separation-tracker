"""Marker detection: ortak çıktı formatı.

Her detector (şimdilik yalnızca AprilTag, sst/detect/apriltag.py) aynı yapıyı döndürür:
    {marker_id: N×2 pixel koordinatı}      satır numarası = point_id
point_id, markers_3d.json'daki corners_mm sırasıdır (AprilTag: 0 TL, 1 TR, 2 BR, 3 BL).
Böylece (marker_id, point_id) çifti 2D noktayı 3D noktaya bağlar. Sonraki aşamalar (PnP, report, GUI)
marker türünü bilmek zorunda değildir.
"""

import csv

import numpy as np

COLUMNS = ["frame", "marker_id", "point_id", "u_px", "v_px"]


def write_detections_csv(path, per_frame):
    """per_frame: {frame: {marker_id: N×2}}. Hiç marker bulunamayan frame'in satırı olmaz."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for frame in sorted(per_frame):
            for marker_id in sorted(per_frame[frame]):
                for point_id, (u, v) in enumerate(per_frame[frame][marker_id]):
                    w.writerow([frame, marker_id, point_id, f"{u:.4f}", f"{v:.4f}"])


def read_detections_csv(path):
    """-> {frame: {marker_id: N×2}}"""
    raw = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            points = raw.setdefault(int(row["frame"]), {}).setdefault(int(row["marker_id"]), {})
            points[int(row["point_id"])] = (float(row["u_px"]), float(row["v_px"]))
    return {frame: {m: np.array([p[i] for i in sorted(p)]) for m, p in markers.items()}
            for frame, markers in raw.items()}
