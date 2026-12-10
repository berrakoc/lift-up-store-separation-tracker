"""Detection'ı ground truth ile ölçer: detection rate, kaçırılan marker'lar, point localization error.

Yalnızca synthetic veride (ground truth varken) kullanılır. Detector bu bilgiyi görmez.

Tanımlar (frame bazında):
    visible    görülebilmesi BEKLENEN marker: kameraya yeterince dönük (dış normal ile bakış açısı < 60°)
               ve dört corner'ı da görüntünün içinde
    correct    detect edilen ve bütün corner'ları ground truth projection'ına <= OUTLIER_PX olan marker
    wrong      detect edilen ama farkı > OUTLIER_PX olan marker (yanlış okunmuş ID)
    missed     visible olup correct olmayan marker
    detection rate = (visible ∩ correct) / visible
60°'den daha eğik marker'lar da bulunabilir: pose için kullanılırlar ama rate'e katılmazlar.
"""

import csv

import numpy as np

from sst.camera import project
from sst.consistency import OUTLIER_PX, compare
from sst.geometry import transform

MAX_VIEW_ANGLE_DEG = 60.0
COLUMNS = ["frame", "t_s", "n_visible", "n_visible_found", "n_correct", "n_wrong", "missed_ids",
           "mean_err_px", "max_err_px"]


def visible_markers(K, T_PC, corners_B, T_PB, width, height, max_angle_deg=MAX_VIEW_ANGLE_DEG):
    ids = []
    for marker_id, corners in corners_B.items():
        c = transform(T_PB, corners)
        normal = np.cross(c[3] - c[0], c[1] - c[0])                   # down × right = dış normal
        to_cam = T_PC[:3, 3] - c.mean(0)
        cos = normal @ to_cam / (np.linalg.norm(normal) * np.linalg.norm(to_cam))
        if cos <= np.cos(np.radians(max_angle_deg)):
            continue
        uv, depth = project(K, T_PC, c)
        if (depth > 0).all() and (uv >= 0).all() and (uv[:, 0] <= width - 1).all() and (uv[:, 1] <= height - 1).all():
            ids.append(marker_id)
    return sorted(ids)


def evaluate_frame(K, T_PC, corners_B, T_PB, detections, width, height):
    """Döndürür: dict (COLUMNS'taki sayılar) ve correct marker'ların corner farkları (M×2)."""
    diffs, _ = compare(K, T_PC, corners_B, T_PB, detections)
    correct = {i: d for i, d in diffs.items() if np.linalg.norm(d, axis=1).max() <= OUTLIER_PX}
    visible = visible_markers(K, T_PC, corners_B, T_PB, width, height)
    errors = np.concatenate(list(correct.values())) if correct else np.empty((0, 2))
    norms = np.linalg.norm(errors, axis=1)
    return {"n_visible": len(visible), "n_visible_found": len(set(visible) & set(correct)),
            "n_correct": len(correct), "n_wrong": len(diffs) - len(correct),
            "missed_ids": sorted(set(visible) - set(correct)),
            "mean_err_px": norms.mean() if len(norms) else np.nan,
            "max_err_px": norms.max() if len(norms) else np.nan}, errors


def write_evaluation_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r["frame"], f"{r['t_s']:.6f}", r["n_visible"], r["n_visible_found"], r["n_correct"],
                        r["n_wrong"], " ".join(map(str, r["missed_ids"])),
                        f"{r['mean_err_px']:.4f}", f"{r['max_err_px']:.4f}"])


def summarize(rows, errors, times, t_max):
    """t <= t_max penceresinin özeti. errors / times: corner bazında farklar ve ait oldukları zaman."""
    sel = [r for r in rows if r["t_s"] <= t_max + 1e-9]
    norms = np.linalg.norm(errors[times <= t_max + 1e-9], axis=1)
    visible = sum(r["n_visible"] for r in sel)
    return {"frames": len(sel),
            "detection_rate": sum(r["n_visible_found"] for r in sel) / visible if visible else np.nan,
            "markers_per_frame_mean": np.mean([r["n_correct"] for r in sel]),
            "markers_per_frame_min": min(r["n_correct"] for r in sel),
            "frames_without_marker": sum(r["n_correct"] == 0 for r in sel),
            "wrong": sum(r["n_wrong"] for r in sel),
            "err_mean_px": norms.mean() if len(norms) else np.nan,
            "err_p95_px": np.percentile(norms, 95) if len(norms) else np.nan,
            "err_max_px": norms.max() if len(norms) else np.nan}
