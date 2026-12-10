"""Projection consistency testi: render edilmiş görüntüde detect edilen tag corner'ları, ground truth pose ile
project edilen corner'ların üstüne oturuyor mu?

Oturmuyorsa hata frame/eksen convention'ındadır (R_WP, diag(1,-1,-1), corner sırası, yarım pixel). Bu test
PnP'ye geçmeden önce o hatayı yakalar. Adım 5'te tek frame için, Adım 7'de bütün dizi için kullanılır.

Çalıştırma (.venv, proje kökünden):
    python -m sst.consistency <scenario_dir>                      # bütün dizi: frames/ + ground_truth.csv
    python -m sst.consistency <image.png> <scenario_dir>          # tek görüntü, T_PB = identity
Çıktılar: özet; dizi modunda <scenario_dir>/consistency.csv ve overlays/ (birkaç örnek frame)
Overlay: yeşil = detect edilen, kırmızı = project edilen
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from sst.camera import project
from sst.detect.apriltag import detect_apriltags
from sst.geometry import euler_zyx_to_R, make_T, transform


def load_scenario(scenario_dir):
    d = Path(scenario_dir)
    cam = json.loads((d / "camera.json").read_text())
    markers = json.loads((d / "markers_3d.json").read_text())
    K, T_PC = np.array(cam["K"]), np.array(cam["T_PC_mm"])
    corners_B = {t["id"]: np.array(t["corners_mm"]) for t in markers["tags"]}
    return K, T_PC, corners_B


def facing_camera(corners_B, T_PB, T_PC):
    """Kameraya dönük tag'ler: tag düzleminin dış normali kameraya bakıyor mu? (arka yüzdekiler çizilmez)."""
    cam = T_PC[:3, 3]
    ids = []
    for tag_id, cB in corners_B.items():
        c = transform(T_PB, cB)
        n = np.cross(c[3] - c[0], c[1] - c[0])           # down × right = +n (dışa)
        if n @ (cam - c.mean(0)) > 0:
            ids.append(tag_id)
    return ids


def compare(K, T_PC, corners_B, T_PB, detections):
    """Her detect edilen tag için corner farkları (detected - projected, px)."""
    diffs, unknown = {}, []
    for tag_id, uv_det in detections.items():
        if tag_id not in corners_B:
            unknown.append(tag_id)                    # layout'ta olmayan bir ID: yanlış detection
            continue
        uv_proj, depth = project(K, T_PC, transform(T_PB, corners_B[tag_id]))
        assert (depth > 0).all()
        diffs[tag_id] = uv_det - uv_proj
    return diffs, unknown


def draw_overlay(img, K, T_PC, corners_B, T_PB, detections, path):
    out = img.copy()
    for tag_id, uv in detections.items():
        for k, (u, v) in enumerate(uv):
            cv2.circle(out, (round(u), round(v)), 4, (0, 200, 0), 1)
        cv2.putText(out, str(tag_id), tuple(np.round(uv.mean(0)).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 200, 0), 1)
    for tag_id in facing_camera(corners_B, T_PB, T_PC):
        uv, depth = project(K, T_PC, transform(T_PB, corners_B[tag_id]))
        if (depth > 0).all():
            for u, v in uv:
                cv2.drawMarker(out, (round(u), round(v)), (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
    cv2.imwrite(str(path), out)


def read_ground_truth(path):
    """ground_truth.csv -> [(frame, t, T_PB)]."""
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            R = euler_zyx_to_R(float(row["roll_deg"]), float(row["pitch_deg"]), float(row["yaw_deg"]))
            T = make_T(R, [float(row["X_mm"]), float(row["Y_mm"]), float(row["Z_mm"])])
            out.append((int(row["frame"]), float(row["t_s"]), T))
    return out


OUTLIER_PX = 5.0     # bilinen bir ID'de bundan büyük corner farkı: yanlış okunmuş tag (RANSAC'ın ayıklayacağı tür)


def check_sequence(scenario_dir, overlay_every=100):
    """Bütün dizi: her frame'de detect et, GT pose ile project edilenle karşılaştır.

    İki tür yanlış detection ayrı sayılır ve istatistiğe katılmaz:
      false_id : layout'ta olmayan ID (kesin yanlış; ID whitelist'i ile atılır)
      outlier  : layout'ta olan ID ama corner farkı > OUTLIER_PX (başka bir tag yanlış ID ile okunmuş olabilir)
    Adım 7 bulgusu: gövde silüetine yakın, grazing angle'daki tag'ler yanlış okunabiliyor.

    consistency.csv: frame, t, n_detected, n_facing, n_false_id, n_outlier, mean_err_px, max_err_px
    """
    d = Path(scenario_dir)
    K, T_PC, corners_B = load_scenario(d)
    (d / "overlays").mkdir(exist_ok=True)
    rows, all_d = [], []
    for frame, t, T_PB in read_ground_truth(d / "ground_truth.csv"):
        img = cv2.imread(str(d / "frames" / f"{frame:04d}.png"))
        detections = detect_apriltags(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        diffs, unknown = compare(K, T_PC, corners_B, T_PB, detections)
        outliers = [i for i, dd in diffs.items() if np.linalg.norm(dd, axis=1).max() > OUTLIER_PX]
        good = {i: dd for i, dd in diffs.items() if i not in outliers}
        n_face = len(facing_camera(corners_B, T_PB, T_PC))
        if good:
            dd = np.concatenate(list(good.values()))
            all_d.append(np.column_stack([np.full(len(dd), t), dd]))
            norms = np.linalg.norm(dd, axis=1)
            rows.append([frame, t, len(good), n_face, len(unknown), len(outliers), norms.mean(), norms.max()])
        else:
            rows.append([frame, t, 0, n_face, len(unknown), len(outliers), np.nan, np.nan])
        if (frame - 1) % overlay_every == 0:
            draw_overlay(img, K, T_PC, corners_B, T_PB, detections, d / "overlays" / f"{frame:04d}.png")

    with open(d / "consistency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "n_detected", "n_facing", "n_false_id", "n_outlier", "mean_err_px", "max_err_px"])
        w.writerows([[r[0], f"{r[1]:.6f}", r[2], r[3], r[4], r[5], f"{r[6]:.4f}", f"{r[7]:.4f}"] for r in rows])

    rows = np.array(rows, dtype=float)
    all_d = np.concatenate(all_d)
    print(f"[consistency] {d.name}: {len(rows)} frame, detect edilen tag'li frame: {(rows[:, 2] > 0).sum()},"
          f" false ID: {int(rows[:, 4].sum())} (frame {rows[rows[:, 4] > 0, 0].astype(int).tolist()}),"
          f" outlier: {int(rows[:, 5].sum())} (frame {rows[rows[:, 5] > 0, 0].astype(int).tolist()})")
    for label, t_max in (("0 … 0,5 s", 0.5), ("tüm dizi", np.inf)):
        m = all_d[all_d[:, 0] <= t_max]
        r = rows[rows[:, 1] <= t_max]
        n = np.linalg.norm(m[:, 1:], axis=1)
        print(f"[consistency]   {label:10s}: corner |d| ortalama {n.mean():.3f} px, %95 {np.percentile(n, 95):.3f},"
              f" max {n.max():.3f} | kayma (u,v) ({m[:, 1].mean():+.3f}, {m[:, 2].mean():+.3f}) |"
              f" frame başına tag: ort {r[:, 2].mean():.1f}, min {r[:, 2].min():.0f}")
    detected = rows[rows[:, 2] > 0]
    lost = np.flatnonzero(rows[:, 2] < 2)                        # PnP için yetersiz ilk frame
    last_ok = rows[lost[0] - 1, 1] if len(lost) and lost[0] > 0 else (rows[-1, 1] if not len(lost) else np.nan)
    print(f"[consistency]   ≥ 2 tag detect edilen kesintisiz süre: t = 0 … {last_ok:.4f} s;"
          f" son tag görülen frame t = {detected[-1, 1]:.4f} s")
    return rows


def main():
    if len(sys.argv) == 2:
        check_sequence(Path(sys.argv[1]))
        return
    image_path, scenario_dir = Path(sys.argv[1]), Path(sys.argv[2])
    K, T_PC, corners_B = load_scenario(scenario_dir)
    T_PB = np.eye(4)
    img = cv2.imread(str(image_path))
    detections = detect_apriltags(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    diffs, unknown = compare(K, T_PC, corners_B, T_PB, detections)
    if not diffs:
        sys.exit("Hiç tag detect edilmedi.")
    all_d = np.concatenate(list(diffs.values()))
    norms = np.linalg.norm(all_d, axis=1)
    print(f"[consistency] detect edilen tag: {len(diffs)}  (layout dışı ID: {unknown or 'yok'})")
    print(f"[consistency] corner farkı |d|: ortalama {norms.mean():.3f} px, max {norms.max():.3f} px")
    print(f"[consistency] ortalama kayma (u, v): ({all_d[:, 0].mean():+.3f}, {all_d[:, 1].mean():+.3f}) px")
    for tag_id in sorted(diffs):
        print(f"    tag {tag_id:2d}: max |d| = {np.linalg.norm(diffs[tag_id], axis=1).max():.3f} px")
    overlay = image_path.with_name(image_path.stem + "_overlay.png")
    draw_overlay(img, K, T_PC, corners_B, T_PB, detections, overlay)
    print(f"[consistency] overlay -> {overlay}")


if __name__ == "__main__":
    main()
