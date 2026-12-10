"""Bir sequence'te marker detection çalıştırır.

Çalıştırma (.venv, proje kökünden):
    python -m sst.detect data/<name>

Girdi : <dir>/frames/*.png, markers_3d.json
Çıktı : <dir>/detections.csv
Ground truth varsa (synthetic): <dir>/detection_eval.csv ve konsola özet (0-0,5 s ve tüm dizi).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from sst.consistency import load_scenario, read_ground_truth
from sst.detect import write_detections_csv
from sst.detect.apriltag import detect_apriltags, split_by_layout
from sst.detect.evaluate import evaluate_frame, summarize, write_evaluation_csv
from sst.frames import list_frames


def detect_sequence(frames, known_ids, progress=None):
    """[(frame, path)] -> ({frame: {marker_id: 4×2}}, [(frame, layout dışı ID)], (width, height))."""
    per_frame, rejected, size = {}, [], None
    for done, (frame, path) in enumerate(frames, start=1):
        # Renkli okuyup cvtColor: video frame'leri (verify, GUI) ve consistency ile AYNI gri dönüşümü.
        # cv2.IMREAD_GRAYSCALE farklı bir dönüşüm kullanır (pixel'ler 13 seviyeye kadar farklı, corner'lar kayar).
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"cannot read image: {path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if size is not None and size != (gray.shape[1], gray.shape[0]):
            raise ValueError(f"images have different sizes: {path.name}")
        size = (gray.shape[1], gray.shape[0])
        kept, unknown = split_by_layout(detect_apriltags(gray), known_ids)
        per_frame[frame] = kept
        rejected += [(frame, i) for i in unknown]
        if progress:
            progress("detection", done, len(frames))
    return per_frame, rejected, size


def run_detection(scenario_dir, progress=None):
    """detections.csv (+ ground truth varsa detection_eval.csv) üretir ve özetini yazdırır."""
    d = Path(scenario_dir)
    markers = json.loads((d / "markers_3d.json").read_text())
    frames = list_frames(d)
    if not frames:
        raise ValueError(f"no frames found: {d}")
    per_frame, rejected, (width, height) = detect_sequence(frames, {t["id"] for t in markers["tags"]}, progress)
    write_detections_csv(d / "detections.csv", per_frame)
    print(f"[detect] {d.name}: {len(per_frame)} frame, {sum(map(len, per_frame.values()))} marker detection,"
          f" IDs outside layout (rejected): {rejected or 'none'}  -> {d / 'detections.csv'}")

    if not (d / "ground_truth.csv").exists():
        return
    K, T_PC, corners_B = load_scenario(d)
    rows, errors, times = [], [], []
    for frame, t, T_PB in read_ground_truth(d / "ground_truth.csv"):
        if frame not in per_frame:                                  # görüntüsü olmayan referans satırı
            continue
        row, e = evaluate_frame(K, T_PC, corners_B, T_PB, per_frame[frame], width, height)
        rows.append({"frame": frame, "t_s": t, **row})
        errors.append(e)
        times += [t] * len(e)
    write_evaluation_csv(d / "detection_eval.csv", rows)
    errors, times = np.concatenate(errors), np.array(times)
    t_end = rows[-1]["t_s"]
    for t_max in sorted({min(0.5, t_end), t_end}):
        s = summarize(rows, errors, times, t_max)
        print(f"[detect]   0 … {t_max:.2f} s: detection rate %{100 * s['detection_rate']:.1f} | markers/frame mean"
              f" {s['markers_per_frame_mean']:.1f}, min {s['markers_per_frame_min']}, frames without marker"
              f" {s['frames_without_marker']} | wrong {s['wrong']} | corner error mean {s['err_mean_px']:.3f},"
              f" p95 {s['err_p95_px']:.3f}, max {s['err_max_px']:.2f} px")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run_detection(sys.argv[1])


if __name__ == "__main__":
    main()
