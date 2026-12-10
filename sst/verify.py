"""Render edilmiş videolar, yanlarındaki camera.json ve ground_truth.csv ile uyumlu mu?

Neden: Blender GUI'de kamera oynatılıp config güncellenmeden render alınırsa video yeni açıyla, camera.json
eski açıyla kalır (19-20.11'de iki videoda yaşandı). Bu araç dosya tarihlerine ya da config'lere güvenmez,
GÖRÜNTÜDEN ölçer: videodaki tag corner'ları, ground truth pose + camera.json ile project edilenlerle karşılaştırılır.
Yanlış kamera, yanlış trajectory ya da kaymış frame numarası onlarca-yüzlerce px fark verir.

Çalıştırma (.venv, proje kökünden):
    python -m sst.verify                      # data/ altındaki bütün veri klasörleri   (make verify)
    python -m sst.verify data/trajectory_1      # yalnızca verilen klasör(ler)

Her klasörde slowmo/* (GUI render'ları) ve video.mp4 kontrol edilir. Uyumsuz video varsa çıkış kodu 1.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from sst.consistency import OUTLIER_PX, compare, load_scenario, read_ground_truth
from sst.detect.apriltag import detect_apriltags

ROOT = Path(__file__).resolve().parents[1]
VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".avi")
SAMPLE_EVERY = 10                 # her 10 frame'de bir
MAX_MEDIAN_PX = 1.0               # bütün corner'ların medyanı
MAX_FRAME_MEDIAN_PX = 3.0         # en kötü örnek frame'in medyanı (hareket yalnızca bir bölümde yanlışsa yakalar)


def find_videos(d):
    candidates = sorted((d / "slowmo").glob("*")) + [d / "video.mp4"]
    return [p for p in candidates if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]


def check_video(video, K, T_PC, corners_B, poses, width, height, n_gt):
    """Döndürür: (uyumlu mu, açıklama). Videonun k. frame'i = ground truth frame k (1'den başlar)."""
    cap = cv2.VideoCapture(str(video))
    index, errors, frame_medians = 0, [], []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        index += 1
        if (index - 1) % SAMPLE_EVERY or index not in poses:
            continue
        if img.shape[1] != width:                          # farklı Resolution % ile render: aynı kamera, ölçekli
            if abs(img.shape[1] / img.shape[0] - width / height) > 0.01:
                return False, f"en-boy oranı farklı ({img.shape[1]}x{img.shape[0]})"
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)
        diffs, _ = compare(K, T_PC, corners_B, poses[index], detect_apriltags(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
        if diffs:
            e = np.linalg.norm(np.concatenate(list(diffs.values())), axis=1)
            errors.extend(e)
            frame_medians.append((float(np.median(e)), index))
    if not errors:
        return False, "hiç tag detect edilemedi, doğrulanamıyor"
    median = float(np.median(errors))
    worst, worst_frame = max(frame_medians)
    good = median < MAX_MEDIAN_PX and worst < MAX_FRAME_MEDIAN_PX
    text = (f"medyan {median:.2f} px, en kötü frame {worst:.2f} px (frame {worst_frame}), "
            f"{len(frame_medians)} örnek frame, {np.mean(np.array(errors) > OUTLIER_PX) * 100:.1f}% corner > {OUTLIER_PX:.0f} px")
    if index != n_gt:
        return False, text + f" | frame sayısı uyuşmuyor: video {index}, CSV {n_gt}"
    return good, text


def check_dir(d):
    needed = ("camera.json", "markers_3d.json", "ground_truth.csv")
    videos = find_videos(d)
    if not videos or not all((d / f).exists() for f in needed):
        return True
    K, T_PC, corners_B = load_scenario(d)
    cam = json.loads((d / "camera.json").read_text())
    poses = {frame: T for frame, _, T in read_ground_truth(d / "ground_truth.csv")}
    all_ok = True
    for video in videos:
        ok, text = check_video(video, K, T_PC, corners_B, poses, cam["width"], cam["height"], len(poses))
        all_ok &= ok
        print(f"[verify] {'UYUMLU  ' if ok else 'UYUMSUZ '} {d.name}/{video.relative_to(d)}: {text}")
    return all_ok


def main():
    dirs = [Path(a) for a in sys.argv[1:]] or sorted(p for p in (ROOT / "data").iterdir() if p.is_dir())
    results = [check_dir(d.resolve()) for d in dirs]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
