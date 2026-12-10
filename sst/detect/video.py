"""Detection sonuçlarını sunum videosu olarak çizer: her frame'de bulunan marker'lar ve ID'leri, yanda bilgi paneli.

Yalnızca frames/ ve detections.csv okunur. Ground truth KULLANILMAZ: ekranda yalnızca detector'ın bulduğu
şeyler vardır. Bir frame'de bulunamayan marker o frame'de işaretlenmez (tracking ya da tahmin yok).

Çalıştırma (.venv, proje kökünden; önce: python -m sst.detect <dir>):
    python -m sst.detect.video data/<name> [--fps 40] [--capture-fps 800]
Çıktı: <dir>/detection_video.mp4   (görüntü + sağda panel, H.264)
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from sst.detect import read_detections_csv
from sst.frames import list_frames

PANEL_W = 480
GREEN, RED, WHITE = (90, 230, 60), (40, 40, 255), (245, 245, 245)      # BGR
GRAY, PANEL_BG, LABEL_BG = (160, 160, 160), (28, 24, 22), (20, 20, 20)
FONT = cv2.FONT_HERSHEY_SIMPLEX                                        # Türkçe karakter çizemez: metinler İngilizce


def text(img, s, org, scale=0.7, color=WHITE, thickness=1):
    cv2.putText(img, s, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_marker(img, marker_id, points):
    """Marker'ın kenarları (yeşil), ilk noktası (kırmızı: point_id 0, AprilTag'de top-left) ve ID etiketi."""
    pts = np.round(points * 16).astype(np.int32)                       # shift=4: sub-pixel çizim
    cv2.polylines(img, [pts], True, GREEN, 2, cv2.LINE_AA, shift=4)
    cv2.circle(img, tuple(pts[0]), 4 * 16, RED, -1, cv2.LINE_AA, shift=4)
    label = f"ID {marker_id}"
    (w, h), _ = cv2.getTextSize(label, FONT, 0.55, 1)
    x = int(points[:, 0].max()) + 5                                    # tag'in sağ üstüne: kodu örtmesin
    y = int(points[:, 1].min()) + 4
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + 4), LABEL_BG, -1)
    text(img, label, (x, y), 0.55, GREEN)


def draw_panel(height, name, frame, n_frames, t, markers, seen, capture_fps, video_fps):
    p = np.full((height, PANEL_W, 3), PANEL_BG, np.uint8)
    cv2.line(p, (0, 0), (0, height), GREEN, 3)
    text(p, "STORE SEPARATION TRACKER", (28, 54), 0.78, WHITE, 2)
    text(p, "AprilTag 36h11 detection", (28, 88), 0.65, GRAY)

    rows = [("Sequence", name), ("Frame", f"{frame} / {n_frames}"), ("Time", f"{t:.4f} s"),
            ("Capture", f"{capture_fps:g} fps"), ("Playback", f"{capture_fps / video_fps:g}x slow motion")]
    y = 150
    for key, value in rows:
        text(p, key, (28, y), 0.6, GRAY)
        text(p, value, (190, y), 0.62)
        y += 38

    y += 30
    text(p, "DETECTED TAGS (this frame)", (28, y), 0.65, GREEN, 2)
    text(p, str(len(markers)), (28, y + 78), 2.4, WHITE, 3)
    text(p, f"2D points: {sum(len(v) for v in markers.values())}", (150, y + 70), 0.65, GRAY)
    y += 130
    for k, marker_id in enumerate(sorted(markers)):                    # 4 sütunlu ID listesi
        text(p, f"ID {marker_id}", (28 + 108 * (k % 4), y + 34 * (k // 4)), 0.65, GREEN)

    y = height - 190
    text(p, "Unique IDs seen so far", (28, y), 0.6, GRAY)
    text(p, str(len(seen)), (330, y), 0.7)
    cv2.rectangle(p, (28, y + 45), (PANEL_W - 28, y + 55), (70, 70, 70), -1)      # ilerleme çubuğu
    cv2.rectangle(p, (28, y + 45), (28 + int((PANEL_W - 56) * frame / n_frames), y + 55), GREEN, -1)
    cv2.circle(p, (36, y + 105), 6, RED, -1, cv2.LINE_AA)
    text(p, "corner 0 (tag's own top-left)", (52, y + 111), 0.55, GRAY)
    text(p, "No ground truth used in this video", (28, y + 150), 0.55, GRAY)
    return p


def render_video(scenario_dir, video_fps=40, capture_fps=800):
    d = Path(scenario_dir)
    frames = list_frames(d)
    csv_path = d / "detections.csv"
    if not frames or not csv_path.exists():
        raise ValueError(f"frames and detections.csv are required: run python -m sst.detect {d} first")
    detections = read_detections_csv(csv_path)
    height, width = cv2.imread(str(frames[0][1])).shape[:2]
    out = d / "detection_video.mp4"
    # Frame'ler ffmpeg'e ham olarak aktarılır: ara dosya yok, kalite crf ile belli.
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width + PANEL_W}x{height}", "-r", str(video_fps), "-i", "-",
         "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    seen = set()
    for frame, path in frames:
        img = cv2.imread(str(path))
        markers = detections.get(frame, {})
        seen |= set(markers)
        for marker_id, points in markers.items():
            draw_marker(img, marker_id, points)
        panel = draw_panel(height, d.name, frame, len(frames), (frame - 1) / capture_fps, markers, seen,
                           capture_fps, video_fps)
        ffmpeg.stdin.write(np.hstack([img, panel]).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise ValueError("ffmpeg failed")
    print(f"[detect.video] {len(frames)} frame, {len(seen)} unique IDs -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario_dir")
    ap.add_argument("--fps", type=float, default=40, help="playback rate of the video")
    ap.add_argument("--capture-fps", type=float, default=800, help="capture rate of the sequence")
    a = ap.parse_args()
    render_video(a.scenario_dir, a.fps, a.capture_fps)


if __name__ == "__main__":
    main()
