"""Tek komutla analiz zinciri: detection -> PnP -> referansla karşılaştırma -> rapor.

Çalıştırma (.venv, proje kökünden):
    python -m sst.cli analyze data/<name> [--video] [--capture-fps 800]
    (kısa yol: make analyze NAME=<name>)

Girdi  : <dir>/frames/*.png, camera.json, markers_3d.json ve (varsa) ground_truth.csv
Çıktı  : detections.csv, pose_estimates.csv, (referans varsa) detection_eval.csv, pose_errors.csv,
         pose_metrics.json, report/ ; --video ile detection_video.mp4
Referans yoksa karşılaştırma adımı atlanır. Aynı girdi ve ayarlarla sonuç CSV'leri birebir aynı çıkar.
"""

import argparse
import sys
from pathlib import Path

from sst.analysis import build_report
from sst.detect.__main__ import run_detection
from sst.detect.video import render_video
from sst.frames import list_frames
from sst.pose import run_pose
from sst.pose_eval import evaluate, print_report

REQUIRED = ["camera.json", "markers_3d.json"]


def analyze(scenario_dir, video=False, capture_fps=800.0, log=print, progress=None):
    """progress(aşama, tamamlanan, toplam): GUI ilerleme çubuğu için; iptal için exception fırlatabilir."""
    d = Path(scenario_dir)
    missing = [n for n in REQUIRED if not (d / n).exists()] + ([] if list_frames(d) else ["frames"])
    if missing:
        raise ValueError(f"{d}: missing input: {', '.join(missing)}")
    log("1/4 Marker detection")
    run_detection(d, progress)
    log("2/4 Pose estimation (PnP)")
    run_pose(d, progress)
    if (d / "ground_truth.csv").exists():
        log("3/4 Comparison with reference")
        print_report(evaluate(d))
    else:
        log("3/4 No reference data: comparison skipped")
    log("4/4 Report")
    out = build_report(d, capture_fps)
    if video:
        render_video(d, capture_fps=capture_fps)
    log(f"Report -> {out / 'report.md'}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="detection -> PnP -> comparison -> report")
    a.add_argument("scenario_dir")
    a.add_argument("--video", action="store_true", help="also create the detection presentation video")
    a.add_argument("--capture-fps", type=float, default=800.0, help="capture rate, used for time when there is no reference, and for the video")
    args = ap.parse_args()
    try:
        analyze(args.scenario_dir, args.video, args.capture_fps)
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
