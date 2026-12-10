"""PnP sonucunu ground truth ile karşılaştırır (yalnızca synthetic veride).

İki ölçüm:
    ideal   consistency kontrolü: aynı (frame, marker, point) kümesinin pixel'leri ground truth'tan project
            edilen KESİN değerlerle değiştirilip PnP yeniden çözülür. Error ≈ 0 çıkmalıdır; çıkmazsa hata
            veri ya da frame zincirindedir. Bu bir doğruluk sonucu değildir.
    gerçek  pose_estimates.csv (gerçek detection'larla) - ground truth

Error = estimate - ground truth. Açı farkları wrap_deg ile. Pencereler: 0-0,5 s ve (varsa) tüm dizi.
RMSE yalnızca pose üretilen frame'lerden hesaplanır; poz üretilen frame oranı ayrıca verilir.

Çalıştırma (.venv, proje kökünden; önce: python -m sst.pose <dir>):
    python -m sst.pose_eval data/<name>      -> <dir>/pose_errors.csv, pose_metrics.json
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from sst.camera import project
from sst.consistency import read_ground_truth
from sst.detect import read_detections_csv
from sst.geometry import R_to_euler_zyx, transform, wrap_deg
from sst.pose import estimate_sequence, load_camera, load_markers_3d, sequence_frames

AXES = ["X_mm", "Y_mm", "Z_mm", "roll_deg", "pitch_deg", "yaw_deg"]


def pose_vector(T):
    """4x4 T_PB -> [X, Y, Z, roll, pitch, yaw]."""
    return np.array([*T[:3, 3], *R_to_euler_zyx(T[:3, :3])])


def pose_error(estimate, truth):
    e = np.asarray(estimate) - np.asarray(truth)
    e[3:] = wrap_deg(e[3:])
    return e


def read_pose_csv(path):
    """-> {frame: (status, [X..yaw] ya da None)}"""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            ok = row["status"] == "ok"
            out[int(row["frame"])] = (row["status"], np.array([float(row[a]) for a in AXES]) if ok else None)
    return out


def errors_from_estimates(estimates, ground_truth):
    """-> (frames, t, N×6 error) ; pose'u olmayan frame'lerde error NaN."""
    frames, times, errors = [], [], []
    for frame, t, T in ground_truth:
        if frame not in estimates:
            continue
        _, value = estimates[frame]
        frames.append(frame)
        times.append(t)
        errors.append(np.full(6, np.nan) if value is None else pose_error(value, pose_vector(T)))
    return np.array(frames), np.array(times), np.array(errors)


def ideal_detections(camera, markers_3d, detections, ground_truth):
    """Gerçek detection'larla AYNI nokta kümesi, ama pixel'ler ground truth'tan kesin project edilmiş."""
    out = {}
    for frame, _, T in ground_truth:
        out[frame] = {i: project(camera.K, camera.T_PC, transform(T, markers_3d[i][:len(p)]))[0]
                      for i, p in detections.get(frame, {}).items() if i in markers_3d}
    return out


def continuous_duration(times, valid):
    """t = 0'dan itibaren kesintisiz pose üretilen sürenin sonu (s). İlk frame'de pose yoksa None."""
    if not len(valid) or not valid[0]:
        return None
    lost = np.flatnonzero(~valid)
    return float(times[lost[0] - 1] if len(lost) else times[-1])


def metrics(times, errors, t_max):
    window = times <= t_max + 1e-9
    e = errors[window]
    valid = ~np.isnan(e[:, 0])
    m = {"t_max_s": float(t_max), "frames": int(window.sum()), "frames_with_pose": int(valid.sum()),
         "pose_ratio": float(valid.mean())}
    for k, axis in enumerate(AXES):
        v = e[valid, k]
        m[axis] = {"rmse": float(np.sqrt(np.mean(v ** 2))), "max_abs": float(np.abs(v).max()),
                   "bias": float(v.mean()), "p95_abs": float(np.percentile(np.abs(v), 95))} if len(v) else None
    return m


def evaluate(scenario_dir):
    d = Path(scenario_dir)
    camera = load_camera(d / "camera.json")
    markers = load_markers_3d(d / "markers_3d.json")
    detections = read_detections_csv(d / "detections.csv")
    frames = set(sequence_frames(d, detections))
    gt = [g for g in read_ground_truth(d / "ground_truth.csv") if g[0] in frames]

    estimates = read_pose_csv(d / "pose_estimates.csv")
    f, t, e = errors_from_estimates(estimates, gt)

    ideal = estimate_sequence(camera, markers, ideal_detections(camera, markers, detections, gt),
                              [g[0] for g in gt])
    ideal_est = {k: (r.status, pose_vector(r.T_PB) if r.status == "ok" else None) for k, r in ideal.items()}
    _, _, e_ideal = errors_from_estimates(ideal_est, gt)

    windows = sorted({min(0.5, t[-1]), t[-1]})
    valid = ~np.isnan(e[:, 0])
    report = {"sequence": d.name,
              "ideal_points_max_abs_error": dict(zip(AXES, np.nanmax(np.abs(e_ideal), axis=0).tolist())),
              "continuous_pose_until_s": continuous_duration(t, valid),
              "windows": [metrics(t, e, w) for w in windows]}

    with open(d / "pose_errors.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_s"] + ["err_" + a for a in AXES])
        for i in range(len(f)):
            w.writerow([f[i], f"{t[i]:.6f}"] + ["" if np.isnan(v) else f"{v:.6f}" for v in e[i]])
    (d / "pose_metrics.json").write_text(json.dumps(report, indent=2))
    return report


def print_report(r):
    print(f"[pose_eval] {r['sequence']}")
    print("  consistency check with ideal points, max |error| (should be ≈ 0): "
          + "  ".join(f"{a.split('_')[0]} {v:.1e}" for a, v in r["ideal_points_max_abs_error"].items()))
    cont = r["continuous_pose_until_s"]
    print(f"  continuous pose from t = 0: {'none' if cont is None else f'{cont:.4f} s'}")
    for m in r["windows"]:
        print(f"  0 … {m['t_max_s']:.2f} s: pose {m['frames_with_pose']}/{m['frames']} frames (%{100 * m['pose_ratio']:.1f})")
        print("      axis         RMSE       p95      max |e|    bias")
        for a in AXES:
            v = m[a]
            if v:
                unit = "mm " if a.endswith("mm") else "°  "
                print(f"      {a.split('_')[0]:6s} {v['rmse']:9.3f} {v['p95_abs']:9.3f} {v['max_abs']:10.3f}  {v['bias']:+8.3f} {unit}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print_report(evaluate(sys.argv[1]))


if __name__ == "__main__":
    main()
