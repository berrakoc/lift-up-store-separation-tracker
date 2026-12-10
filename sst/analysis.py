"""Rapor: pose serileri, referansla karşılaştırma, grafikler, özet tablolar ve kullanılan ayarlar.

Hesabı kendisi yapmaz: pose sst/pose.py'den, error ve metrikler sst/pose_eval.py'den gelir. GUI (Adım 11) de
bu modülün ürettiği aynı dosyaları kullanacaktır.

Referans (ground_truth.csv) YOKSA da çalışır (gerçek test görüntüsü): yalnızca ölçüm grafikleri ve kalite
bilgisi üretilir, error ve RMSE üretilmez. Zaman o durumda frame numarası ve capture fps'ten hesaplanır.

Çıktı <dir>/report/:
    report.md            özet: tablolar ve grafikler (VS Code'da Ctrl+Shift+V)
    pose_timeseries.png  6 eksen: ölçüm (ve varsa referans); pose olmayan aralıklar gri
    pose_errors.png      6 eksen error (referans varsa)
    quality.png          frame bazında marker sayısı, inlier nokta, reprojection RMS
    results.csv          frame, t, status, ölçüm, referans, error, kalite sütunları (tek tabloda)
    summary.csv          pencere ve eksen bazında RMSE, %95, max |error|, bias (referans varsa)
    settings.json        parametreler, yazılım sürümleri, girdi dosyalarının SHA-256'sı
"""

import csv
import hashlib
import json
import platform
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sst import pose as pose_module  # noqa: E402
from sst.pose_eval import AXES, read_pose_csv  # noqa: E402

LABELS = ["X [mm]", "Y [mm]", "Z [mm]", "roll [°]", "pitch [°]", "yaw [°]"]
INPUT_FILES = ["camera.json", "markers_3d.json", "detections.csv", "ground_truth.csv"]


def load_results(d, capture_fps):
    """pose_estimates.csv (+ varsa ground_truth.csv, pose_errors.csv) -> tek tablo (frame sırasında)."""
    with open(d / "pose_estimates.csv") as f:
        quality = {int(r["frame"]): r for r in csv.DictReader(f)}
    estimates = read_pose_csv(d / "pose_estimates.csv")
    truth = {}
    if (d / "ground_truth.csv").exists():
        with open(d / "ground_truth.csv") as f:
            truth = {int(r["frame"]): r for r in csv.DictReader(f)}
    errors = {}
    if truth:
        with open(d / "pose_errors.csv") as f:
            errors = {int(r["frame"]): r for r in csv.DictReader(f)}

    frames = np.array(sorted(estimates))
    nan6 = [np.nan] * 6
    table = {
        "frame": frames,
        "t_s": np.array([float(truth[i]["t_s"]) if i in truth else (i - 1) / capture_fps for i in frames]),
        "status": [estimates[i][0] for i in frames],
        "estimate": np.array([nan6 if estimates[i][1] is None else estimates[i][1] for i in frames], float),
        "reference": np.array([[float(truth[i][a]) for a in AXES] for i in frames], float) if truth else None,
        "error": np.array([[float(errors[i]["err_" + a] or "nan") for a in AXES] for i in frames], float)
        if truth else None,
        "n_markers": np.array([int(quality[i]["n_markers"]) for i in frames]),
        "n_inliers": np.array([int(quality[i]["n_inliers"]) for i in frames]),
        "reproj_rms_px": np.array([float(quality[i]["reproj_rms_px"] or "nan") for i in frames]),
    }
    return table


def write_results_csv(path, table):
    has_ref = table["reference"] is not None
    header = ["frame", "t_s", "status"] + AXES
    if has_ref:
        header += ["ref_" + a for a in AXES] + ["err_" + a for a in AXES]
    header += ["n_markers", "n_inliers", "reproj_rms_px"]
    fmt = lambda v: "" if np.isnan(v) else f"{v:.6f}"                      # noqa: E731
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k, frame in enumerate(table["frame"]):
            row = [frame, f"{table['t_s'][k]:.6f}", table["status"][k]] + [fmt(v) for v in table["estimate"][k]]
            if has_ref:
                row += [fmt(v) for v in table["reference"][k]] + [fmt(v) for v in table["error"][k]]
            row += [table["n_markers"][k], table["n_inliers"][k], fmt(table["reproj_rms_px"][k])]
            w.writerow(row)


def write_summary_csv(path, metrics):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_s", "axis", "rmse", "p95_abs", "max_abs", "bias", "frames_with_pose", "frames",
                    "pose_ratio"])
        for m in metrics["windows"]:
            for a in AXES:
                if m[a]:
                    w.writerow([f"0-{m['t_max_s']:.2f}", a] + [f"{m[a][k]:.4f}" for k in
                                                              ("rmse", "p95_abs", "max_abs", "bias")]
                               + [m["frames_with_pose"], m["frames"], f"{m['pose_ratio']:.4f}"])


def shade_gaps(ax, t, has_pose):
    """Pose üretilemeyen zaman aralıklarını gri gösterir: boşluk grafikte gizlenmesin."""
    if has_pose.all():
        return
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.0
    edges = np.flatnonzero(np.diff(np.r_[0, (~has_pose).astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[start] - dt / 2, t[stop - 1] + dt / 2, color="gray", alpha=0.18, lw=0)


def plot_axes(path, table, series, title):
    """6 eksenlik ortak çizim. series: [(değerler N×6, çizim ayarları)]."""
    t, has_pose = table["t_s"], ~np.isnan(table["estimate"][:, 0])
    fig, axs = plt.subplots(3, 2, figsize=(12, 8.5), sharex=True)
    for k in range(6):
        ax = axs[k % 3, k // 3]
        for values, style in series:
            ax.plot(t, values[:, k], **style)
        shade_gaps(ax, t, has_pose)
        if t[-1] > 0.5 + 1e-9:
            ax.axvline(0.5, color="gray", ls=":", lw=0.8)
        ax.set_ylabel(LABELS[k])
        ax.grid(alpha=0.3)
    for ax in axs[-1]:
        ax.set_xlabel("t [s]")
    if "label" in series[0][1]:
        axs[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_quality(path, table, name):
    t, has_pose = table["t_s"], ~np.isnan(table["estimate"][:, 0])
    fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for ax, values, label in ((axs[0], table["n_markers"], "detected markers"),
                              (axs[1], np.where(has_pose, table["n_inliers"], np.nan), "inlier points"),
                              (axs[2], table["reproj_rms_px"], "reprojection RMS [px]")):
        ax.plot(t, values, lw=0.9)
        shade_gaps(ax, t, has_pose)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axs[0].axhline(pose_module.MIN_MARKERS, color="tab:red", ls="--", lw=0.8)
    axs[-1].set_xlabel("t [s]")
    fig.suptitle(f"{name}: measurement quality (gray: no pose; red line: minimum markers for a pose)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(d, capture_fps):
    return {
        "pose": {k: getattr(pose_module, k) for k in
                 ("MIN_POINTS", "MIN_MARKERS", "RANSAC_THRESHOLD_PX", "RANSAC_ITERATIONS", "RANSAC_CONFIDENCE",
                  "MAX_REPROJ_RMS_PX")},
        "detector": "AprilTag 36h11 (cv2.aruco), sRGB->linear LUT, CORNER_REFINE_SUBPIX",
        "capture_fps_used_without_reference": capture_fps,
        "versions": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "inputs_sha256": {n: sha256(d / n) for n in INPUT_FILES if (d / n).exists()},
    }


def summary_stats(table):
    """Rapor ve GUI'nin ortak kullandığı kısa özet."""
    has_pose = ~np.isnan(table["estimate"][:, 0])
    failed = {}
    for status in table["status"]:
        if status != "ok":
            failed[status] = failed.get(status, 0) + 1
    return {"frames": len(has_pose), "frames_with_pose": int(has_pose.sum()), "pose_ratio": float(has_pose.mean()),
            "failed": failed, "duration_s": float(table["t_s"][-1]),
            "mean_reproj_rms_px": float(np.nanmean(table["reproj_rms_px"])) if has_pose.any() else np.nan}


def write_report_md(path, name, table, metrics):
    s = summary_stats(table)
    lines = [f"# 6DoF analysis report: {name}", "",
             f"- Frames: {s['frames']}, with pose: {s['frames_with_pose']} (%{100 * s['pose_ratio']:.1f})",
             f"- Frames without pose: {s['failed'] or 'none'}",
             f"- Duration: {s['duration_s']:.4f} s",
             f"- Mean reprojection RMS: {s['mean_reproj_rms_px']:.3f} px"]
    if metrics is None:
        lines += ["- **No reference data:** error and RMSE were not computed."]
    else:
        cont = metrics["continuous_pose_until_s"]
        lines.append(f"- Continuous pose from t = 0: {'none' if cont is None else f'{cont:.4f} s'}")
    lines += ["", "> A small reprojection error does not by itself prove that the pose is correct.", "",
              "## 6DoF time series", "", "![6DoF](pose_timeseries.png)", ""]
    if metrics is not None:
        lines += ["## Comparison with reference", "", "error = measurement − reference. RMSE is computed only from "
                  "frames with a pose.", ""]
        for m in metrics["windows"]:
            lines += [f"### 0 … {m['t_max_s']:.2f} s (pose {m['frames_with_pose']}/{m['frames']})", "",
                      "| Axis | RMSE | p95 | max \\|error\\| | bias |", "|---|---|---|---|---|"]
            for a, label in zip(AXES, LABELS):
                v = m[a]
                lines.append(f"| {label} | {v['rmse']:.3f} | {v['p95_abs']:.3f} | {v['max_abs']:.3f} |"
                             f" {v['bias']:+.3f} |" if v else f"| {label} | – | – | – | – |")
            lines.append("")
        lines += ["![error](pose_errors.png)", ""]
    lines += ["## Measurement quality", "", "![quality](quality.png)", "",
              "Parameters, software versions and input file checksums: `settings.json`.", ""]
    path.write_text("\n".join(lines))


def build_report(scenario_dir, capture_fps=800.0):
    """pose_estimates.csv'den (ve varsa pose_eval çıktılarından) <dir>/report/ üretir."""
    d = Path(scenario_dir)
    out = d / "report"
    out.mkdir(exist_ok=True)
    table = load_results(d, capture_fps)
    has_ref = table["reference"] is not None
    metrics = json.loads((d / "pose_metrics.json").read_text()) if has_ref else None

    write_results_csv(out / "results.csv", table)
    series = [(table["estimate"], {"color": "tab:orange", "lw": 1.0, "label": "measurement (PnP)"})]
    if has_ref:
        series.insert(0, (table["reference"], {"color": "black", "lw": 2.0, "label": "reference"}))
        write_summary_csv(out / "summary.csv", metrics)
        plot_axes(out / "pose_errors.png", table, [(table["error"], {"color": "tab:red", "lw": 0.8})],
                  f"{d.name}: error = measurement − reference (gray: no pose)")
    else:
        for stale in ("summary.csv", "pose_errors.png"):                     # eski referanslı çıktı kalmasın
            (out / stale).unlink(missing_ok=True)
    plot_axes(out / "pose_timeseries.png", table, series, f"{d.name}: 6DoF (gray: no pose)")
    plot_quality(out / "quality.png", table, d.name)
    (out / "settings.json").write_text(json.dumps(settings(d, capture_fps), indent=2))
    write_report_md(out / "report.md", d.name, table, metrics)
    return out
