"""Ölçülmüş bir zaman serisine (ör. rüzgâr tüneli deneyi) sst.trajectory fonksiyon ailesini fit eder.

Her eksen için Axis parametreleri (accel, ramp_rate, ramp_tau, bump_amp, bump_decay, bump_freq) least squares ile
bulunur. Sonuç yine analitik olduğu için velocity ve acceleration türev almadan kesin hesaplanır.
Fonksiyon ailesi t = 0'da değer ve hızı zaten 0 yapar (store durgun başlar).

Çalıştırma (.venv, proje kökünden):
    python -m sst.trajectory_fit configs/eglin_pid94_exp.csv configs/trajectory_eglin.toml data/trajectory_eglin
        -> configs/trajectory_eglin.toml, data/trajectory_eglin/fit.png (veri, fit ve 1 s'ye uzatım)

UYARI: Veri yalnızca ölçüm süresini kapsar (Eglin: ~0,33 s). Sonrası fonksiyonun devamıdır (extrapolation), ölçüm değildir.
Serbest 6 parametreli fit ölçüm içinde mükemmel ama dışında fiziksel olmayan eğriler çizdi (overfitting: 1 s'de
pitch -154°, Z durması). Bu yüzden fiziksel kısıtlar var:
    öteleme (X, Y, Z): bump YOK -> ejector (ramp) + sabit net ivme; ölçüm sonrası aynı kuvvetlerle devam
    açılar            : bump var ama hızlı sönmeli (bump_decay >= 3 1/s), frekans <= 2,5 Hz
Süre öncelikli pencere olan 0,5 s ile sınırlıdır.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from sst.trajectory import AXES, Axis

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ("accel", "ramp_rate", "ramp_tau", "bump_amp", "bump_decay", "bump_freq")
DURATION_S = 0.5
TRANSLATION_BOUNDS = ((-np.inf, -np.inf, 0.005), (np.inf, np.inf, 1.0))                   # accel, ramp
ANGLE_BOUNDS = ((-np.inf, -np.inf, 0.005, -np.inf, 3.0, 0.2), (np.inf, np.inf, 1.0, np.inf, 20.0, 2.5))


def load_series(path):
    data = {ax: [] for ax in AXES}
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")]
    for row in csv.DictReader(rows):
        data[row["axis"]].append((float(row["t_s"]), float(row["value"])))
    return {ax: np.array(sorted(v)) for ax, v in data.items() if v}


def fit_axis(t, y, with_bump, n_starts=40, seed=0):
    """Çok başlangıçlı least squares: yerel minimumlara takılmamak için rastgele 40 başlangıç noktası.

    Veriye (0, 0) noktası eklenmez: fonksiyon ailesi t = 0'da zaten 0'dan başlar.
    """
    rng = np.random.default_rng(seed)
    scale = max(np.abs(y).max(), 1e-9)
    lower, upper = (np.array(b, float) for b in (ANGLE_BOUNDS if with_bump else TRANSLATION_BOUNDS))
    best = None
    for _ in range(n_starts):
        x0 = [rng.normal(0, 10) * scale, rng.normal(0, 3) * scale, rng.uniform(0.01, 0.3)]
        if with_bump:
            x0 += [rng.normal(0, 1) * scale, rng.uniform(3, 10), rng.uniform(0.3, 2.4)]
        x0 = np.clip(x0, lower + 1e-6, upper - 1e-6)
        res = least_squares(lambda p: Axis(*p).evaluate(t)[0] - y, x0, bounds=(lower, upper))
        if best is None or res.cost < best.cost:
            best = res
    rms = np.sqrt(np.mean(best.fun ** 2))
    return Axis(*best.x), rms


def write_toml(path, name, fits, source):
    unit = {ax: ("mm" if ax in ("X", "Y", "Z") else "°") for ax in AXES}
    lines = [f"# Reference trajectory: {name}. sst/trajectory_fit.py ile ÜRETİLDİ, elle düzenlemeyin.",
             f"# Kaynak veri: {source} (Eglin test case, rüzgâr tüneli deneyi, ~0-0,33 s).",
             "# Her eksen accel + ramp + bump fonksiyon ailesine least squares ile fit edildi.",
             "# Öteleme: ejector (ramp) + sabit net ivme (bump yok). Açılar: hızlı sönen bump (decay >= 3 1/s).",
             "# 0,33-0,5 s fonksiyonun devamıdır (extrapolation), ölçüm değildir.",
             f'\nname = "{name}"', f"duration_s = {DURATION_S}"]
    for ax in AXES:
        axis, rms = fits[ax]
        lines.append(f"\n[{ax}]                  # fit RMS = {rms:.3g} {unit[ax]}")
        lines += [f"{p} = {getattr(axis, p):.6g}" for p in PARAMS]
    Path(path).write_text("\n".join(lines) + "\n")


def plot(series, fits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.linspace(0, DURATION_S, 501)
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for i, ax in enumerate(AXES):
        a = axs[i % 3, i // 3]
        axis, rms = fits[ax]
        a.plot(t, axis.evaluate(t)[0], label="fit (analitik)")
        a.plot(*series[ax].T, "k.", ms=4, label="Eglin deneyi")
        a.axvspan(series[ax][:, 0].max(), DURATION_S, color="gray", alpha=0.12, label="extrapolation")
        a.set_ylabel(f"{ax} [{'mm' if i < 3 else '°'}]")
        a.set_title(f"{ax}: fit RMS {rms:.3g}", fontsize=9)
        a.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    for a in axs[-1]:
        a.set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    src, out_toml, out_dir = sys.argv[1], ROOT / sys.argv[2], ROOT / sys.argv[3]
    out_dir.mkdir(parents=True, exist_ok=True)
    series = load_series(ROOT / src)
    fits = {}
    for ax in AXES:
        t, y = series[ax].T
        fits[ax] = fit_axis(t, y, with_bump=ax not in ("X", "Y", "Z"))
        a = fits[ax][0]
        print(f"[fit] {ax:5s}: RMS {fits[ax][1]:.3g}   t=0,33: {a.evaluate(0.33)[0]:+8.2f}"
              f"   t=0,5: {a.evaluate(0.5)[0]:+8.2f}")
    write_toml(out_toml, Path(out_toml).stem, fits, src)
    plot(series, fits, out_dir / "fit.png")
    print(f"[fit] -> {out_toml}, {out_dir / 'fit.png'}")


if __name__ == "__main__":
    main()
