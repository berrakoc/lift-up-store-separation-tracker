"""Reference trajectory: ground truth'un kaynağı.

Her eksen (X, Y, Z [mm]; roll, pitch, yaw [derece]) zamanın analitik bir fonksiyonudur. Position, velocity ve
acceleration türev ALMADAN, formülden kesin hesaplanır. Böylece Adım 13'de Kalman filter'ın velocity ve
acceleration tahmini, gürültüsüz bir referansla karşılaştırılabilir.

Her eksen üç terimin toplamıdır. Üçü de t = 0'da değer = 0 ve hız = 0 ile başlar (store pylon'da duruyor):

    accel   ½·a·t²                         sabit ivme: yerçekimi (Z), drag (X), yan kuvvet (Y)
    ramp    v·(t − τ·(1 − e^(−t/τ)))        hız τ sürede 0'dan v'ye çıkar: ejector (Z), açısal hız oturması
    bump    A·e^(−k·t)·(1 − cos(ω·t))       sönen salınım: ejector'un burnu kaldırması, aerodinamik salınım

Bu bir aerodinamik model DEĞİLDİR (proje kapsamında fizik modeli yok). Büyüklükler Eglin test case'inin
karakterine benzetilir (PID94, EN-SCI-277-06): aşağı hareket baskın, pitch ve yaw birkaç derece, roll daha büyük.

Çalıştırma (.venv, proje kökünden):
    python -m sst.trajectory configs/trajectory_1.toml data/trajectory_1 [configs/scene.toml]
        -> trajectory.png (6 eksen + velocity), framing raporu (verilen scene'in kamerasıyla)
"""

import csv
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sst.geometry import R_to_quat, euler_zyx_to_R, make_T

ROOT = Path(__file__).resolve().parents[1]
AXES = ("X", "Y", "Z", "roll", "pitch", "yaw")           # X, Y, Z: mm; roll, pitch, yaw: derece


@dataclass(frozen=True)
class Axis:
    """Tek bir eksenin hareketi. Birim: mm (X, Y, Z) ya da derece (roll, pitch, yaw), saniye."""
    accel: float = 0.0        # a        [birim/s²]
    ramp_rate: float = 0.0    # v        [birim/s]
    ramp_tau: float = 0.05    # τ        [s]
    bump_amp: float = 0.0     # A        [birim]
    bump_decay: float = 0.0   # k        [1/s]
    bump_freq: float = 1.0    # f        [Hz], ω = 2πf

    def evaluate(self, t):
        """(değer, 1. türev, 2. türev). t: skaler ya da dizi."""
        t = np.asarray(t, dtype=float)
        a, v, tau = self.accel, self.ramp_rate, self.ramp_tau
        A, k, w = self.bump_amp, self.bump_decay, 2 * np.pi * self.bump_freq

        e = np.exp(-t / tau)
        ramp = (v * (t - tau * (1 - e)), v * (1 - e), v / tau * e)

        d = np.exp(-k * t)
        g, g1, g2 = 1 - np.cos(w * t), w * np.sin(w * t), w * w * np.cos(w * t)
        bump = (A * d * g, A * d * (g1 - k * g), A * d * (g2 - 2 * k * g1 + k * k * g))

        quad = (0.5 * a * t * t, a * t, a * np.ones_like(t))
        return tuple(q + r + b for q, r, b in zip(quad, ramp, bump))


@dataclass(frozen=True)
class Trajectory:
    name: str
    duration_s: float
    axes: dict                # {"X": Axis, ...}

    @classmethod
    def from_toml(cls, path):
        cfg = tomllib.loads(Path(path).read_text())
        return cls(cfg["name"], cfg["duration_s"], {ax: Axis(**cfg.get(ax, {})) for ax in AXES})

    def state(self, t):
        """{eksen: (değer, hız, ivme)}."""
        return {ax: self.axes[ax].evaluate(t) for ax in AXES}

    def pose(self, t):
        """T_PB(t): 4x4, mm. Skaler t için."""
        s = self.state(t)
        R = euler_zyx_to_R(s["roll"][0], s["pitch"][0], s["yaw"][0])
        return make_T(R, [s["X"][0], s["Y"][0], s["Z"][0]])


# --- Body angular velocity ve acceleration ----------------------------------------------------

def body_rates(euler, euler_dot, euler_ddot):
    """ZYX Euler angle'larından body angular velocity (p, q, r) ve türevi (ṗ, q̇, ṙ), derece/s ve derece/s².

    euler = (φ, θ, ψ) derece; türevleri derece/s, derece/s². Formüller (aerospace convention):
        p = φ̇ − ψ̇ sθ
        q = θ̇ cφ + ψ̇ cθ sφ
        r = −θ̇ sφ + ψ̇ cθ cφ
    Türevleri çarpım kuralıyla; açı türevleri radyana çevrilerek (trigonometrik fonksiyonların türevi için).
    """
    phi, th, _ = (np.radians(x) for x in euler)
    dphi, dth, dpsi = (np.radians(x) for x in euler_dot)
    ddphi, ddth, ddpsi = (np.radians(x) for x in euler_ddot)
    sf, cf, st, ct = np.sin(phi), np.cos(phi), np.sin(th), np.cos(th)

    p = dphi - dpsi * st
    q = dth * cf + dpsi * ct * sf
    r = -dth * sf + dpsi * ct * cf
    dp = ddphi - ddpsi * st - dpsi * dth * ct
    dq = ddth * cf - dth * dphi * sf + ddpsi * ct * sf - dpsi * dth * st * sf + dpsi * dphi * ct * cf
    dr = -ddth * sf - dth * dphi * cf + ddpsi * ct * cf - dpsi * dth * st * cf - dpsi * dphi * ct * sf
    return tuple(np.degrees(x) for x in (p, q, r)), tuple(np.degrees(x) for x in (dp, dq, dr))


# --- Ground truth tablosu ---------------------------------------------------------------------

GT_COLUMNS = (["frame", "t_s"]
              + ["X_mm", "Y_mm", "Z_mm", "roll_deg", "pitch_deg", "yaw_deg"]
              + ["vX_mm_s", "vY_mm_s", "vZ_mm_s", "droll_deg_s", "dpitch_deg_s", "dyaw_deg_s"]
              + ["aX_mm_s2", "aY_mm_s2", "aZ_mm_s2", "ddroll_deg_s2", "ddpitch_deg_s2", "ddyaw_deg_s2"]
              + ["p_deg_s", "q_deg_s", "r_deg_s", "dp_deg_s2", "dq_deg_s2", "dr_deg_s2"]
              + ["qw", "qx", "qy", "qz"])


def ground_truth_rows(traj, fps):
    """Frame 1 = t 0. Her frame için GT_COLUMNS sırasında bir satır."""
    n = round(traj.duration_s * fps) + 1
    t = np.arange(n) / fps
    s = traj.state(t)
    val, vel, acc = ([s[ax][i] for ax in AXES] for i in range(3))
    (p, q, r), (dp, dq, dr) = body_rates(val[3:], vel[3:], acc[3:])
    rows = []
    for i in range(n):
        R = euler_zyx_to_R(val[3][i], val[4][i], val[5][i])
        rows.append([i + 1, t[i]] + [x[i] for x in val] + [x[i] for x in vel] + [x[i] for x in acc]
                    + [p[i], q[i], r[i], dp[i], dq[i], dr[i]] + list(R_to_quat(R)))
    return rows


def write_ground_truth_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(GT_COLUMNS)
        for row in rows:
            w.writerow([row[0]] + [f"{x:.6f}" for x in row[1:]])


# --- Rapor: grafik ve framing ------------------------------------------------------------------

def plot(traj, path, fps=1000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(round(traj.duration_s * fps) + 1) / fps
    s = traj.state(t)
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for i, ax_name in enumerate(AXES):
        ax = axs[i % 3, i // 3]
        val, vel, _ = s[ax_name]
        unit = "mm" if i < 3 else "°"
        ax.plot(t, val, label=f"{ax_name} [{unit}]")
        ax2 = ax.twinx()
        ax2.plot(t, vel, color="tab:orange", lw=0.8, ls="--", label=f"hız [{unit}/s]")
        ax.set_ylabel(f"{ax_name} [{unit}]")
        ax2.set_ylabel(f"[{unit}/s]", color="tab:orange")
        ax.axvline(0.5, color="gray", lw=0.6, ls=":")      # öncelikli pencere sonu
        ax.grid(alpha=0.3)
    for ax in axs[-1]:
        ax.set_xlabel("t [s]")
    fig.suptitle(f"{traj.name}: değer (mavi) ve hız (turuncu, kesikli). Dikey çizgi: 0,5 s")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def framing_report(traj, scene_cfg, bbox_B, tag_size_mm, fps=200):
    """Store'un bounding box'ı ne kadar süre tamamen kadrajda? Tag'in görüntüdeki yaklaşık en küçük boyu?"""
    from sst.camera import intrinsics_from_blender, look_at_T, project
    from sst.geometry import transform

    c, r = scene_cfg["camera"], scene_cfg["render"]
    K = intrinsics_from_blender(c["lens_mm"], c["sensor_width_mm"], r["width"], r["height"])
    T_PC = look_at_T(c["position_mm"], c["target_mm"], c["image_down_hint"])
    t_inside, tag_px = None, np.inf
    for t in np.arange(round(traj.duration_s * fps) + 1) / fps:
        T_PB = traj.pose(t)
        uv, depth = project(K, T_PC, transform(T_PB, bbox_B))
        inside = (depth > 0).all() and (uv >= 0).all() and (uv[:, 0] <= r["width"]).all() \
            and (uv[:, 1] <= r["height"]).all()
        if not inside:
            break
        t_inside = t
        tag_px = min(tag_px, K[0, 0] * tag_size_mm / np.linalg.norm(T_PB[:3, 3] - T_PC[:3, 3]))
    return t_inside, tag_px


def obj_bbox_corners(obj_path):
    v = np.array([line.split()[1:4] for line in open(obj_path) if line.startswith("v ")], dtype=float)
    lo, hi = v.min(0), v.max(0)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def main():
    traj_path, out_dir = ROOT / sys.argv[1], ROOT / sys.argv[2]
    out_dir.mkdir(parents=True, exist_ok=True)
    traj = Trajectory.from_toml(traj_path)
    plot(traj, out_dir / "trajectory.png")

    for t_s in [t for t in (0.25, 0.5, 1.0) if t <= traj.duration_s + 1e-9]:
        s = traj.state(t_s)
        print(f"[trajectory] {traj.name} t = {t_s} s: "
              + "  ".join(f"{ax}={s[ax][0]:+.1f}" for ax in AXES))

    scene_path = ROOT / (sys.argv[3] if len(sys.argv) > 3 else "configs/scene.toml")
    scene = tomllib.loads(scene_path.read_text())
    markers = tomllib.loads((ROOT / scene["store"]["markers"]).read_text())
    bbox = obj_bbox_corners(ROOT / scene["store"]["mesh"])
    t_in, tag_px = framing_report(traj, scene, bbox, markers["tag_size_mm"])
    if t_in is None:
        print("[trajectory] framing: store t = 0'da bile tamamen kadrajda DEĞİL (kamerayı uzaklaştır ya da hedefi değiştir)")
    else:
        print(f"[trajectory] framing: store tamamen kadrajda t = 0 … {t_in:.3f} s,"
              f" bu sürede tag ≥ {tag_px:.0f} px  -> {out_dir / 'trajectory.png'}")


if __name__ == "__main__":
    main()
