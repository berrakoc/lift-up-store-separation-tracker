"""sst.trajectory testleri: analitik türevler doğru mu, başlangıç koşulları sağlanıyor mu, body rates."""

from pathlib import Path

import numpy as np
import pytest

from sst.geometry import euler_zyx_to_R
from sst.trajectory import AXES, GT_COLUMNS, Axis, Trajectory, body_rates, ground_truth_rows

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(params=["trajectory_1.toml", "trajectory_2.toml", "trajectory_eglin.toml"])
def traj(request):
    return Trajectory.from_toml(CONFIGS / request.param)


def numerical_derivative(f, t, h=1e-5):
    return (f(t + h) - f(t - h)) / (2 * h)       # central difference: hatası O(h²)


def test_analytic_derivatives_match_numerical(traj):
    """Plan: analitik velocity ve acceleration, numerical türevle 1e-6 düzeyinde örtüşmeli (bağıl)."""
    t = np.linspace(0.01, traj.duration_s, 200)
    for ax in AXES:
        axis = traj.axes[ax]
        val, vel, acc = axis.evaluate(t)
        vel_num = numerical_derivative(lambda x: axis.evaluate(x)[0], t)
        acc_num = numerical_derivative(lambda x: axis.evaluate(x)[1], t)
        assert np.allclose(vel, vel_num, rtol=1e-6, atol=1e-6 * np.abs(vel).max()), ax
        assert np.allclose(acc, acc_num, rtol=1e-6, atol=1e-6 * np.abs(acc).max()), ax


def test_starts_at_rest(traj):
    """t = 0: store pylon'da. Her eksende değer = 0 ve hız = 0."""
    s = traj.state(0.0)
    for ax in AXES:
        assert np.isclose(s[ax][0], 0) and np.isclose(s[ax][1], 0), ax
    assert np.allclose(traj.pose(0.0), np.eye(4))


def test_ejector_dominates_first_instant():
    """Z ivmesi t = 0'da ejector + g (≈ 195 m/s²), ~60 ms sonra yalnızca g'ye iner."""
    z = Axis(accel=9810.0, ramp_rate=3700.0, ramp_tau=0.02)
    _, _, a0 = z.evaluate(0.0)
    _, v60, a60 = z.evaluate(0.06)
    assert np.isclose(a0, 9810 + 3700 / 0.02)
    assert abs(a60 - 9810) < 0.06 * 3700 / 0.02       # e^-3 ≈ %5
    assert v60 > 0.95 * 3700


def test_body_rates_reduce_to_euler_rates_when_level():
    """Roll = pitch = 0 iken p = φ̇, q = θ̇, r = ψ̇."""
    (p, q, r), _ = body_rates((0, 0, 30), (5, 7, 11), (0, 0, 0))
    assert np.allclose([p, q, r], [5, 7, 11])


def test_body_rates_match_rotation_matrix_derivative(traj):
    """Bağımsız kontrol: [ω]× = Rᵀ·Ṙ (body frame'de). Ṙ'yi numerical türevle hesaplayıp karşılaştır."""
    for t in (0.1, 0.4, 0.8):
        s = traj.state(t)
        (p, q, r), _ = body_rates([s[a][0] for a in AXES[3:]], [s[a][1] for a in AXES[3:]],
                                  [s[a][2] for a in AXES[3:]])
        R = lambda x: euler_zyx_to_R(*(traj.axes[a].evaluate(x)[0] for a in AXES[3:]))   # noqa: E731
        W = R(t).T @ numerical_derivative(R, t)                                          # skew-symmetric
        w_num = np.degrees([W[2, 1], W[0, 2], W[1, 0]])
        assert np.allclose([p, q, r], w_num, atol=1e-4)


def test_body_rate_derivatives_match_numerical(traj):
    def pqr(x):
        s = traj.state(x)
        return np.array(body_rates([s[a][0] for a in AXES[3:]], [s[a][1] for a in AXES[3:]],
                                   [s[a][2] for a in AXES[3:]])[0])
    for t in (0.1, 0.4, 0.8):
        s = traj.state(t)
        _, dpqr = body_rates([s[a][0] for a in AXES[3:]], [s[a][1] for a in AXES[3:]],
                             [s[a][2] for a in AXES[3:]])
        assert np.allclose(dpqr, numerical_derivative(pqr, t), atol=1e-3)


def test_ground_truth_rows_shape(traj):
    rows = ground_truth_rows(traj, fps=100)
    assert len(rows) == round(traj.duration_s * 100) + 1 and all(len(r) == len(GT_COLUMNS) for r in rows)
    assert rows[0][0] == 1 and rows[0][1] == 0.0 and np.isclose(rows[-1][1], traj.duration_s)


def test_fit_recovers_known_axis():
    """sst.trajectory_fit: gürültüsüz veriden bilinen bir eksenin değerleri geri elde edilmeli."""
    from sst.trajectory_fit import fit_axis
    truth = Axis(accel=1.5, ramp_rate=-20.0, ramp_tau=0.08, bump_amp=4.0, bump_decay=5.0, bump_freq=1.5)
    t = np.linspace(0.01, 0.33, 33)
    fitted, rms = fit_axis(t, truth.evaluate(t)[0], with_bump=True)
    assert rms < 1e-3
    tt = np.linspace(0, 0.33, 50)
    assert np.allclose(fitted.evaluate(tt)[0], truth.evaluate(tt)[0], atol=1e-2)


def test_eglin_fit_follows_experiment():
    """trajectory_eglin.toml, sayısallaştırılmış Eglin deney noktalarından ölçüm aralığında az sapmalı."""
    from sst.trajectory_fit import load_series
    traj = Trajectory.from_toml(CONFIGS / "trajectory_eglin.toml")
    series = load_series(CONFIGS / "eglin_pid94_exp.csv")
    # Tolerans: sayısallaştırma ~ grafik ölçeğinin %0,5'i (Z ekseni 1,4 m -> ~7 mm). Z'nin en büyük sapması (~15 mm)
    # ejector anında (t ≈ 0,04 s), ivmenin en hızlı değiştiği yerde.
    for ax, tol in (("X", 3), ("Y", 3), ("Z", 20), ("roll", 0.1), ("pitch", 0.15), ("yaw", 0.1)):   # mm, °
        t, y = series[ax].T
        assert np.abs(traj.axes[ax].evaluate(t)[0] - y).max() < tol, ax
