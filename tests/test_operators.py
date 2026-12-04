"""연산자·궤적 생성기 (계획서 12장: 연산자 정확성)."""
import numpy as np

from pgnn_af.physics.model_a import features_a, rows_from_states, tphy_a, window_a
from pgnn_af.physics.model_b import diff_basis, rows_b
from pgnn_af.reference.profiles import scurve_move, scurve_timing


def test_quadratic_exact():
    Ts = 0.05
    t = np.arange(200) * Ts
    p0, v0, a = 100.0, 30.0, 12.0
    y = p0 + v0 * t + 0.5 * a * t * t
    f = features_a(y, 0.0, Ts, d=0, sign_mode="sign")
    k = 100
    # Δδ² y = a 정확,  Δδ y = v(k + ½),  Δy = y(k + ½)
    assert np.isclose(f["acc"][k], a)
    assert np.isclose(f["vel"][k], v0 + a * (k + 0.5) * Ts)
    assert np.isclose(f["pos"][k], p0 + v0 * (k + 0.5) * Ts + 0.5 * a * ((k + 0.5) * Ts) ** 2 + a * Ts * Ts / 8)
    assert f["valid"][2:-3].all() and not f["valid"][:2].any() and not f["valid"][-3:].any()


def test_delay_shift_and_ff_consistency():
    Ts = 0.05
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=300))
    f0 = features_a(y, 0.3, Ts, d=0)
    f2 = features_a(y, 0.3, Ts, d=2)
    assert np.allclose(f2["acc"][10:-10], f0["acc"][12:-8])
    T = tphy_a(f0)
    assert T.shape == (300, 6) and np.allclose(T[50, 4], 1.0) and np.allclose(T[50, 5], 0.3)
    W = window_a(y, 0.0, 0)
    assert np.isclose(W[50, 0], 0.5 * (y[53] + y[52])) and np.isclose(W[50, 4], 0.5 * (y[49] + y[48]))


def test_rows_from_states_matches_state():
    T, X, W = rows_from_states([1000.0], [200.0], [0.0], [0.5], 0.05, sign_mode="sign")
    assert np.isclose(X[0, 1], 200.0) and np.isclose(X[0, 2], 0.0) and np.isclose(X[0, 3], 0.5)
    assert np.isclose(T[0, 2], 1.0)


def test_scurve_limits():
    Ts = 0.05
    v, a, j = 800.0, 2000.0, 20000.0
    for D in (30.0, 500.0, 3000.0, 9000.0):
        y = scurve_move(0.0, D, v, a, j, Ts)
        assert np.isclose(y[0], 0.0) and np.isclose(y[-1], D)
        vel = np.diff(y) / Ts
        acc = np.diff(vel) / Ts
        assert vel.max() <= v * 1.01 and np.all(vel >= -1e-9)
        assert np.abs(acc).max() <= a * 1.05
    Tj, Tc, Tv, aa, vv = scurve_timing(9000.0, v, a, j)
    assert np.isclose(vv, v) and np.isclose(aa, a)


def test_diff_basis_invertible_and_rows_b():
    B = diff_basis(6)
    assert np.isclose(abs(np.linalg.det(B)), 1.0)
    y = np.arange(50, dtype=float) ** 1.5
    u = np.sin(np.arange(50))
    rb = rows_b(y, u, 0.0, 0.05, n_k=2, n_a=5, n_pw=3, n_u=2, d_feat=0)
    k = 20
    w_newest = y[k + 2 + 3 + 1]
    assert np.isclose(rb["T"][k, 0], w_newest)                    # 0 차 차분 = 최신 샘플
    assert np.isclose(rb["U"][k, 0], u[k - 1]) and np.isclose(rb["U"][k, 1], u[k - 2])
