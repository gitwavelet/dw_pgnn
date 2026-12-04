"""Model A 충분성 진단 (diagnose/past_u.py): 합성 주파수 응답으로 검정·판정·증분 필터를 확인."""
import numpy as np

from pgnn_af.diagnose.past_u import (DEFAULTS, A_poly, DiagFF, basis_z, freq_test, model_H, pole_band,
                                     recursion_poly, verdict)

FS, P, D = 20000.0, 2048, 3
TS = 1000.0 / FS                                  # [ms]
PHYS = {"Ts_ms": TS, "d": D}
CFG = {"physics": {"lpf_a": 0.0}}
THETA0 = np.array([0.18, 0.10, 0.08])             # M0 구조의 {δ², δ, 1} 계수 (실제 |H| 크기와 비슷하게)


def _poles_c(f_hz, rho):
    ph = 2 * np.pi * f_hz * TS * 1e-3
    return np.array([2 * rho * np.cos(ph), -rho * rho])


def _synth_F(H_fun, n_pairs=8, noise=1e-3, seed=0):
    """dither 쌍 n_pairs 개의 교차 스펙트럼 (폐루프 간접법과 같은 형태): Su = |D|² T, Sy = |D|² T / H (+ 잡음)."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(P, 1.0 / FS)
    exc = np.zeros(len(f), bool)
    exc[2:205:2] = True                           # 약 20–2000 Hz, 짝수 bin 만 여기
    H = np.where(exc, H_fun(np.where(exc, f, 1.0)), 0.0)
    Su, Sy, Sd = [], [], []
    for _ in range(n_pairs):
        d2 = np.where(exc, 1.0, 0.0)
        T = 0.5 + 0.5j                            # 폐루프 전달 (임의)
        nz = noise * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f)))
        Su.append(d2 * T)
        Sy.append(np.where(exc, d2 * T / np.where(exc, H, 1.0) * (1.0 + nz), 0.0))
        Sd.append(d2)
    return dict(freqs=f, Su=np.array(Su), Sy=np.array(Sy), Sd=np.array(Sd), n_frames=[10] * n_pairs, P=P)


def _H_m0(f):
    B, _ = basis_z(f, TS, D, 0.0, "M0")
    return B @ THETA0


def _opts():
    return dict(DEFAULTS)


def test_no_poles_negative():
    """Model A 구조 그대로인 플랜트 → 과거 u 불필요 (G_u ≈ 0), 판정 A."""
    ft = freq_test(_synth_F(_H_m0), PHYS, CFG, _opts())
    assert ft["models"]["M0"]["V_val"] < 1e-4
    assert ft["G_u"] < 0.25
    assert verdict(ft, None, _opts())["code"] == "A"


def test_poles_positive():
    """역모델에 300 Hz 극점 (ρ 0.99) → G_u 큼, 극점 위치·반경 복원, 폐루프 확인 전이면 'B?'."""
    c = _poles_c(300.0, 0.99)

    def H(f):
        z = np.exp(1j * 2 * np.pi * f * TS * 1e-3)
        return _H_m0(f) * A_poly(c, [1, 2], np.ones(1))[0] / A_poly(c, [1, 2], z)

    ft = freq_test(_synth_F(H), PHYS, CFG, _opts())
    M2 = ft["models"]["M2"]
    assert ft["G_u"] > 0.5 and ft["drop_u"] > 2.0
    assert abs(M2["rho"] - 0.99) < 0.005
    assert abs(M2["roots_hz"][0] - 300.0) < 15.0
    lo, hi = ft["inc_band_hz"]
    assert lo < 300.0 < hi
    assert verdict(ft, None, _opts())["code"] == "B?"


def test_sensor_lpf_is_y_side():
    """대조군: 센서 LPF (y 쪽 극점 → 역모델에서는 FIR 영점) 는 y 창 FIR(M1) 이 흡수 → G_y 큼, G_u 작음."""
    a = 0.8

    def H(f):
        z = np.exp(1j * 2 * np.pi * f * TS * 1e-3)
        return _H_m0(f) * (1.0 - a / z) / (1.0 - a)

    ft = freq_test(_synth_F(H), PHYS, CFG, _opts())
    assert ft["G_y"] > 0.5
    assert ft["G_u"] < 0.25


def test_verdict_closed_loop_gate():
    ft = dict(G_y=0.0, G_u=0.9, drop_y=0.0, drop_u=50.0, models={"M2": {"rho": 0.99}})
    o = _opts()
    assert verdict(ft, dict(base=10.0, pastu=7.0), o)["code"] == "B"          # 구조 양성 + FF 개선
    assert verdict(ft, dict(base=10.0, pastu=9.9), o)["code"] == "A"          # 구조 양성이지만 추종 영향 작음
    ft_neg = dict(ft, G_u=0.01, drop_u=0.1)
    assert verdict(ft_neg, dict(base=10.0, pastu=None), o)["code"] == "A"     # 구조 음성


def test_pole_band_and_recursion():
    c = _poles_c(300.0, 0.99)
    roots, rho = recursion_poly(c, [1, 2])
    assert np.isclose(rho, 0.99)
    lo, hi = pole_band({"c": c, "lags": [1, 2]}, TS, [20.0, 1000.0])
    assert 140.0 < lo < 160.0 and 590.0 < hi < 610.0
    assert pole_band({"c": np.zeros(2), "lags": [1, 2]}, TS, [50.0, 900.0]) == [50.0, 900.0]


def test_increment_time_convention():
    """FFT 증분 필터가 basis_z 의 시간 규약 (z^j ↔ r(k+j)) 과 같은지: Ĥ_model − Ĥ_ref = z^d 이면 r 을 d 샘플 앞당김."""
    K = 6
    th = np.zeros(2 * K + 1)
    th[K] = 1.0                                   # 탭 z^(d−K+K) = z^d
    fits = {"M1": dict(model="M1", K=K, theta=np.zeros(2 * K + 1), c=np.zeros(0)),
            "M2": dict(model="M2", K=K, theta=th, c=np.zeros(0))}
    ff = DiagFF({"theta": np.zeros(1)}, PHYS, CFG, _opts(), fits, "M2", "M1", band_hz=[50.0, 1000.0])
    n = 8000
    k = np.arange(n)
    r = 100.0 * np.sin(2 * np.pi * 300.0 * k * TS * 1e-3)
    inc = ff.increment(r)
    want = 100.0 * np.sin(2 * np.pi * 300.0 * (k + D) * TS * 1e-3)
    mid = slice(1000, n - 1000)
    assert np.max(np.abs(inc[mid] - want[mid])) < 1.0
    assert np.allclose(model_H(fits["M2"], np.array([300.0]), TS, D, 0.0, [1, 2]),
                       np.exp(1j * 2 * np.pi * 300.0 * TS * 1e-3 * D))
