"""논문 5.2절 비최소위상 회전-병진 질량 (식 59, 표 1) — Model B / ISS 파이프라인 검증용 순수 파이썬 시뮬레이터.

  M θ̈ = l_y (u − g(y)) − 2 l_x (d θ̇ + k θ)
  m ẍ = u − f_v ẋ − g(y),   g(y) = c sin(2π y / l_m),   y = x − l_y θ
  C(s) = 5·10³ (s + 4π)/(s + 20π)  (ZOH 이산화, 1 kHz)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import cont2discrete

P = dict(m=20.0, lx=1.0, ly=1.0, M=40.0 / 3.0, fv=50.0, k=25e3 / 3.0, d=575.0 / 3.0, lm=0.05, c=1.0)


def deriv(s, u, p=P):
    th, dth, x, dx = s
    y = x - p["ly"] * th
    g = p["c"] * np.sin(2 * np.pi * y / p["lm"])
    ddth = (p["ly"] * (u - g) - 2 * p["lx"] * (p["d"] * dth + p["k"] * th)) / p["M"]
    ddx = (u - p["fv"] * dx - g) / p["m"]
    return np.array([dth, ddth, dx, ddx])


def controller(fs: float):
    num, den = [5e3, 5e3 * 4 * np.pi], [1.0, 20 * np.pi]
    b, a, _ = cont2discrete((num, den), 1.0 / fs, method="zoh")
    b = np.atleast_1d(np.squeeze(b))
    a = np.atleast_1d(np.squeeze(a))
    return b / a[0], a / a[0]


def run(r, fs: float = 1000.0, u_ff=None, noise=None, nsub: int = 10):
    """폐루프. 반환 dict(y, u, e) — u 는 플랜트 입력 전체 (피드백 + FF + 잡음)."""
    r = np.asarray(r, float)
    N = len(r)
    Ts = 1.0 / fs
    h = Ts / nsub
    b, a = controller(fs)
    s = np.zeros(4)
    y = np.zeros(N)
    u = np.zeros(N)
    e_hist = np.zeros(len(b))
    ufb_hist = np.zeros(len(a) - 1)
    for k in range(N):
        y[k] = s[2] - P["ly"] * s[0]
        e = r[k] - y[k]
        e_hist = np.roll(e_hist, 1)
        e_hist[0] = e
        ufb = float(b @ e_hist - a[1:] @ ufb_hist)
        ufb_hist = np.roll(ufb_hist, 1)
        if len(ufb_hist):
            ufb_hist[0] = ufb
        uk = ufb + (u_ff[k] if u_ff is not None else 0.0) + (noise[k] if noise is not None else 0.0)
        u[k] = uk
        for _ in range(nsub):                                   # RK4, ZOH 입력
            k1 = deriv(s, uk)
            k2 = deriv(s + 0.5 * h * k1, uk)
            k3 = deriv(s + 0.5 * h * k2, uk)
            k4 = deriv(s + h * k3, uk)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return dict(y=y, u=u, e=r - y)


def reference(fs: float = 1000.0):
    """논문 Fig. 15 형태: 0 → 0.1 m → 0 (3 s)."""
    from ..reference.profiles import RefBuilder
    Ts_ms = 1000.0 / fs
    b = RefBuilder(0.0, Ts_ms)
    b.dwell_ms(500)
    cls = (0.12e-3, 1e-6, 5e-8)                                 # m/ms, m/ms², m/ms³ = 0.12 m/s, 1 m/s², 50 m/s³
    b.move(0.1, cls)
    b.dwell_ms(50)
    b.move(0.0, cls)
    n = int(3.0 * fs)
    r = b.build()
    return np.concatenate([r, np.full(max(n - len(r), 0), r[-1])])[:n]
