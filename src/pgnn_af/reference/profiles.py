"""기준 궤적 생성기 (계획서 3.2절).

단위는 호출하는 쪽이 정합니다. AF 에서는 위치 code, 시간 ms, 속도 code/ms, 가속도 code/ms², jerk code/ms³.
"""
from __future__ import annotations

import math

import numpy as np


def scurve_timing(D: float, vmax: float, amax: float, jmax: float):
    """3차(jerk 제한) 점대점 이동의 구간 시간. 반환 (Tj, Tc, Tv, a, v)

    가속 구간 = jerk +j (Tj) → 일정 가속 (Tc) → jerk −j (Tj), 등속 Tv, 감속은 대칭.
    """
    D = abs(float(D))
    if D <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    a = float(amax)
    if vmax * jmax < a * a:                     # amax 에 닿기 전에 vmax 에 도달
        a = math.sqrt(vmax * jmax)
    Tj = a / jmax
    v = float(vmax)
    Tc = v / a - Tj
    d_acc = v * (2 * Tj + Tc) / 2
    if 2 * d_acc > D:                           # vmax 까지 못 감: D = v (Tj + v/a)
        v = a * (-Tj + math.sqrt(Tj * Tj + 4 * D / a)) / 2
        Tc = v / a - Tj
        if Tc < 0:                              # 일정 가속 구간도 없음: D = 2 j Tj³
            Tj = (D / (2 * jmax)) ** (1.0 / 3.0)
            a = jmax * Tj
            v = jmax * Tj * Tj
            Tc = 0.0
        d_acc = v * (2 * Tj + Tc) / 2
    Tv = max((D - 2 * d_acc) / v, 0.0)
    return Tj, max(Tc, 0.0), Tv, a, v


def scurve_move(p0: float, p1: float, vmax: float, amax: float, jmax: float, Ts: float) -> np.ndarray:
    """p0 → p1 3차 프로파일을 Ts 간격으로 샘플링 (양 끝 포함)."""
    D = float(p1) - float(p0)
    if abs(D) < 1e-12:
        return np.array([float(p0)])
    Tj, Tc, Tv, a, v = scurve_timing(abs(D), vmax, amax, jmax)
    J = a / Tj if Tj > 0 else 0.0
    durs = [Tj, Tc, Tj, Tv, Tj, Tc, Tj]
    jerks = [J, 0.0, -J, 0.0, -J, 0.0, J]
    T = sum(durs)
    n = int(math.ceil(T / Ts))
    t = np.arange(n + 1) * Ts
    s = np.empty_like(t)
    done = np.zeros(len(t), bool)
    x0 = v0 = a0 = 0.0
    t0 = 0.0
    for d, jk in zip(durs, jerks):
        m = (~done) & (t <= t0 + d)
        tau = t[m] - t0
        s[m] = x0 + v0 * tau + a0 * tau ** 2 / 2 + jk * tau ** 3 / 6
        done |= m
        x0, v0, a0 = (x0 + v0 * d + a0 * d * d / 2 + jk * d ** 3 / 6,
                      v0 + a0 * d + jk * d * d / 2,
                      a0 + jk * d)
        t0 += d
    s[~done] = x0
    if x0 > 0:
        s *= abs(D) / x0
    s[-1] = abs(D)
    return float(p0) + math.copysign(1.0, D) * s


def crit_damped_move(p0: float, p1: float, tr: float, Ts: float, n_tau: float = 10.0) -> np.ndarray:
    """동운 방법론의 기준 응답 y = p0 + A[1 − (1 + t/τ)e^{−t/τ}], τ = tr/3.36 (tr: 10~90 % 상승 시간)."""
    tau = tr / 3.36
    t = np.arange(0.0, n_tau * tau, Ts)
    A = float(p1) - float(p0)
    y = p0 + A * (1 - (1 + t / tau) * np.exp(-t / tau))
    return np.append(y, float(p1))


def sine_segment(center: float, amp: float, f_hz: float, periods: int, Ts: float) -> np.ndarray:
    """중심에서 시작해 중심에서 끝나는 사인. 앞뒤 한 주기씩 raised-cosine 으로 키우고 줄임. Ts [ms]."""
    Tp = 1000.0 / f_hz
    total = (periods + 2) * Tp
    t = np.arange(0.0, total + 0.5 * Ts, Ts)
    env = np.ones_like(t)
    up = t < Tp
    env[up] = 0.5 * (1 - np.cos(np.pi * t[up] / Tp))
    dn = t > total - Tp
    env[dn] = 0.5 * (1 - np.cos(np.pi * (total - t[dn]) / Tp))
    y = center + amp * env * np.sin(2 * np.pi * t / Tp)
    y[0] = center
    y[-1] = center
    return y


class RefBuilder:
    """구간을 이어 붙여 하나의 기준 궤적을 만듦 (연속성 유지)."""

    def __init__(self, p0: float, Ts: float):
        self.Ts = float(Ts)
        self.p = float(p0)
        self.parts = [np.array([self.p])]

    def add(self, seg) -> "RefBuilder":
        seg = np.asarray(seg, float)
        if len(seg) == 0:
            return self
        if abs(seg[0] - self.p) < 1e-9:
            seg = seg[1:]
        if len(seg):
            self.parts.append(seg)
            self.p = float(seg[-1])
        return self

    def move(self, p1: float, cls, kind: str = "scurve", tr: float | None = None) -> "RefBuilder":
        if kind == "crit":
            return self.add(crit_damped_move(self.p, p1, tr, self.Ts))
        v, a, j = cls
        return self.add(scurve_move(self.p, p1, v, a, j, self.Ts))

    def dwell_ms(self, ms: float) -> "RefBuilder":
        n = max(int(round(ms / self.Ts)), 1)
        return self.add(np.full(n + 1, self.p))

    def sine(self, amp: float, f_hz: float, periods: int) -> "RefBuilder":
        return self.add(sine_segment(self.p, amp, f_hz, periods, self.Ts))

    def build(self) -> np.ndarray:
        return np.concatenate(self.parts)
