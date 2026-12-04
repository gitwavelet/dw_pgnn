"""학습 실험(D1~D3), 운전 조건 라이브러리(Φ_ff), 평가용 기준 궤적 (계획서 3.2, 4.1, 9.3절)."""
from __future__ import annotations

import math

import numpy as np

from .profiles import RefBuilder

SIM_FULL = 8192.0                       # 시뮬레이터 code ±8192
DW_OFFSET = 8192.0                      # 실물 14bit = 시뮬레이터 + 8192


def speed(cfg: dict, name: str):
    return tuple(float(v) for v in cfg["reference"]["speed_classes"][name])


def _loguniform(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


# ---------------------------------------------------------------- 학습 실험 (Z^N)
def program_D1(cfg, rng, Ts, pos_range, classes, n_moves, step_min, step_max, dwell_ms):
    """D1 프로파일 이동: 무작위 시작·크기(로그 균등)·방향·속도 등급, 이동 사이 정지."""
    lo, hi = pos_range
    b = RefBuilder(rng.uniform(0.5 * lo, 0.5 * hi), Ts)
    b.dwell_ms(dwell_ms[1])
    for _ in range(int(n_moves)):
        st = _loguniform(rng, step_min, step_max) * rng.choice([-1.0, 1.0])
        p1 = b.p + st
        if p1 < lo or p1 > hi:
            p1 = b.p - st
        p1 = float(np.clip(p1, lo, hi))
        if abs(p1 - b.p) < 0.5 * step_min:
            continue
        b.move(p1, speed(cfg, str(rng.choice(classes))))
        b.dwell_ms(rng.uniform(*dwell_ms))
    return b.build()


def program_D2(cfg, Ts, pos_range, velocities, amax, jmax):
    """D2 등속 스윕: 영역 끝에서 끝까지 왕복 (위치별 마찰·복원력)."""
    lo, hi = pos_range
    b = RefBuilder(lo, Ts)
    b.dwell_ms(20)
    for v in velocities:
        b.move(hi, (v, amax, jmax))
        b.dwell_ms(20)
        b.move(lo, (v, amax, jmax))
        b.dwell_ms(20)
    return b.build()


def program_D3(cfg, Ts, pos_range, freqs_hz, amps, periods):
    """D3 사인 추종: 방향 전환과 양 끝 동작."""
    lo, hi = pos_range
    c = 0.5 * (lo + hi)
    half = 0.95 * 0.5 * (hi - lo)
    b = RefBuilder(c, Ts)
    b.dwell_ms(20)
    for f in freqs_hz:
        for A in amps:
            b.sine(min(float(A), half), float(f), int(periods))
            b.dwell_ms(15)
    return b.build()


def training_programs(cfg: dict, Ts: float, rng) -> dict:
    ds = cfg["dataset"]
    pr = ds["train_pos"]
    d1, d2, d3 = ds["D1"], ds["D2"], ds["D3"]
    return {
        "D1": program_D1(cfg, rng, Ts, pr, ds["train_classes"], d1["n_moves"], d1["step_min"],
                         d1["step_max"], d1["dwell_ms"]),
        "D2": program_D2(cfg, Ts, pr, d2["velocities"], d2["amax"], d2["jmax"]),
        "D3": program_D3(cfg, Ts, pr, d3["freqs_hz"], d3["amps"], d3["periods"]),
    }


# ---------------------------------------------------------------- 운전 조건 라이브러리 (Definition 3.3)
def operating_library(cfg: dict, Ts: float, n_moves: int, n_sweeps: int, n_sines: int, seed: int):
    """앞으로 FF 에 들어갈 기준 궤적들. 반환 [(r, theta_deg), ...]

    사용 스트로크 전체, 모든 속도 등급(vfast 포함), 자세 [-90°, 90°] 연속 범위.
    """
    rng = np.random.default_rng(seed)
    op = cfg["operating_region"]
    lo, hi = op["pos"]
    th_lo, th_hi = op["postures_deg"]
    classes = op["classes"]
    out = []
    per = 25
    for i in range(0, int(n_moves), per):
        th = float(rng.uniform(th_lo, th_hi))
        b = RefBuilder(rng.uniform(lo, hi), Ts)
        b.dwell_ms(5)
        for _ in range(min(per, n_moves - i)):
            p1 = float(rng.uniform(lo, hi))
            if rng.random() < 0.4:                        # 작은 스텝도 포함
                p1 = float(np.clip(b.p + rng.choice([-1, 1]) * _loguniform(rng, 20, 600), lo, hi))
            b.move(p1, speed(cfg, str(rng.choice(classes))))
            b.dwell_ms(rng.uniform(2, 10))
        out.append((b.build(), th))
    for _ in range(int(n_sweeps)):
        th = float(rng.uniform(th_lo, th_hi))
        v = _loguniform(rng, 10, 500)
        b = RefBuilder(lo, Ts)
        b.move(hi, (v, 1000, 10000)).dwell_ms(5).move(lo, (v, 1000, 10000))
        out.append((b.build(), th))
    for _ in range(int(n_sines)):
        th = float(rng.uniform(th_lo, th_hi))
        f = _loguniform(rng, 5, 100)
        amp = rng.uniform(300, 0.95 * 0.5 * (hi - lo))
        c = 0.5 * (lo + hi)
        b = RefBuilder(c, Ts)
        b.sine(amp, f, 2)
        out.append((b.build(), th))
    return out


# ---------------------------------------------------------------- 평가용 기준 궤적 (계획서 9.3)
def test_suite(cfg: dict, Ts: float) -> list[dict]:
    """논문 Fig. 11~13 을 AF 에 맞게 확장한 시험 세트 (학습에 쓰지 않음)."""
    mid = speed(cfg, "mid")
    T = []

    def go(name, group, var, moves, theta=0.0, start=None, pre=30, post=40, cls=mid):
        b = RefBuilder(moves[0] if start is None else start, Ts)
        b.dwell_ms(pre)
        for p in moves[1:]:
            b.move(p, cls)
            b.dwell_ms(post)
        T.append(dict(name=name, group=group, var=var, r=b.build(), theta_deg=float(theta)))

    go("base", "base", 0.0, [-3000, 3000, -3000])                                # Fig. 11
    go("extrap_pos", "extrap", 6500.0, [-3000, 6500, -3000])                     # Fig. 12
    for e in (-1000, 1000, 3000, 5000, 6500):                                    # Fig. 13a
        go(f"pos_end_{e}", "pos_end", float(e), [-4000, e, -4000])
    for i, c in enumerate(("slow", "mid", "fast", "vfast")):                     # Fig. 13b
        go(f"vel_{c}", "vel", float(speed(cfg, c)[0]), [-3000, 3000, -3000], cls=speed(cfg, c))
    for a in (500, 1000, 2000, 4000, 7000):                                      # Fig. 13c
        go(f"acc_{a}", "acc", float(a), [-3000, 3000, -3000], cls=(3000.0, float(a), 10.0 * a))
    for th in (-90, -60, -30, 30, 60, 90):                                       # 자세
        go(f"posture_{th}", "posture", float(th), [-3000, 3000, -3000], theta=th)
    for name, p0, p1 in (("dw_up_1000_2000", 1000, 2000), ("dw_up_1000_5000", 1000, 5000),     # 동운 표준 항목
                         ("dw_dn_15000_13000", 15000, 13000), ("dw_dn_15000_11000", 15000, 11000)):
        go(name, "dw", float(p1 - p0), [p0 - DW_OFFSET, p1 - DW_OFFSET], cls=speed(cfg, "fast"), post=60)
    b = RefBuilder(0.0, Ts)                                                       # 작은 스텝 (마찰 영역)
    b.dwell_ms(30)
    for s in (50, -50, 100, -100, 200, -200):
        b.move(b.p + s, mid)
        b.dwell_ms(25)
    T.append(dict(name="small_steps", group="small", var=0.0, r=b.build(), theta_deg=0.0))
    return T
