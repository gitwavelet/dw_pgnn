"""Model A 물리 레이어 (계획서 2.2~2.4절, 논문 식 (53), (55), (57)).

    û(k) = θ_m Δδ²x̂ + θ_b Δδx̂ + θ_c Δsgn(δx̂) + θ_k Δx̂ + θ_0 + θ_g s_θ        (LIP)
    δ = (q − q⁻¹)/(2Ts),  Δ = (q + 1)/2,  x̂ = L⁻¹(q) q^d y   (알려진 센서 지연 d, 센서 LPF 는 고정 연산자)

학습(y 사용)과 피드포워드(r 사용)가 반드시 같은 함수(features_a)를 씁니다.
"""
from __future__ import annotations

import numpy as np

COLS_A = ["acc", "vel", "sgn", "pos", "one", "s_theta"]
XRAW_COLS = ["pos", "vel", "acc", "s_theta"]


def shift(a: np.ndarray, s: int) -> np.ndarray:
    """out[k] = a[k+s] (범위 밖은 NaN)."""
    a = np.asarray(a, float)
    n = len(a)
    out = np.full(n, np.nan)
    if abs(s) >= n:
        return out
    if s == 0:
        out[:] = a
    elif s > 0:
        out[: n - s] = a[s:]
    else:
        out[-s:] = a[: n + s]
    return out


def sgn_fun(v: np.ndarray, mode: str = "tanh", v_s: float = 1.0) -> np.ndarray:
    if mode == "sign":
        return np.sign(v)
    return np.tanh(v / float(v_s))


def features_a(seq, s_theta, Ts: float, d: int = 0, lpf_a: float = 0.0,
               sign_mode: str = "tanh", v_s: float = 1.0) -> dict:
    """seq (y 또는 r) → 샘플별 물리 특징.  Ts [ms].  창 범위: seq[k+d−2(−1)] … seq[k+d+3]."""
    x = shift(np.asarray(seq, float), int(d))
    if lpf_a:
        x = (x - lpf_a * shift(x, -1)) / (1.0 - lpf_a)
    v = (shift(x, 1) - shift(x, -1)) / (2.0 * Ts)
    acc = (shift(x, 2) - 2.0 * x + shift(x, -2)) / (4.0 * Ts * Ts)
    sg = sgn_fun(v, sign_mode, v_s)

    def D(z):
        return 0.5 * (shift(z, 1) + z)

    s = np.broadcast_to(np.asarray(s_theta, float), x.shape).astype(float)
    f = dict(pos=D(x), vel=D(v), acc=D(acc), sgn=D(sg), s_theta=s, x=x)
    f["valid"] = np.isfinite(f["pos"]) & np.isfinite(f["vel"]) & np.isfinite(f["acc"]) & np.isfinite(f["sgn"])
    return f


def window_a(seq, s_theta, d: int = 0, lpf_a: float = 0.0) -> np.ndarray:
    """논문 NN 베이스라인 (식 56) 입력: Δ[x(k+2), …, x(k−2)] + s_θ  (6 열)."""
    x = shift(np.asarray(seq, float), int(d))
    if lpf_a:
        x = (x - lpf_a * shift(x, -1)) / (1.0 - lpf_a)
    cols = [0.5 * (shift(x, j + 1) + shift(x, j)) for j in (2, 1, 0, -1, -2)]
    s = np.broadcast_to(np.asarray(s_theta, float), x.shape).astype(float)
    return np.column_stack(cols + [s])


def tphy_a(f: dict, extra_sgn_cos: bool = False) -> np.ndarray:
    cols = [f["acc"], f["vel"], f["sgn"], f["pos"], np.ones_like(f["pos"]), f["s_theta"]]
    if extra_sgn_cos:
        cols.append(f["sgn"] * np.sqrt(np.clip(1.0 - f["s_theta"] ** 2, 0.0, 1.0)))
    return np.column_stack(cols)


def tphy_names(extra_sgn_cos: bool = False) -> list[str]:
    return ["theta_m", "theta_b", "theta_c", "theta_k", "theta_0", "theta_g"] + (["theta_cp"] if extra_sgn_cos else [])


def xraw_a(f: dict) -> np.ndarray:
    return np.column_stack([f["pos"], f["vel"], f["acc"], f["s_theta"]])


def rows_from_states(pos, vel, acc, s_theta, Ts: float, d: int = 0, lpf_a: float = 0.0,
                     sign_mode: str = "tanh", v_s: float = 1.0, extra_sgn_cos: bool = False):
    """상태 (위치, 속도, 가속도, 자세) 격자 → (Tphy, Xraw, Xwin).  2차 궤적 창으로 만들어 같은 특징 함수를 통과시킴."""
    pos, vel, acc, s_theta = np.broadcast_arrays(*(np.asarray(a, float).ravel() for a in (pos, vel, acc, s_theta)))
    j = np.arange(-6, 8) * Ts                                    # 창 (d, LPF 여유 포함)
    T_rows, X_rows, W_rows = [], [], []
    c = 6
    for p, v, a, s in zip(pos, vel, acc, s_theta):
        seq = p + v * j + 0.5 * a * j * j
        f = features_a(seq, s, Ts, 0, lpf_a, sign_mode, v_s)      # 상태 정의 자체가 지연 보정 후 위치
        T_rows.append(tphy_a(f, extra_sgn_cos)[c])
        X_rows.append(xraw_a(f)[c])
        W_rows.append(window_a(seq, s, 0, lpf_a)[c])
    return np.array(T_rows), np.array(X_rows), np.array(W_rows)
