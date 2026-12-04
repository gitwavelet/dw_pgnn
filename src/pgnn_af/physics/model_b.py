"""Model B 물리 레이어 (계획서 2.5절, 논문 식 (39), (51)).

    û(k) = θ_yᵀ B·φ_y(k) + θ_uᵀ φ_u(k) + θ_c Δsgn + θ_g s_θ + θ_0 + f_NN
    φ_y = [y(k+n_k+n_pw+1), …, y(k+n_k−n_a+1)],  φ_u = [u(k−1), …, u(k−n_u)]

B 는 후진 차분 기저 (가역 삼각 행렬): 원시 지연값보다 회귀 행렬 조건수가 훨씬 좋고 모델은 동일합니다.
"""
from __future__ import annotations

from math import comb

import numpy as np

from .model_a import features_a, shift, xraw_a


def diff_basis(n_w: int) -> np.ndarray:
    """행 j = j 차 후진 차분 (최신 샘플 기준).  basis = window(최신 우선) @ Bᵀ"""
    B = np.zeros((n_w, n_w))
    for j in range(n_w):
        for i in range(j + 1):
            B[j, i] = (-1) ** i * comb(j, i)
    return B


def window_y(y, n_k: int, n_a: int, n_pw: int) -> np.ndarray:
    n_w = n_a + n_pw + 1
    top = n_k + n_pw + 1
    return np.column_stack([shift(y, top - i) for i in range(n_w)])


def lags_u(u, n_u: int) -> np.ndarray:
    if n_u <= 0:
        return np.zeros((len(u), 0))
    return np.column_stack([shift(u, -i) for i in range(1, n_u + 1)])


def names_b(n_w: int, n_u: int, use_sgn=True, use_s=True, use_one=True) -> list[str]:
    n = [f"dy{j}" for j in range(n_w)] + [f"u{i}" for i in range(1, n_u + 1)]
    return n + (["sgn"] if use_sgn else []) + (["s_theta"] if use_s else []) + (["one"] if use_one else [])


def ref_part_b(y, s_theta, Ts, n_k, n_a, n_pw, d_feat, sign_mode, v_s, use_sgn=True, use_s=True, use_one=True):
    """기준 궤적(또는 y) 쪽 회귀 항 [B·φ_y, sgn, s_θ, 1] 과 NN 특징 (u 지연 제외)."""
    W = window_y(y, n_k, n_a, n_pw)
    basis = W @ diff_basis(W.shape[1]).T
    f = features_a(y, s_theta, Ts, d_feat, 0.0, sign_mode, v_s)
    extra = []
    if use_sgn:
        extra.append(f["sgn"])
    if use_s:
        extra.append(f["s_theta"])
    if use_one:
        extra.append(np.ones(len(y)))
    R = np.column_stack([basis] + extra) if extra else basis
    return R, xraw_a(f), W


def rows_b(y, u, s_theta, Ts, n_k, n_a, n_pw, n_u, d_feat, sign_mode="tanh", v_s=1.0,
           use_sgn=True, use_s=True, use_one=True, nn_input="feat"):
    """Model B 회귀 행렬. 반환 dict(T, X, U, valid, n_w, idx_u)  (T 열 순서 = names_b)."""
    R, Xf, W = ref_part_b(y, s_theta, Ts, n_k, n_a, n_pw, d_feat, sign_mode, v_s, use_sgn, use_s, use_one)
    n_w = W.shape[1]
    U = lags_u(u, n_u)
    T = np.column_stack([R[:, :n_w], U, R[:, n_w:]])
    X = Xf if nn_input == "feat" else W
    valid = np.isfinite(T).all(1) & np.isfinite(X).all(1) & np.isfinite(np.asarray(u, float))
    return dict(T=T, X=X, U=U, valid=valid, n_w=n_w, idx_u=np.arange(n_w, n_w + n_u))
