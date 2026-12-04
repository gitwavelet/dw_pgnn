"""최적 초기화 (논문 식 (26)~(29), Prop. 3.2, Remark 3.3; 계획서 6.1절).

θ_NL (은닉층) 이 주어지면 û 는 θ_L = [W₂, B₂, θ_phy] 에 선형이므로, 비용 (18)/(35) 를 θ_L 에 대해
정규화된 최소제곱으로 정확히 최소화합니다. 고정 파라미터(예: Model B 의 θ_uff)는 우변으로 옮깁니다.
"""
from __future__ import annotations

import numpy as np

from ..loss.costs import Objective


def _phi_L(model, th, T, X) -> np.ndarray:
    cols = []
    if model.n_h:
        cols.append(model.hidden(th, X))
    if model.out_bias:
        n = len(X) if X is not None else len(T)
        cols.append(np.ones((n, 1)))
    if model.n_phy:
        cols.append(T)
    return np.column_stack(cols) if cols else np.zeros((0, 0))


def optimal_theta_L(model, th, obj: Objective):
    """반환 (θ, cond).  식 (28): θ_L = M⁻¹(Σ w Φᵀ t + Λ_L² θ̄_L),  M = Σ w ΦᵀΦ + Λ_L²  (식 29).

    같은 최소제곱 문제를 정규방정식 대신 쌓은 행렬 [√w Φ; Λ_L] 에 SVD(lstsq) 로 풉니다 — 조건수를 제곱하지 않으므로
    회귀 열 크기가 수십 자릿수 차이 나도 (예: m 단위 고차 차분) Prop. 3.2 (물리 모델보다 나빠지지 않음) 가 지켜집니다.
    cond 는 열 정규화한 [√w Φ; Λ_L] 의 조건수 (= √cond(M) 의 척도, 지속 여기 진단용).
    """
    L = model.idx_L
    if len(L) == 0:
        return th.copy(), np.nan
    fixL = obj.fixed[L]
    free_c = np.where(~fixL)[0]
    fix_c = np.where(fixL)[0]
    A_rows, b_rows = [], []
    for b in obj.blocks:
        sw = np.sqrt(b.weight)
        for T, X, t in obj._chunks(b):
            Phi = _phi_L(model, th, T, X)
            tt = t - (Phi[:, fix_c] @ th[L[fix_c]] if len(fix_c) else 0.0)
            A_rows.append(sw * Phi[:, free_c])
            b_rows.append(sw * tt)
    lam = obj.lam[L[free_c]]
    nz = lam > 0
    if nz.any():
        A_rows.append(np.diag(lam)[nz])
        b_rows.append((lam * obj.theta_bar[L[free_c]])[nz])
    A = np.vstack(A_rows)
    rhs = np.concatenate(b_rows)
    sc = np.linalg.norm(A, axis=0)
    sc[sc <= 0] = 1.0
    z, _, _, sv = np.linalg.lstsq(A / sc, rhs, rcond=None)
    out = th.copy()
    out[L[free_c]] = z / sc
    cond = float(sv[0] / sv[-1]) if len(sv) and sv[-1] > 0 else np.inf
    return out, cond
