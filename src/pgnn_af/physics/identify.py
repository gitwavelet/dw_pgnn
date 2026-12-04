"""물리 파라미터 θ*_phy 최소제곱 식별 (논문 식 (9), (10), (12); 계획서 2.6절)."""
from __future__ import annotations

import numpy as np


def ls_fit(T: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, dict]:
    T = np.asarray(T, float)
    u = np.asarray(u, float)
    theta, _, rank, sv = np.linalg.lstsq(T, u, rcond=None)
    r = u - T @ theta
    N, p = T.shape
    s2 = float(r @ r) / max(N - p, 1)
    cov = s2 * np.linalg.pinv(T.T @ T)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return theta, dict(mse=float(np.mean(r * r)), se=se, cond=float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
                       rank=int(rank), resid=r)


def ls_fit_fixed(T: np.ndarray, u: np.ndarray, fixed_idx, fixed_val) -> tuple[np.ndarray, dict]:
    """일부 파라미터를 고정하고 나머지만 최소제곱 (Model B 부분 재학습용)."""
    p = T.shape[1]
    fixed_idx = np.asarray(fixed_idx, int)
    free = np.setdiff1d(np.arange(p), fixed_idx)
    rhs = u - T[:, fixed_idx] @ np.asarray(fixed_val, float)
    th_f, info = ls_fit(T[:, free], rhs)
    theta = np.zeros(p)
    theta[free] = th_f
    theta[fixed_idx] = fixed_val
    r = u - T @ theta
    info = dict(info, mse=float(np.mean(r * r)), resid=r)
    return theta, info
