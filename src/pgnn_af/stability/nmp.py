"""비최소위상(NMP) 처리 (논문 4장 끝; 계획서 7.2절): 불안정 고유값 개수, 안정 인수 분리."""
from __future__ import annotations

import numpy as np

from .iss import companion


def eigs(theta_u) -> np.ndarray:
    th = np.asarray(theta_u, float).ravel()
    return np.linalg.eigvals(companion(th)) if len(th) else np.zeros(0)


def n_unstable(theta_u, rho_tol: float = 0.99) -> int:
    return int(np.sum(np.abs(eigs(theta_u)) >= rho_tol))


def stable_factor(theta_u, rho_tol: float = 0.99) -> np.ndarray:
    """특성다항식 λⁿ − θ₁λⁿ⁻¹ − … − θₙ 에서 |λ| < rho_tol 인 근만 남긴 다항식의 θ (부분 재학습용)."""
    r = eigs(theta_u)
    keep = r[np.abs(r) < rho_tol]
    if len(keep) == 0:
        return np.zeros(0)
    a = np.real(np.poly(keep))          # [1, a1, …, am]  → λ^m + a1 λ^{m−1} + …
    return -a[1:]
