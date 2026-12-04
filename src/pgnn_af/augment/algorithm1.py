"""Algorithm 1 (논문 3.3절): 데이터가 없는 운전 조건에서 Z^E 를 탐욕적 최원점 샘플링으로 고름.

목적함수 (식 37): C(ζ) = min_{φ ∈ Z^N ∪ Z^E} ‖φ − ζ‖².  거리는 운전 조건 범위로 [0,1] 정규화한 특징 공간에서 계산.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def normalize(F, lo, hi):
    return (np.asarray(F, float) - lo) / np.maximum(hi - lo, 1e-12)


def nn_median_distance(F: np.ndarray, n_max: int = 20000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    if len(F) > n_max:
        F = F[rng.choice(len(F), n_max, replace=False)]
    d, _ = cKDTree(F).query(F, k=2)
    return float(np.median(d[:, 1]))


def design_ZE(F_N: np.ndarray, F_cand: np.ndarray, E_max: int, eps: float):
    """반환 (선택된 후보 인덱스, 반복마다 max-min 거리²).  F_* 는 정규화된 특징."""
    d2 = cKDTree(F_N).query(F_cand)[0] ** 2
    sel, trace = [], []
    while len(sel) < E_max:
        j = int(np.argmax(d2))
        trace.append(float(d2[j]))
        if d2[j] <= eps:
            break
        sel.append(j)
        diff = F_cand - F_cand[j]
        np.minimum(d2, np.einsum("ij,ij->i", diff, diff), out=d2)
    return np.asarray(sel, int), np.asarray(trace)
