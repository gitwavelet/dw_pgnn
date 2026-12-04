"""Levenberg–Marquardt (논문: MATLAB lsqnonlin LM; 계획서 6.2절).

JᵀJ 를 청크 단위로 누적하므로 N 이 커도 메모리가 일정합니다. 1 epoch = 받아들여진 LM 스텝 1 회.
project(θ) 를 주면 매 스텝 뒤에 적용합니다 (Lemma 4.1 ISS 사영).
"""
from __future__ import annotations

import numpy as np

from ..loss.costs import Objective


def levenberg_marquardt(obj: Objective, th0, max_epochs: int = 100, val_fn=None, patience: int = 15,
                        project=None, mu0: float = 1e-3, tol: float = 1e-10, verbose: bool = False):
    th = np.array(th0, float)
    if project is not None:
        th = project(th)
    V = obj.cost(th)
    mu = mu0
    free = obj.free
    val = val_fn(th) if val_fn else V
    hist = [dict(epoch=0, V=V, val=val, mu=mu)]
    best_th, best_val, since = th.copy(), val, 0
    small = 0
    for ep in range(1, int(max_epochs) + 1):
        H, g = obj.gn_system(th)
        dH = np.diag(H).copy()
        dH = np.maximum(dH, 1e-9 * max(float(dH.max()), 1e-30))
        accepted = False
        Vn, tn = V, th
        for _ in range(25):
            A = H + mu * np.diag(dH)
            try:
                step = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(A, -g, rcond=None)[0]
            tn = th.copy()
            tn[free] += step
            if project is not None:
                tn = project(tn)
            Vn = obj.cost(tn)
            if np.isfinite(Vn) and Vn < V:
                accepted = True
                break
            mu *= 4.0
            if mu > 1e14:
                break
        if not accepted:
            break
        rel = (V - Vn) / max(abs(V), 1e-300)
        th, V = tn, Vn
        mu = max(mu / 3.0, 1e-12)
        val = val_fn(th) if val_fn else V
        hist.append(dict(epoch=ep, V=V, val=val, mu=mu))
        if verbose:
            print(f"    epoch {ep:4d}  V={V:.6g}  val={val:.6g}  mu={mu:.2g}")
        if val < best_val * (1 - 1e-7) or (val_fn is None and val <= best_val):
            best_th, best_val, since = th.copy(), val, 0
        else:
            since += 1
        if patience and since >= patience:
            break
        small = small + 1 if rel < tol else 0
        if small >= 3:
            break
    return best_th, hist
