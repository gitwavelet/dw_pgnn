"""하이퍼파라미터 결정 (계획서 8장): n₁ 스윕, 식 (38) Λ_phy, L-curve λ."""
from __future__ import annotations

import numpy as np

from ..loss.costs import mse
from ..model.init import optimal_theta_L
from .lm import levenberg_marquardt
from .trainer import TrainSpec, train


def lambda_phy_eq38(theta_star, V_star: float, eps: float = 1.0, se=None, floor=None) -> np.ndarray:
    """식 (38): Λ_phy = (V*_MSE / (ε n_phy))^{1/2} · diag(θ*)⁻¹.

    안전장치: |θ*_j| 가 0 에 가까우면 분모를 max(|θ*_j|, 3·SE_j, floor_j) 로 바꿈.
    """
    th = np.abs(np.asarray(theta_star, float))
    den = th.copy()
    if se is not None:
        den = np.maximum(den, 3.0 * np.asarray(se, float))
    if floor is not None:
        den = np.maximum(den, np.asarray(floor, float))
    den = np.maximum(den, 1e-12)
    return np.sqrt(V_star / (eps * len(th))) / den


def select_n1(make_problem, grid, spec: TrainSpec, rel_tol: float = 0.05, label: str = ""):
    """논문 5장: 정규화 없이 (식 10) n₁ 을 늘리며 학습, 검증 비용 감소가 rel_tol 미만이 되면 멈춤."""
    table = []
    for n1 in grid:
        model, obj, vb, th0 = make_problem(n1)
        res = train(model, obj, vb, spec, theta_phy0=th0, label=f"{label} n1={n1}")
        table.append(dict(n1=int(n1), val_mse=res.val_mse))
    vals = [t["val_mse"] for t in table]
    best = table[-1]["n1"]
    for i in range(len(vals) - 1):
        if (vals[i] - vals[i + 1]) / max(vals[i], 1e-300) < rel_tol:
            best = table[i]["n1"]
            break
    return best, table


def corner_index(V_mse, V_reg) -> int:
    """L-curve 모서리: (log V_MSE, log V_reg) 를 [0,1] 로 정규화했을 때 원점에 가장 가까운 점."""
    x = np.log10(np.maximum(np.asarray(V_mse, float), 1e-300))
    y = np.log10(np.maximum(np.asarray(V_reg, float), 1e-300))
    xn = (x - x.min()) / max(np.ptp(x), 1e-12)
    yn = (y - y.min()) / max(np.ptp(y), 1e-12)
    return int(np.argmin(xn * xn + yn * yn))


def lcurve(model, make_obj, val_blk, lam_grid, epochs: int, theta_start, unit_reg, data_name: str = "data"):
    """L-curve (Hansen & O'Leary): λ 를 작은 값부터 warm start 로 학습. 반환 (best_lam, table, theta_by_lam)."""
    th = np.array(theta_start, float)
    rows, thetas = [], []
    for lam in sorted(lam_grid):
        obj = make_obj(lam)
        th, _ = levenberg_marquardt(obj, th, epochs, None, 0)
        th, _ = optimal_theta_L(model, th, obj)
        blk = [b for b in obj.blocks if b.name == data_name][0]
        rows.append(dict(lam=float(lam), V_MSE=mse(model, th, blk), V_reg_unit=float(unit_reg(th)),
                         val_mse=mse(model, th, val_blk) if val_blk is not None else np.nan))
        thetas.append(th.copy())
    i = corner_index([r["V_MSE"] for r in rows], [r["V_reg_unit"] for r in rows])
    return rows[i]["lam"], rows, thetas
