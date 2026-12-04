"""학습 루프 (계획서 6.3절): 무작위 재시작 + 최적 초기화 + LM + early stopping + 식 (25) + 최종 θ_L 갱신."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..loss.costs import Block, Objective, mse
from ..model.init import optimal_theta_L
from .lm import levenberg_marquardt


@dataclass
class TrainSpec:
    restarts: int = 10
    max_epochs: int = 150
    patience: int = 15
    seed: int = 0
    verbose: bool = False


@dataclass
class TrainResult:
    theta: np.ndarray
    val_mse: float
    train_cost: float
    histories: list = field(default_factory=list)
    restarts: list = field(default_factory=list)


def train(model, obj: Objective, val_blk: Block | None, spec: TrainSpec, theta_phy0=None, project=None,
          label: str = "") -> TrainResult:
    rng = np.random.default_rng(spec.seed)
    vfn = (lambda t: mse(model, t, val_blk)) if val_blk is not None else None
    best = None
    hists, infos = [], []
    for rs in range(int(spec.restarts)):
        th = model.init_random(rng)
        if model.n_phy and theta_phy0 is not None:
            th[model.sl_phy] = theta_phy0
        th[obj.fixed] = obj.theta_bar[obj.fixed]
        if project is not None:
            th = project(th)
        th, condM = optimal_theta_L(model, th, obj)               # 식 (28)
        if project is not None:
            th = project(th)
        # Prop. 3.2 확인용: 같은 θ_NL 에서 θ_L = θ̄_L (물리 모델과 같은 출력)
        th_bar = th.copy()
        th_bar[model.idx_L] = obj.theta_bar[model.idx_L]
        V_init, V_bar = obj.cost(th), obj.cost(th_bar)
        if model.n_h:
            th_fit, hist = levenberg_marquardt(obj, th, spec.max_epochs, vfn, spec.patience, project,
                                               verbose=spec.verbose)
        else:
            th_fit, hist = th, [dict(epoch=0, V=V_init, val=vfn(th) if vfn else V_init, mu=0.0)]
        th_ref, _ = optimal_theta_L(model, th_fit, obj)            # 학습 후 θ_L 갱신
        if project is not None:
            th_ref = project(th_ref)
        if vfn is None or vfn(th_ref) <= vfn(th_fit):
            th_fit = th_ref
        vm = vfn(th_fit) if vfn else obj.cost(th_fit)
        info = dict(restart=rs, cond_M=condM, V_init=V_init, V_phys_same_NL=V_bar, val_mse=vm,
                    train_cost=obj.cost(th_fit), epochs=len(hist) - 1)
        infos.append(info)
        hists.append(hist)
        if spec.verbose or label:
            print(f"  [{label}] restart {rs}: epochs={info['epochs']:3d}  V_init={V_init:.4g} "
                  f"(≤ V_phys {V_bar:.4g})  val_mse={vm:.4g}")
        if best is None or vm < best[0]:
            best = (vm, th_fit.copy())
    return TrainResult(theta=best[1], val_mse=best[0], train_cost=obj.cost(best[1]), histories=hists,
                       restarts=infos)
