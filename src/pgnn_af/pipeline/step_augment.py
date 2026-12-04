"""[4] Extrapolation 용 Z^E 설계 (계획서 4장, Algorithm 1)."""
from __future__ import annotations

import numpy as np

from ..augment.algorithm1 import design_ZE, nn_median_distance, normalize
from ..config import results_dir, save_json
from ..eval import plots
from ..physics.model_a import features_a, tphy_a, window_a, xraw_a
from ..reference.programs import operating_library
from .common import load_rows_a


def library_pool(cfg, phys, seed=0) -> dict:
    """운전 조건 라이브러리(Φ_ff) 의 회귀 점 — FF 와 같은 특징 함수를 r 에 적용."""
    lib = cfg["augment"]["library"]
    Ts = phys["Ts_ms"]
    refs = operating_library(cfg, Ts, lib["n_moves"], lib["n_sweeps"], lib["n_sines"], lib["seed"])
    ph = cfg["physics"]
    T, X, W = [], [], []
    for r, th in refs:
        s = np.sin(np.deg2rad(th))
        rp = np.concatenate([np.full(16, r[0]), r, np.full(16, r[-1])])
        f = features_a(rp, s, Ts, phys["d"], ph["lpf_a"], ph["sign_mode"], phys["v_s"])
        Wm = window_a(rp, s, phys["d"], ph["lpf_a"])
        ok = f["valid"] & np.isfinite(Wm).all(1)
        T.append(tphy_a(f, ph["extra_sgn_cos"])[ok])
        X.append(xraw_a(f)[ok])
        W.append(Wm[ok])
    pool = dict(T=np.concatenate(T), X=np.concatenate(X), W=np.concatenate(W))
    n = len(pool["X"])
    nmax = int(cfg["augment"]["pool_rows"])
    if n > nmax:
        idx = np.sort(np.random.default_rng(seed).choice(n, nmax, replace=False))
        pool = {k: v[idx] for k, v in pool.items()}
    return pool


def design(cfg, phys, X_N, pool, E_max=None) -> dict:
    """X_N: Z^N 특징 (pos, vel, acc, s_θ).  반환 Z^E dict(T, X, W, target, idx, eps, trace)."""
    th_star = np.asarray(phys["theta_star"], float)
    allF = np.vstack([pool["X"], X_N])
    lo, hi = allF.min(0), allF.max(0)
    FN = normalize(X_N, lo, hi)
    FC = normalize(pool["X"], lo, hi)
    dnn = nn_median_distance(FN)
    eps = (float(cfg["augment"]["eps_factor"]) * dnn) ** 2
    E_max = int(cfg["augment"]["E_max_frac"] * len(X_N)) if E_max is None else E_max
    sel, trace = design_ZE(FN, FC, E_max, eps)
    ZE = {k: v[sel] for k, v in pool.items()}
    ZE["target"] = ZE["T"] @ th_star                    # f_phy(θ*, φ^E)  (식 36)
    ZE.update(idx=sel, eps=np.array(eps), d_nn=np.array(dnn), trace=trace, lo=lo, hi=hi)
    return ZE


def run(cfg: dict, verbose: bool = True) -> dict:
    rows, phys = load_rows_a(cfg)
    out = results_dir(cfg, "augment")
    pool = library_pool(cfg, phys)
    X_N = rows["X"][~rows["is_val"]]
    ZE = design(cfg, phys, X_N, pool)
    np.savez(out / "ze.npz", **ZE)
    np.savez(out / "pool.npz", **pool)
    sub = np.random.default_rng(0).choice(len(pool["X"]), min(30000, len(pool["X"])), replace=False)
    plots.ze_scatter(out / "fig07_ZN_ZE.png", X_N, ZE["X"], pool["X"][sub])
    info = dict(n_pool=len(pool["X"]), n_ZN=len(X_N), n_ZE=len(ZE["target"]), eps=float(ZE["eps"]),
                d_nn=float(ZE["d_nn"]), final_maxmin=float(ZE["trace"][-1]) if len(ZE["trace"]) else None,
                pos_range_ZN=[float(X_N[:, 0].min()), float(X_N[:, 0].max())],
                pos_range_ZE=[float(ZE["X"][:, 0].min()), float(ZE["X"][:, 0].max())] if len(ZE["X"]) else None)
    save_json(out / "ze.json", info)
    print(f"[augment] 후보 {info['n_pool']} 개 중 Z^E {info['n_ZE']} 개 선택 (ε={info['eps']:.3g}, d_NN={info['d_nn']:.3g})")
    return info
