"""[3] 하이퍼파라미터 (계획서 8장): n₁ 스윕 → Λ_phy (식 38) → L-curve λ (PGNN, NN 각각)."""
from __future__ import annotations

import numpy as np

from ..config import results_dir, save_json
from ..eval import plots
from ..model.init import optimal_theta_L
from ..train.hparams import lambda_phy_eq38, lcurve, select_n1
from ..train.lm import levenberg_marquardt
from ..train.trainer import TrainSpec
from .common import load_rows_a, make_problem


def subset_masks(rows, n_train: int, seed: int):
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(~rows["is_val"])
    va = np.flatnonzero(rows["is_val"])
    tr = rng.choice(tr, min(n_train, len(tr)), replace=False)
    va = rng.choice(va, min(int(0.43 * n_train) + 1, len(va)), replace=False)
    mt = np.zeros(len(rows["u"]), bool)
    mv = np.zeros(len(rows["u"]), bool)
    mt[tr] = True
    mv[va] = True
    return mt, mv


def physical_floor(rows, theta_star) -> np.ndarray:
    """|θ*_j| ≈ 0 대비 하한: 그 열이 u 표준편차의 1 % 를 만드는 파라미터 크기."""
    tr = ~rows["is_val"]
    T = rows["T"][tr]
    su = float(np.std(rows["u"][tr]))
    rms = np.sqrt(np.mean(T * T, axis=0))
    return 0.01 * su / np.maximum(rms, 1e-12)


def run(cfg: dict, verbose: bool = True) -> dict:
    rows, phys = load_rows_a(cfg)
    hp = cfg["hparams"]
    out = results_dir(cfg, "hparams")
    seed = int(cfg["train"]["seed"])
    th_star = np.asarray(phys["theta_star"], float)
    mt, mv = subset_masks(rows, int(hp["lcurve"]["rows"]), seed)

    # ---- n₁ (정규화 없이, 식 10)
    spec = TrainSpec(restarts=hp["n1_restarts"], max_epochs=hp["n1_epochs"], patience=10, seed=seed)

    def mk(kind):
        def f(n1):
            P = make_problem(kind, rows, phys, n1, mask_train=mt, mask_val=mv,
                             nn_input=None if kind == "pgnn" else cfg["nn"]["baseline_input"])
            return P.model, P.obj, P.val, P.theta_phy0
        return f

    n1_p, tab_p = select_n1(mk("pgnn"), hp["n1_grid"], spec, hp["n1_rel_tol"], "n1 PGNN")
    n1_n, tab_n = select_n1(mk("nn"), hp["n1_grid"], spec, hp["n1_rel_tol"], "n1 NN")
    print(f"[hparams] n1: PGNN={n1_p}, NN={n1_n}")

    # ---- Λ_phy (식 38)
    lam_phy = lambda_phy_eq38(th_star, phys["V_star"], hp["eps_phy"], phys["se"], physical_floor(rows, th_star))
    print("[hparams] Λ_phy =", np.array2string(lam_phy, precision=4))

    # ---- L-curve
    lc = hp["lcurve"]
    grid = np.logspace(np.log10(lc["lam_min"]), np.log10(lc["lam_max"]), int(lc["n"]))
    res = {}
    for kind, n1 in (("pgnn", n1_p), ("nn", n1_n)):
        nn_in = None if kind == "pgnn" else cfg["nn"]["baseline_input"]

        def make_obj(lam, kind=kind, n1=n1, nn_in=nn_in):
            return make_problem(kind, rows, phys, n1, lam_nn=lam, lam_phy=lam_phy if kind == "pgnn" else None,
                                mask_train=mt, mask_val=mv, nn_input=nn_in).obj

        P0 = make_problem(kind, rows, phys, n1, lam_nn=grid[0], lam_phy=lam_phy if kind == "pgnn" else None,
                          mask_train=mt, mask_val=mv, nn_input=nn_in)
        rng = np.random.default_rng(seed)
        th0 = P0.model.init_random(rng)
        if P0.model.n_phy:
            th0[P0.model.sl_phy] = th_star
        th0, _ = optimal_theta_L(P0.model, th0, P0.obj)
        th0, _ = levenberg_marquardt(P0.obj, th0, 2 * int(lc["epochs"]), None, 0)
        model = P0.model

        def unit_reg(th, model=model, kind=kind):
            v = float(th[model.idx_NN] @ th[model.idx_NN])
            if kind == "pgnn":
                d = lam_phy * (th[model.sl_phy] - th_star)
                v += float(d @ d)
            return v

        best, table, _ = lcurve(model, make_obj, P0.val, grid, int(lc["epochs"]), th0, unit_reg)
        res[kind] = dict(lam=best, table=table)
        plots.lcurve(out / f"fig06_lcurve_{kind}.png", table, best, f"L-curve ({kind.upper()}, 논문 Fig. 6)")
        print(f"[hparams] L-curve {kind}: λ* = {best:.3g}")
    result = dict(n1_pgnn=n1_p, n1_nn=n1_n, n1_table_pgnn=tab_p, n1_table_nn=tab_n, lam_phy=lam_phy,
                  lam_pgnn=res["pgnn"]["lam"], lam_nn=res["nn"]["lam"], lcurve_pgnn=res["pgnn"]["table"],
                  lcurve_nn=res["nn"]["table"])
    save_json(out / "hparams.json", result)
    return result
