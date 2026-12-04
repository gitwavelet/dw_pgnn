"""[5] 모델 학습 (계획서 5, 6장): γ 스캔 → NN, PINN, PGNN(MSE only), PGNN γ=0, PGNN γ*."""
from __future__ import annotations

import numpy as np

from ..config import load_json, results_dir, save_json
from ..eval import plots
from ..ff.apply import FFModel
from ..loss.costs import mse
from ..reference.programs import test_suite
from ..train.trainer import TrainSpec, train
from .common import load_rows_a, make_problem, meta_a
from .step_augment import design


def _load_npz(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


def gamma_scan(cfg, rows, phys, hp, pool, seed):
    """의사 외삽 시험 (계획서 8장, 제안): 안쪽 영역으로 학습 → 바깥 링 오차 최소 γ (안쪽 악화 ≤ max_degrade)."""
    gs = cfg["hparams"]["gamma_scan"]
    rng = np.random.default_rng(seed)
    pos = rows["X"][:, 0]
    tr = ~rows["is_val"]
    pmax = np.max(np.abs(pos[tr]))
    inner = np.abs(pos) <= gs["inner_frac"] * pmax
    mt = tr & inner
    idx = np.flatnonzero(mt)
    if len(idx) > gs["rows"]:
        keep = rng.choice(idx, int(gs["rows"]), replace=False)
        mt = np.zeros_like(mt)
        mt[keep] = True
    mv = rows["is_val"] & inner
    mo = ~inner
    ZE_in = design(cfg, phys, rows["X"][mt], pool)
    table = []
    for g in gs["grid"]:
        P = make_problem("pgnn", rows, phys, hp["n1_pgnn"], hp["lam_pgnn"], np.asarray(hp["lam_phy"]), float(g),
                         ZE_in, mask_train=mt, mask_val=mv)
        res = train(P.model, P.obj, P.val, TrainSpec(gs["restarts"], gs["epochs"], 10, seed), P.theta_phy0)
        Xo = (rows["X"][mo] - P.mu) / P.sigma
        r_o = rows["u"][mo] - P.model.predict(res.theta, rows["T"][mo], Xo)
        table.append(dict(gamma=float(g), inner_val_mse=res.val_mse, outer_mse=float(np.mean(r_o ** 2))))
        print(f"[train] γ 스캔 γ={g:<6g} 안쪽 검증 MSE={res.val_mse:.3f}  바깥 링 MSE={table[-1]['outer_mse']:.3f}")
    base = [t for t in table if t["gamma"] == 0.0]
    lim = (base[0]["inner_val_mse"] if base else min(t["inner_val_mse"] for t in table)) * (1 + gs["max_degrade"])
    ok = [t for t in table if t["inner_val_mse"] <= lim and t["gamma"] > 0] or [t for t in table if t["gamma"] > 0]
    best = min(ok, key=lambda t: t["outer_mse"]) if ok else dict(gamma=cfg["hparams"]["gamma"])
    return float(best["gamma"]), table, dict(n_inner=int(mt.sum()), n_outer=int(mo.sum()), n_ZE=len(ZE_in["target"]))


def run(cfg: dict, verbose: bool = True) -> dict:
    rows, phys = load_rows_a(cfg)
    hp = load_json(results_dir(cfg, "hparams") / "hparams.json")
    ZE = _load_npz(results_dir(cfg, "augment") / "ze.npz")
    pool = _load_npz(results_dir(cfg, "augment") / "pool.npz")
    out = results_dir(cfg, "models")
    tc = cfg["train"]
    seed = int(tc["seed"])
    spec = TrainSpec(tc["restarts"], tc["max_epochs"], tc["patience"], seed)
    lam_phy = np.asarray(hp["lam_phy"], float)
    th_star = np.asarray(phys["theta_star"], float)

    if cfg["hparams"]["gamma_scan"]["enable"]:
        gamma, gtab, ginfo = gamma_scan(cfg, rows, phys, hp, pool, seed)
    else:
        gamma, gtab, ginfo = float(cfg["hparams"]["gamma"]), [], {}
    print(f"[train] γ* = {gamma}")

    summary, hists = {}, {}

    def fit(name, kind, n1, lam, g, lam_phy_=None, c=0.0, nn_input=None, spec_=spec):
        P = make_problem(kind, rows, phys, n1, lam, lam_phy_, g, ZE, c, nn_input)
        res = train(P.model, P.obj, P.val, spec_, theta_phy0=P.theta_phy0, label=name)
        ff = FFModel(name, "A", P.model, res.theta, P.mu, P.sigma, meta_a(cfg, phys, P.nn_input))
        ff.save(out / f"ff_{name}.npz")
        s = dict(kind=kind, n1=n1, lam_nn=lam, gamma=g, c_pinn=c, val_mse=res.val_mse,
                 train_mse=mse(P.model, res.theta, P.obj.blocks[0]), parts=P.obj.parts(res.theta),
                 restarts=res.restarts, n_params=P.model.p)
        if kind == "pgnn":
            tp = res.theta[P.model.sl_phy]
            s["theta_phy"] = tp
            s["theta_phy_rel_dev"] = np.abs(tp - th_star) / np.maximum(np.abs(th_star), 1e-12)
        summary[name] = s
        hists[name] = res.histories
        print(f"[train] {name:9s} 검증 MSE={res.val_mse:.3f} DAC²  (물리 모델 {phys['V_star_val']:.3f})")
        return ff

    hpn = cfg["nn"]["baseline_input"]
    fit("nn", "nn", hp["n1_nn"], hp["lam_nn"], 0.0, nn_input=hpn)
    fit("pinn", "pinn", hp["n1_nn"], hp["lam_nn"], gamma, c=cfg["pinn"]["c"], nn_input=hpn)
    spec_mse = TrainSpec(max(1, tc["restarts"] // 3), tc["max_epochs"], tc["patience"], seed)
    fit("pgnn_mse", "pgnn", hp["n1_pgnn"], 0.0, 0.0, None, spec_=spec_mse)
    fit("pgnn_g0", "pgnn", hp["n1_pgnn"], hp["lam_pgnn"], 0.0, lam_phy)
    fit("pgnn", "pgnn", hp["n1_pgnn"], hp["lam_pgnn"], gamma, lam_phy)

    plots.training_curves(out / "fig05_training.png", {"nn": hists["nn"], "pgnn_g0": hists["pgnn_g0"]},
                          phys["V_star"])
    base = [t for t in test_suite(cfg, phys["Ts_ms"]) if t["name"] == "base"][0]
    tt = np.arange(len(base["r"])) * phys["Ts_ms"]
    parts = {n: FFModel.load(out / f"ff_{n}.npz").parts(base["r"], base["theta_deg"]) for n in ("pgnn_mse", "pgnn_g0")}
    plots.decomposition(out / "fig04_decomposition.png", tt, base["r"], parts)
    res = dict(gamma=gamma, gamma_scan=gtab, gamma_scan_info=ginfo, models=summary,
               V_phys_val=phys["V_star_val"])
    save_json(out / "train.json", res)
    save_json(out / "histories.json", hists)
    return res
