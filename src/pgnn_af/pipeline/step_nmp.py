"""[8] 논문 5.2절 재현: 비최소위상 회전-병진 질량에서 Model B / ISS 파이프라인 검증 (논문 Table 2 형식).

AF 시뮬레이터에서는 역모델이 불안정해지지 않을 수도 있으므로, 불안정 역모델(n_us = 1)이 확실한 논문 예제로
프리뷰 확장 → Schur → Lemma 4.1 제약 학습 → Theorem 4.1 인증까지 전 과정을 확인합니다.

NN 입력은 입력 변환 T(φ) (정의 3.1) 로 미지 성분(코깅 g(y))의 물리적 인자인 위치만 씁니다.
원시 창 전체를 넣으면 백색잡음이 만든 고주파 동특성을 학습해 한 스텝 오차는 줄어도 FF 성능은 나빠집니다.
"""
from __future__ import annotations

import numpy as np

from ..config import results_dir, save_json
from ..eval import plots
from ..ff.apply import FFModel
from ..loss.costs import Objective, data_block
from ..model.pgnn import PGNN
from ..physics.identify import ls_fit
from ..physics.model_b import rows_b
from ..sim_bridge import nmp_plant
from ..stability import iss, nmp
from ..train.hparams import lambda_phy_eq38
from ..train.trainer import TrainSpec, train
from .common import norm_stats


def _rows(runs, Ts_ms, n_a, n_pw, n_u):
    T, X, U, u = [], [], [], []
    for o in runs:
        rb = rows_b(o["y"], o["u"], 0.0, Ts_ms, 0, n_a, n_pw, n_u, 0, use_sgn=False, use_s=False, use_one=False,
                    nn_input="feat")
        ok = rb["valid"]
        T.append(rb["T"][ok])
        X.append(rb["X"][ok])
        U.append(rb["U"][ok])
        u.append(o["u"][ok])
    n_w = rb["n_w"]
    return dict(T=np.concatenate(T), X=np.concatenate(X), U=np.concatenate(U), u=np.concatenate(u), n_w=n_w,
                idx_u=np.arange(n_w, n_w + n_u))


def _meta(Ts_ms, n_a, n_pw, n_u, with_u, nn_cols=(0,)):
    return dict(Ts_ms=Ts_ms, n_k=0, n_a=n_a, n_pw=n_pw, n_u=n_u, d_feat=0, sign_mode="tanh", v_s=1.0,
                use_sgn=False, use_s=False, use_one=False, nn_input="feat", nn_cols=list(nn_cols), nn_with_u=with_u)


def run(cfg: dict, verbose: bool = True) -> dict:
    nd = cfg["nmp_demo"]
    out = results_dir(cfg, "nmp_demo")
    fs = float(nd["fs"])
    Ts_ms = 1000.0 / fs
    rng = np.random.default_rng(int(cfg["train"]["seed"]))
    r = nmp_plant.reference(fs)
    sd = float(np.sqrt(nd["noise_var"]))
    runs = [nmp_plant.run(r, fs, noise=rng.normal(0, sd, len(r))) for _ in range(int(nd["repeats"]))]
    n_a, n_u, n_pw = int(nd["n_a"]), int(nd["n_u"]), int(nd["n_pw"])
    nn_cols = list(nd.get("nn_cols", [0]))

    # ---- 학습 전 1: 프리뷰 없이 식별 → 불안정 고유값 확인 (논문: n_us = 1)
    R0 = _rows(runs, Ts_ms, n_a, 0, n_u)
    th0, _ = ls_fit(R0["T"], R0["u"])
    eig0 = nmp.eigs(th0[R0["idx_u"]])
    nus = nmp.n_unstable(th0[R0["idx_u"]], 0.99)
    print(f"[nmp] 프리뷰 없음: |eig A| = {np.round(np.abs(eig0), 4)}  → n_us = {nus}")
    ff0 = FFModel("lin", "B", PGNN(len(th0), 1, 0), th0, meta=_meta(Ts_ms, n_a, 0, n_u, False))
    u0 = ff0.u_ff(r, 0.0)
    print(f"[nmp] 불안정 역모델 FF: max|u_ff| = {np.max(np.abs(u0)):.3g}  (발산)")

    # ---- 학습 전 2: 프리뷰 확장 (과거 입력 n_us 개 줄이고 n_pw 늘림, 식 51)
    n_u2 = max(n_u - nus, 0)
    R = _rows(runs, Ts_ms, n_a, n_pw, n_u2)
    th, info = ls_fit(R["T"], R["u"])
    cert_lin = iss.certificate(th[R["idx_u"]])
    b_star = cert_lin.get("bound", np.inf)
    print(f"[nmp] 프리뷰 n_pw={n_pw}, n_u={n_u2}: ρ(Ã)={cert_lin['rho']:.4f}, Schur={cert_lin['schur']}, b*={b_star:.4g}")

    p_phy = len(th)
    idx_u = R["idx_u"]
    free = np.setdiff1d(np.arange(p_phy), idx_u)
    floor = 0.01 * np.std(R["u"]) / np.maximum(np.sqrt(np.mean(R["T"] ** 2, 0)), 1e-12)
    is_val = np.random.default_rng(1).random(len(R["u"])) < 0.3
    tr = ~is_val
    lin = FFModel("lin_b", "B", PGNN(p_phy, 1, 0), th, meta=_meta(Ts_ms, n_a, n_pw, n_u2, False))
    models = {"lin_b": lin}
    certs = {"lin_b": cert_lin}
    for with_u in (False, True):
        name = "pgnn_b_u" if with_u else "pgnn_b"
        Xc = R["X"][:, nn_cols]
        X = np.column_stack([Xc, R["U"]]) if with_u else Xc
        mu, sg = norm_stats(X)
        x_zero = (np.zeros(X.shape[1]) - mu) / sg                       # Assumption 4.1
        model = PGNN(p_phy, X.shape[1], int(nd["n_hidden"]), x_zero=x_zero)
        lam = np.zeros(model.p)                                          # Λ_NN = 0 (논문 5.2)
        lam[model.idx_phy[free]] = lambda_phy_eq38(th[free], info["mse"], 1.0, info["se"][free], floor[free])
        theta_bar = np.zeros(model.p)
        theta_bar[model.sl_phy] = th
        fixed = np.zeros(model.p, bool)
        fixed[model.idx_phy[idx_u]] = True                               # θ_uff 고정 (Lemma 4.1)
        Xn = (X - mu) / sg
        obj = Objective(model, [data_block("data", R["T"][tr], Xn[tr], R["u"][tr])], lam, theta_bar, fixed)
        val = data_block("val", R["T"][is_val], Xn[is_val], R["u"][is_val])
        u_cols = np.arange(Xc.shape[1], X.shape[1])
        proj = iss.make_projector(model, u_cols, sg[u_cols], b_star, cfg["model_b"]["iss_margin"]) if with_u else None
        res = train(model, obj, val, TrainSpec(nd["restarts"], nd["max_epochs"], 20, 0), theta_phy0=th, project=proj,
                    label=f"nmp {name}")
        K_u = model.lipschitz_K(res.theta, sg)[u_cols]
        certs[name] = iss.certificate(res.theta[model.idx_phy][idx_u], K_u)
        models[name] = FFModel(name, "B", model, res.theta, mu, sg, _meta(Ts_ms, n_a, n_pw, n_u2, with_u, nn_cols))
        c = certs[name]
        print(f"[nmp] {name}: ISS={c.get('iss')}  K_uᵀK_u={c.get('KtK', 0):.3g} < b*={c.get('bound', 0):.3g}")

    # ---- 폐루프 비교 (잡음 없음)
    table, errs = {}, {}
    for name, ff in [("no_ff", None)] + list(models.items()):
        u = None if ff is None else ff.u_ff(r, 0.0)
        o = nmp_plant.run(r, fs, u_ff=u)
        table[name] = dict(MSE=float(np.mean(o["e"] ** 2)), MAE=float(np.mean(np.abs(o["e"]))),
                           max_abs_u_ff=0.0 if u is None else float(np.max(np.abs(u))))
        errs[name] = o["e"]
        print(f"[nmp] {name:9s} MSE = {table[name]['MSE']:.3e} m²")
    plots.errors_only(out / "fig15_nmp.png", np.arange(len(r)) / fs, r, errs,
                      "비최소위상 회전-병진 질량: 추종 오차 [m] (논문 Fig. 15)")
    res_d = dict(n_us=nus, eig_initial=np.abs(eig0), unstable_ff_max=float(np.max(np.abs(u0))), n_pw=n_pw, n_u=n_u2,
                 nn_cols=nn_cols, certificates=certs, closed_loop=table,
                 paper_table2=dict(no_ff=4.50e-5, lin_pw=1.59e-7, pgnn_pw=4.74e-9))
    save_json(out / "nmp_demo.json", res_d)
    return res_d
