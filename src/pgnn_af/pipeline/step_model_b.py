"""[7] Model B + ISS (계획서 2.5, 7장).

u = 서보 필터 앞 신호(u_pre) 로 ARX 역모델을 식별하고, 논문 4장 절차로 ISS 를 보장합니다.
  학습 전: θ* (LS) → A(θ_u) Schur 검사 → (NMP 면) 프리뷰 확장 / 부분 재학습 → P, Q, β*, b*
  학습 중: θ_u 고정 (Lemma 4.1), NN 이 과거 u 를 쓰면 ‖K_u‖² ≤ margin·b* 사영
  학습 후: Theorem 4.1 인증서, 출력 bound (C.5, ℓ1), 유한 입력 시뮬레이션, 폐루프 비교 (논문 Table 2 형식)
"""
from __future__ import annotations

import numpy as np

from ..augment.algorithm1 import design_ZE, nn_median_distance, normalize
from ..config import load_json, results_dir, save_json
from ..data.generate import load_dataset
from ..data.preprocess import _dilate, segment_signals, subsample_split
from ..eval import plots
from ..eval.metrics import tracking
from ..ff.apply import FFModel, no_ff
from ..loss.costs import Block, Objective, data_block, mse
from ..model.pgnn import PGNN
from ..physics.identify import ls_fit, ls_fit_fixed
from ..physics.model_b import names_b, rows_b
from ..reference.programs import operating_library, test_suite
from ..sim_bridge.servo_bridge import ServoSim
from ..stability import iss, nmp
from ..train.hparams import lambda_phy_eq38
from ..train.trainer import TrainSpec, train
from .common import norm_stats


def build_rows(ds, cfg, phys, n_pw, n_u):
    mb, ph, pp = cfg["model_b"], cfg["physics"], cfg["preprocess"]
    Ts = phys["Ts_ms"]
    d = int(phys["d"])
    n_k, n_a = d + 2, int(mb["n_a"])
    rad = max(n_a, n_k + n_pw + 1, n_u) + 3
    acc = {k: [] for k in ("T", "X", "u", "seg", "dither")}
    # 사전필터를 쓰면 매끄러운 u 를 과거 u 만으로 거의 완벽히 예측해 버림 (lagged-dependent-variable 문제)
    # → Model B 는 기본으로 필터 없이, dither 구간만 사용 (논문 5.2 의 백색잡음 입력과 같은 원리)
    for sg in segment_signals(ds, cfg, float(mb.get("prefilter_hz", 0.0)), mb["u_signal"]):
        if mb.get("dither_only", True) and not sg["dither"][0]:
            continue
        rb = rows_b(sg["y"], sg["u"], sg["s"], Ts, n_k, n_a, n_pw, n_u, d, ph["sign_mode"], phys["v_s"])
        ok = rb["valid"] & ~_dilate(sg["ex"], rad)
        ok[:40] = False
        acc["T"].append(rb["T"][ok])
        acc["X"].append(rb["X"][ok])
        acc["u"].append(sg["u"][ok])
        acc["seg"].append(sg["seg"][ok])
        acc["dither"].append(sg["dither"][ok])
        n_w = rb["n_w"]
    rows = {k: np.concatenate(v) for k, v in acc.items()}
    sub = subsample_split(rows, pp["stride"], pp["rows"], pp["val_frac"], int(cfg["train"]["seed"]))
    sub["n_w"] = n_w
    sub["idx_u"] = np.arange(n_w, n_w + n_u)
    sub["names"] = names_b(n_w, n_u)
    return sub


def fit_servo_filter(ds) -> tuple[float, float]:
    """서보 필터(1차) u_plant(k) = b·u_pre(k) + a·u_plant(k−1) 를 로그에서 LS 추정 (펌웨어 계수를 알면 그 값을 써도 됨)."""
    up, ud = np.asarray(ds["u_pre"], float), np.asarray(ds["u_plant"], float)
    ok = (np.abs(ud[1:]) < 0.97 * float(ds["dac_limit"])) & (np.diff(ds["seg_id"]) == 0)
    A = np.column_stack([up[1:], ud[:-1]])[ok]
    b, a = np.linalg.lstsq(A, ud[1:][ok], rcond=None)[0]
    return float(b), float(a)


class FinvFF:
    """계획서 1.2절 대안: Model A (DAC 영역) PGNN 출력에 알려진 서보 필터의 역 F⁻¹ (FIR, 안정) 을 붙여 필터 앞에 주입."""

    kind = "Finv"

    def __init__(self, ffA: FFModel, b: float, a: float):
        self.ffA, self.b, self.a = ffA, b, a
        self.name = "pgnn_Finv"

    def u_ff(self, r, theta_deg):
        uA = self.ffA.u_ff(r, theta_deg)
        prev = np.concatenate([[uA[0]], uA[:-1]])
        return (uA - self.a * prev) / self.b


def meta_b(cfg, phys, n_pw, n_u, nn_with_u):
    return dict(Ts_ms=phys["Ts_ms"], n_k=int(phys["d"]) + 2, n_a=int(cfg["model_b"]["n_a"]), n_pw=int(n_pw),
                n_u=int(n_u), d_feat=int(phys["d"]), sign_mode=cfg["physics"]["sign_mode"], v_s=phys["v_s"],
                use_sgn=True, use_s=True, use_one=True, nn_input="feat", nn_with_u=bool(nn_with_u))


def identify_structure(ds, cfg, phys):
    """θ* 식별과 NMP 처리 (계획서 7.2 단계 1~3)."""
    mb = cfg["model_b"]
    n_u = int(mb["n_u"])
    rho_max = float(mb["rho_max"])
    log = []
    rows = build_rows(ds, cfg, phys, 0, n_u)
    tr = ~rows["is_val"]
    th, info = ls_fit(rows["T"][tr], rows["u"][tr])
    th_u = th[rows["idx_u"]]
    nus = nmp.n_unstable(th_u, rho_max)
    rho = iss.spectral_radius(iss.companion(th_u))
    log.append(dict(stage="initial", n_pw=0, n_u=n_u, rho=rho, n_us=nus, mse=info["mse"],
                    eig=np.abs(nmp.eigs(th_u))))
    print(f"[model_b] 초기 식별: n_u={n_u}, ρ(A)={rho:.4f}, 불안정 고유값 {nus} 개, V_MSE={info['mse']:.3f}")
    fixed_u = None
    if nus > 0 and mb["nmp_method"] == "preview":
        n_u_eff = max(n_u - nus, 0)
        cands = []
        for n_pw in mb["n_pw_scan"]:
            r2 = build_rows(ds, cfg, phys, int(n_pw), n_u_eff)
            t2 = ~r2["is_val"]
            th2, i2 = ls_fit(r2["T"][t2], r2["u"][t2])
            rho2 = iss.spectral_radius(iss.companion(th2[r2["idx_u"]]))
            vm = float(np.mean((r2["u"][~t2] - r2["T"][~t2] @ th2) ** 2))
            log.append(dict(stage="preview", n_pw=int(n_pw), n_u=n_u_eff, rho=rho2, mse=i2["mse"], val_mse=vm))
            print(f"[model_b] 프리뷰 n_pw={n_pw:3d}, n_u={n_u_eff}: ρ(Ã)={rho2:.4f}, 검증 MSE={vm:.3f}")
            if rho2 < rho_max:
                cands.append((int(n_pw), vm, r2, th2))
        if cands:
            vmin = min(c[1] for c in cands)
            n_pw, _, rows, th = [c for c in cands if c[1] <= 1.02 * vmin][0]
            n_u = n_u_eff
        else:
            print("[model_b] 프리뷰로 Schur 를 얻지 못함 → 부분 재학습으로 전환")
            mb = dict(mb, nmp_method="partial")
    if nus > 0 and mb["nmp_method"] == "partial":
        th_us = nmp.stable_factor(th_u, rho_max)
        n_u = len(th_us)
        n_pw = int(mb["partial_n_pw"])
        rows = build_rows(ds, cfg, phys, n_pw, n_u)
        tr = ~rows["is_val"]
        th, info = ls_fit_fixed(rows["T"][tr], rows["u"][tr], rows["idx_u"], th_us)
        fixed_u = th_us
        log.append(dict(stage="partial", n_pw=n_pw, n_u=n_u, rho=iss.spectral_radius(iss.companion(th_us)),
                        mse=info["mse"]))
    elif nus == 0:
        n_pw = 0
    return rows, th, int(n_pw), int(n_u), log, fixed_u


def phys_sim_pool(cfg, phys, th_star, n_pw, n_u, nmax, seed=0):
    """Z^E 후보 (계획서 4.3): 라이브러리 궤적을 물리 FF 로 순차 시뮬레이션해 과거 u 까지 포함한 창을 만듦."""
    lib = cfg["augment"]["library"]
    refs = operating_library(cfg, phys["Ts_ms"], lib["n_moves"], lib["n_sweeps"], lib["n_sines"], lib["seed"])
    model = PGNN(len(th_star), 4, 0)
    ff = FFModel("lin_b", "B", model, th_star, meta=meta_b(cfg, phys, n_pw, n_u, False))
    ph = cfg["physics"]
    m = ff.meta
    T, X = [], []
    for r, th in refs:
        u = ff.u_ff(r, th)
        s = np.sin(np.deg2rad(th))
        rb = rows_b(r, u, s, m["Ts_ms"], m["n_k"], m["n_a"], n_pw, n_u, m["d_feat"], ph["sign_mode"], m["v_s"])
        ok = rb["valid"]
        T.append(rb["T"][ok])
        X.append(rb["X"][ok])
    pool = dict(T=np.concatenate(T), X=np.concatenate(X))
    if len(pool["X"]) > nmax:
        idx = np.sort(np.random.default_rng(seed).choice(len(pool["X"]), nmax, replace=False))
        pool = {k: v[idx] for k, v in pool.items()}
    return pool


def run(cfg: dict, verbose: bool = True) -> dict:
    dsd = results_dir(cfg, "dataset")
    out = results_dir(cfg, "model_b")
    phys = load_json(results_dir(cfg, "physics") / "physics_a.json")
    ds = load_dataset(dsd / "train.npz")
    mb = cfg["model_b"]
    seed = int(cfg["train"]["seed"])

    rows, th_star, n_pw, n_u, nmp_log, _ = identify_structure(ds, cfg, phys)
    idx_u = rows["idx_u"]
    th_u = th_star[idx_u]
    cert_lin = iss.certificate(th_u)
    if not cert_lin["schur"]:
        raise RuntimeError("Model B: Schur 인 선형 부분을 얻지 못했습니다 (n_pw_scan / partial 설정 확인)")
    b_star = cert_lin.get("bound", np.inf)
    if n_u:
        print(f"[model_b] 최종 구조: n_pw={n_pw}, n_u={n_u}, ρ(Ã)={cert_lin['rho']:.4f}, "
              f"β*={cert_lin['beta']:.4f} (식48 {cert_lin['beta_eq48']:.4f}), b*={b_star:.4g}")
    else:
        print(f"[model_b] 최종 구조: n_pw={n_pw}, n_u=0 → 과거 입력 없음, ISS 자명")
    tr = ~rows["is_val"]
    r_tr = rows["u"][tr] - rows["T"][tr] @ th_star
    V_star = float(np.mean(r_tr ** 2))
    p_phy = len(th_star)
    free_phy = np.setdiff1d(np.arange(p_phy), idx_u)
    T_tr = rows["T"][tr]
    su = float(np.std(rows["u"][tr]))
    floor = 0.01 * su / np.maximum(np.sqrt(np.mean(T_tr * T_tr, axis=0)), 1e-12)
    se = ls_fit(T_tr, rows["u"][tr])[1]["se"]
    lam_phy = np.zeros(p_phy)
    lam_phy[free_phy] = lambda_phy_eq38(th_star[free_phy], V_star, cfg["hparams"]["eps_phy"], se[free_phy],
                                        floor[free_phy])

    # ---- Z^E (물리 FF 시뮬레이션 기반)
    ZE = None
    if mb["gamma"] > 0:
        pool = phys_sim_pool(cfg, phys, th_star, n_pw, n_u, int(cfg["augment"]["pool_rows"]))
        XN = rows["X"][tr]
        allF = np.vstack([pool["X"], XN])
        lo, hi = allF.min(0), allF.max(0)
        FN, FC = normalize(XN, lo, hi), normalize(pool["X"], lo, hi)
        eps = (cfg["augment"]["eps_factor"] * nn_median_distance(FN)) ** 2
        sel, _ = design_ZE(FN, FC, int(cfg["augment"]["E_max_frac"] * len(XN)), eps)
        ZE = dict(T=pool["T"][sel], X=pool["X"][sel])
        ZE["target"] = ZE["T"] @ th_star
        print(f"[model_b] Z^E {len(sel)} 개 (물리 FF 시뮬레이션 후보 {len(pool['X'])} 개)")

    models = {"lin_b": FFModel("lin_b", "B", PGNN(p_phy, 4, 0, phy_names=rows["names"]), th_star,
                               meta=meta_b(cfg, phys, n_pw, n_u, False))}
    certs = {"lin_b": cert_lin}
    tc = cfg["train"]
    spec = TrainSpec(tc["restarts"], tc["max_epochs"], tc["patience"], seed)
    summary = {}
    for with_u in mb["nn_with_u"]:
        if with_u and n_u == 0:
            continue
        name = "pgnn_b_u" if with_u else "pgnn_b"
        Xtr = rows["X"][tr]
        Xva = rows["X"][~tr]
        if with_u:
            Xtr = np.column_stack([Xtr, rows["T"][tr][:, idx_u]])
            Xva = np.column_stack([Xva, rows["T"][~tr][:, idx_u]])
        mu, sg = norm_stats(Xtr)
        x_zero = (np.zeros(Xtr.shape[1]) - mu) / sg                    # Assumption 4.1: f_NN(0) = 0
        model = PGNN(p_phy, Xtr.shape[1], int(mb["n_hidden"]), out_bias=False, x_zero=x_zero,
                     phy_names=rows["names"])
        blocks = [data_block("data", rows["T"][tr], (Xtr - mu) / sg, rows["u"][tr])]
        if ZE is not None:
            XE = ZE["X"] if not with_u else np.column_stack([ZE["X"], ZE["T"][:, idx_u]])
            blocks.append(Block("phy_E", ZE["T"], (XE - mu) / sg, ZE["target"], mb["gamma"] / len(ZE["target"])))
        theta_bar = np.zeros(model.p)
        theta_bar[model.sl_phy] = th_star
        lam = np.full(model.p, float(mb["lam_nn"]))
        lam[model.sl_phy] = lam_phy
        fixed = np.zeros(model.p, bool)
        fixed[model.idx_phy[idx_u]] = True                             # θ_uff = θ*_uff 고정 (Lemma 4.1)
        obj = Objective(model, blocks, lam, theta_bar, fixed)
        val = data_block("val", rows["T"][~tr], (Xva - mu) / sg, rows["u"][~tr])
        u_cols = np.arange(4, 4 + n_u) if with_u else np.zeros(0, int)
        proj = iss.make_projector(model, u_cols, sg[u_cols], b_star, mb["iss_margin"]) if with_u else None
        res = train(model, obj, val, spec, theta_phy0=th_star, project=proj, label=name)
        K = model.lipschitz_K(res.theta, sg)
        K_u = K[u_cols] if with_u else np.zeros(0)
        cert = iss.certificate(res.theta[model.idx_phy][idx_u], K_u)
        certs[name] = cert
        models[name] = FFModel(name, "B", model, res.theta, mu, sg, meta_b(cfg, phys, n_pw, n_u, with_u))
        models[name].save(out / f"ff_{name}.npz")
        summary[name] = dict(val_mse=res.val_mse, KtK=cert.get("KtK"), bound=cert.get("bound"), iss=cert.get("iss"),
                             restarts=res.restarts)
        print(f"[model_b] {name}: 검증 MSE={res.val_mse:.3f} (선형 {mse(PGNN(p_phy, 4, 0), th_star, val):.3f}),"
              f" ISS={cert.get('iss')}  K_uᵀK_u={cert.get('KtK', 0):.3g} < b*={cert.get('bound', 0):.3g}")
    models["lin_b"].save(out / "ff_lin_b.npz")

    # ---- 출력 bound 와 유한 입력 시뮬레이션 (계획서 7.4)
    lib = operating_library(cfg, phys["Ts_ms"], 60, 3, 4, 123)
    bounds = {}
    for name, ff in models.items():
        th = ff.theta
        tp = th[ff.model.sl_phy]
        n_w = rows["n_w"]
        th_r = np.concatenate([tp[:n_w], tp[n_w + n_u:]])
        umax, sup_w, sup_phi = 0.0, 0.0, 0.0
        for r, thd in lib:
            u = ff.u_ff(r, thd)
            umax = max(umax, float(np.max(np.abs(u))))
            s = np.sin(np.deg2rad(thd))
            m = ff.meta
            rb = rows_b(r, u, s, m["Ts_ms"], m["n_k"], m["n_a"], n_pw, n_u, m["d_feat"], m["sign_mode"], m["v_s"])
            ok = rb["valid"]
            w = u[ok] - rb["T"][ok][:, idx_u] @ tp[idx_u] if n_u else u[ok]
            sup_w = max(sup_w, float(np.max(np.abs(w))))
            phi_r = np.column_stack([np.delete(rb["T"][ok], idx_u, axis=1), rb["X"][ok]])
            sup_phi = max(sup_phi, float(np.max(np.linalg.norm(phi_r, axis=1))))
        l1 = iss.l1_gain_bound(tp[idx_u])
        b = dict(max_abs_u_library=umax, l1_gain=l1)
        if not ff.meta["nn_with_u"]:
            b["l1_bound"] = l1 * sup_w                     # K_u = 0: |u_ff| ≤ ‖h‖₁ sup|w|
        if ff.model.n_h:
            Kf = ff.model.lipschitz_K(th, ff.sigma)
            K_r = np.concatenate([np.zeros(len(th_r)), Kf[:4]])
            K_u = Kf[4:] if ff.meta["nn_with_u"] else np.zeros(0)
        else:
            K_r = np.zeros(len(th_r) + 4)
            K_u = np.zeros(0)
        if n_u:
            c5 = iss.output_bound_c5(tp[idx_u], np.concatenate([th_r, np.zeros(4)]), K_r, K_u, sup_phi)
        else:                                          # 정적 사상: |u| ≤ ‖θ_r‖ sup‖φ_r‖ + ‖K_r‖ sup‖φ_r‖
            c5 = dict(bound=float((np.linalg.norm(th_r) + np.linalg.norm(K_r)) * sup_phi))
        b["c5_bound"] = c5["bound"]
        b["sup_phi_r"] = sup_phi
        bounds[name] = b
        print(f"[model_b] {name}: 라이브러리 max|u_ff|={umax:.1f}  ℓ1 bound={b.get('l1_bound', float('nan')):.1f}"
              f"  (C.5) bound={c5['bound']:.3g}")

    # ---- 폐루프 비교 (서보 필터 앞 주입; 참고로 Model A PGNN 은 DAC 주입)
    sim = ServoSim(cfg)
    tests = [t for t in test_suite(cfg, sim.Ts_ms) if t["name"] in ("base", "extrap_pos", "vel_fast", "posture_60",
                                                                     "dw_up_1000_5000", "small_steps")]
    allm = dict(no_ff=no_ff(), **models)
    pa = results_dir(cfg, "models") / "ff_pgnn.npz"
    fb, fa = fit_servo_filter(ds)
    print(f"[model_b] 서보 필터 추정: u_plant(k) = {fb:.4f}·u_pre(k) + {fa:.4f}·u_plant(k−1)")
    if pa.exists():
        ffA = FFModel.load(pa)
        allm["pgnn_Finv"] = FinvFF(ffA, fb, fa)          # Model A + F⁻¹, 필터 앞 주입
        allm["pgnn"] = ffA                               # 참고: Model A, DAC 주입
    table, traces = {}, {}
    for T in tests:
        table[T["name"]] = {}
        for name, ff in allm.items():
            u = np.clip(ff.u_ff(T["r"], T["theta_deg"]), -sim.dac_limit, sim.dac_limit)
            if name == "no_ff":
                o = sim.run(T["r"], T["theta_deg"])
            elif ff.kind == "A":
                o = sim.run(T["r"], T["theta_deg"], inj_post=u)
            else:
                o = sim.run(T["r"], T["theta_deg"], inj_pre=u)
            e = o["target"] - o["fb"]
            table[T["name"]][name] = tracking(e)
            if T["name"] == "base":
                traces[name] = e
        print(f"[model_b] {T['name']:18s} MAE [code] " + "  ".join(f"{n}={table[T['name']][n]['MAE']:.2f}" for n in allm))
    base = [t for t in tests if t["name"] == "base"][0]
    plots.errors_only(out / "fig_b_base.png", np.arange(len(base["r"])) * sim.Ts_ms, base["r"], traces,
                      "Model B (서보 필터 앞 주입) — 기준 궤적 추종 오차 [code]")
    res = dict(n_pw=n_pw, n_u=n_u, nmp_log=nmp_log, theta_star=th_star, names=rows["names"], V_star=V_star,
               certificates=certs, bounds=bounds, models=summary, closed_loop=table, servo_filter=dict(b=fb, a=fa))
    save_json(out / "model_b.json", res)
    return res
