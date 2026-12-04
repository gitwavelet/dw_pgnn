"""[2] 물리 모델 식별 (계획서 2.6, 3.5절): v_s, 지연 스캔, 사전 필터 스캔, LS θ*, 잔차 분석, 일관성 검사."""
from __future__ import annotations

import numpy as np

from ..config import load_json, results_dir, save_json
from ..data.generate import load_dataset
from ..data.preprocess import estimate_v_s, rows_model_a, subsample_split
from ..eval import plots
from ..ff.apply import FFModel
from ..model.pgnn import PGNN
from ..physics.identify import ls_fit
from .common import meta_a, phys_names


def identify(ds: dict, cfg: dict, ratio_true: float, scan_prefilter: bool = True, tag: str = "physics"):
    """지연 스캔(물리 일관성) → (사전 필터 스캔) → 최종 LS.  (res, sub, info) 를 돌려줌.  진단 단계도 이 함수를 씀."""
    pp, ph = cfg["preprocess"], cfg["physics"]
    Ts = 1000.0 / float(ds["fs"])
    seed = int(cfg["train"]["seed"])
    names = phys_names(cfg)

    v_s = estimate_v_s(ds, cfg, 0) if ph["v_s"] == "auto" else float(ph["v_s"])
    # ---- 지연 스캔 (계획서 3.5 단계 4)
    scan_d = []
    for d in pp["delay_scan"]:
        rows = rows_model_a(ds, cfg, int(d), v_s)
        sub = subsample_split(rows, 4 * pp["stride"], 60000, 0.0, seed)
        th, info = ls_fit(sub["T"], sub["u"])
        ratio = th[5] / th[0] if th[0] > 0 else np.inf
        scan_d.append(dict(d=int(d), mse=info["mse"], ratio_g_m=ratio,
                           ratio_err=abs(ratio - ratio_true) / ratio_true, theta=th))
        print(f"[{tag}] 지연 d={int(d):+d}: V_MSE={info['mse']:.3f} DAC²,  θ_g/θ_m={ratio:.1f} (g/ρ={ratio_true:.1f})")
    n_post = len(np.unique(np.round(np.sin(np.deg2rad(ds["theta_deg"])), 3)))
    if pp.get("delay_select", "consistency") == "consistency" and n_post >= 2:
        # 미모델 마찰 잔차 때문에 MSE 는 정렬을 잘 구분하지 못함 → 물리 일관성 (θ_g/θ_m = g/ρ) 으로 선택
        d_best = min(scan_d, key=lambda s: s["ratio_err"])["d"]
        how = "물리 일관성 θ_g/θ_m = g/ρ"
    else:
        d_best = min(scan_d, key=lambda s: s["mse"])["d"]
        how = "V_MSE 최소"
    if ph["v_s"] == "auto":
        v_s = estimate_v_s(ds, cfg, d_best)
    print(f"[{tag}] 선택 d={d_best} ({how}), v_s={v_s:.3f} code/ms")

    # ---- 사전 필터 스캔 (계획서 3.5 단계 5)
    scan_fc = []
    for fc in (pp["prefilter_scan_hz"] if scan_prefilter else []):
        rows = rows_model_a(ds, cfg, d_best, v_s, fc=float(fc))
        sub = subsample_split(rows, 4 * pp["stride"], 60000, 0.0, seed)
        th, info = ls_fit(sub["T"], sub["u"])
        scan_fc.append(dict(fc=float(fc), mse=info["mse"], theta=th))
        print(f"[{tag}] 사전필터 {float(fc):6.0f} Hz: " + ", ".join(f"{n}={v:.4g}" for n, v in zip(names, th)))

    # ---- 최종 회귀 행렬과 LS
    rows = rows_model_a(ds, cfg, d_best, v_s)
    sub = subsample_split(rows, pp["stride"], pp["rows"], pp["val_frac"], seed)
    tr = ~sub["is_val"]
    th_star, info = ls_fit(sub["T"][tr], sub["u"][tr])
    r_val = sub["u"][~tr] - sub["T"][~tr] @ th_star
    ratio = th_star[5] / th_star[0] if th_star[0] else np.nan
    res = dict(d=int(d_best), v_s=float(v_s), Ts_ms=Ts, fc=float(pp["prefilter_hz"]), names=names,
               theta_star=th_star, se=info["se"], V_star=info["mse"], V_star_val=float(np.mean(r_val ** 2)),
               cond=info["cond"], ratio_g_m=float(ratio), ratio_g_m_truth=float(ratio_true),
               ratio_rel_err=float(abs(ratio - ratio_true) / ratio_true),
               delay_select=how,
               delay_scan=[dict(d=s["d"], mse=s["mse"], ratio_g_m=s["ratio_g_m"]) for s in scan_d],
               prefilter_scan=[dict(fc=s["fc"], mse=s["mse"], theta=s["theta"]) for s in scan_fc],
               n_rows_total=int(len(rows["u"])), n_train=int(tr.sum()), n_val=int((~tr).sum()))
    return res, sub, info


def run(cfg: dict, verbose: bool = True) -> dict:
    dsd = results_dir(cfg, "dataset")
    out = results_dir(cfg, "physics")
    ds = load_dataset(dsd / "train.npz")
    dmeta = load_json(dsd / "meta.json")
    ratio_true = dmeta["truth"]["ratio_g_m"]                 # g/ρ: g 와 Hall 교정 스트로크(ρ)로 정해지는 기지값
    res, sub, info = identify(ds, cfg, ratio_true)
    names, th_star, ratio = res["names"], np.asarray(res["theta_star"]), res["ratio_g_m"]
    tr = ~sub["is_val"]
    truth = dmeta["truth"]
    cmp = {}
    for n, key in zip(names, ["theta_m", "theta_b", "theta_c", "theta_k", None, "theta_g"]):
        i = names.index(n)
        cmp[n] = dict(estimate=float(th_star[i]), se=float(info["se"][i]),
                      truth=(truth.get(key) if key else None))
    res["compare"] = cmp
    save_json(out / "physics_a.json", res)
    np.savez(out / "rows_a.npz", **sub)
    ff = FFModel("phys", "A", PGNN(len(th_star), 4, 0, phy_names=names), th_star, meta=meta_a(cfg, res))
    ff.save(out / "ff_phys.npz")
    plots.physics_residuals(out / "fig_physics_residuals.png", sub["X"][tr], info["resid"], names, th_star)
    print("[physics] θ* (DAC, code, ms 단위)  추정 ± SE  /  참값")
    for n in names:
        c = cmp[n]
        tv = "-" if c["truth"] is None else f"{c['truth']:.4g}"
        print(f"    {n:8s} {c['estimate']:10.4g} ± {c['se']:.2g}   /  {tv}")
    print(f"[physics] θ_g/θ_m = {ratio:.1f}  (이론 g/ρ = {ratio_true:.1f}, 상대오차 {res['ratio_rel_err'] * 100:.1f} %)")
    print(f"[physics] V*_MSE = {info['mse']:.3f} DAC², cond = {info['cond']:.3g}")
    return res
