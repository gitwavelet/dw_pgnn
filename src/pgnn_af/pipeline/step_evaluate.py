"""[6] 폐루프 평가 (계획서 9장): 시험 궤적마다 FF 를 DAC(서보 필터 뒤)에 주입해 추종 오차 비교."""
from __future__ import annotations

import numpy as np

from ..config import load_json, results_dir, save_json
from ..eval import builtin_ff, plots
from ..eval.metrics import move_segments, step_metrics, tracking
from ..ff.apply import FFModel, no_ff
from ..physics.model_a import rows_from_states
from ..reference.programs import test_suite
from ..sim_bridge.servo_bridge import ServoSim

MODELS = ("no_ff", "phys", "nn", "pinn", "pgnn_g0", "pgnn")


def load_models(cfg) -> dict:
    md = results_dir(cfg, "models")
    m = {"no_ff": no_ff(), "phys": FFModel.load(results_dir(cfg, "physics") / "ff_phys.npz")}
    for n in MODELS[2:]:
        p = md / f"ff_{n}.npz"
        if p.exists():
            m[n] = FFModel.load(p)
    return m


def surface_grid(ff_models: dict, phys: dict, cfg: dict, p_lim=8000.0, v_lim=3000.0, n=41):
    P, V = np.meshgrid(np.linspace(-p_lim, p_lim, n), np.linspace(-v_lim, v_lim, n))
    ph = cfg["physics"]
    T, X, W = rows_from_states(P.ravel(), V.ravel(), 0.0, 0.0, phys["Ts_ms"], 0, ph["lpf_a"], ph["sign_mode"],
                               phys["v_s"], ph["extra_sgn_cos"])
    U = {}
    for name, ff in ff_models.items():
        Xin = W if ff.meta.get("nn_input") == "window" else X
        U[name] = ff.model.predict(ff.theta, T if ff.model.n_phy else None, ff.norm(Xin)).reshape(P.shape)
    return P, V, U


def run(cfg: dict, verbose: bool = True) -> dict:
    sim = ServoSim(cfg)
    phys = load_json(results_dir(cfg, "physics") / "physics_a.json")
    out = results_dir(cfg, "eval")
    models = load_models(cfg)
    bsims, binfo = builtin_ff.baselines(cfg, verbose)            # PID + FF_SEL + Kick (모델 FF 없음)
    order = ["no_ff"] + list(bsims) + [n for n in models if n != "no_ff"]
    tests = test_suite(cfg, sim.Ts_ms)
    lim = sim.dac_limit
    tol = cfg.get("evaluate", {}).get("settle_tol", [0.02, 20, 10])
    res, traces = {}, {}
    for T in tests:
        res[T["name"]] = {}
        traces[T["name"]] = {}
        for name in order:
            if name in bsims:                                       # 내장 기능: 주입 없음, 컨트롤러 설정만 다름
                u = None
                o = bsims[name].run(T["r"], T["theta_deg"])
            else:
                u = np.clip(models[name].u_ff(T["r"], T["theta_deg"]), -lim, lim)
                o = sim.run(T["r"], T["theta_deg"], inj_post=u if name != "no_ff" else None)
            e = o["target"] - o["fb"]
            m = tracking(e)
            if T["group"] in ("dw", "small"):
                segs = move_segments(T["r"])
                sm = []
                for a, b, c in segs:
                    sm.append(step_metrics(o["fb"][a:c], T["r"][a], T["r"][b], sim.Ts_ms, tol))
                m["steps"] = sm
            res[T["name"]][name] = m
            traces[T["name"]][name] = (u, e)
        if verbose:
            print(f"[evaluate] {T['name']:20s} " + "  ".join(f"{n}={res[T['name']][n]['MAE']:.2f}" for n in order))
    t_of = {T["name"]: np.arange(len(T["r"])) * sim.Ts_ms for T in tests}
    r_of = {T["name"]: T["r"] for T in tests}
    show = [n for n in ("no_ff", "builtin_opt", "phys", "nn", "pinn", "pgnn_g0", "pgnn") if n in models or n in bsims]
    plots.tracking(out / "fig11_base.png", t_of["base"], r_of["base"],
                   {n: traces["base"][n] for n in show}, "기준 궤적 (학습 영역 안, 논문 Fig. 11)")
    tp = cfg["dataset"]["train_pos"][1]
    rr = r_of["extrap_pos"]
    marks = list(t_of["extrap_pos"][np.flatnonzero(np.diff(np.sign(rr - tp)) != 0)])
    plots.tracking(out / "fig12_extrap.png", t_of["extrap_pos"], rr, {n: traces["extrap_pos"][n] for n in show},
                   f"학습 영역 밖 위치 (|r| > {tp}, 논문 Fig. 12)", marks)
    groups = {}
    for g, xl in (("pos_end", "end position [code]"), ("vel", "max velocity [code/ms]"),
                  ("acc", "max acceleration [code/ms²]"), ("posture", "posture θ [deg]")):
        ts = [T for T in tests if T["group"] == g]
        xs = [T["var"] for T in ts]
        groups[g] = (xs, xl, {n: [res[T["name"]][n]["MAE"] for T in ts] for n in show if n != "no_ff"})
    plots.mae_groups(out / "fig13_mae.png", groups)
    srf = {k: v for k, v in models.items() if k in ("phys", "nn")}
    P, V, U = surface_grid(srf, phys, cfg)
    plots.surfaces(out / "fig02_surfaces.png", P, V, U, tp, 2000, "식별된 피드포워드 곡면 (가속도 0, s_θ=0; 논문 Fig. 2)")
    srf = {k: v for k, v in models.items() if k in ("pgnn_g0", "pgnn", "pinn")}
    if srf:
        P, V, U = surface_grid(srf, phys, cfg)
        plots.surfaces(out / "fig08_surfaces.png", P, V, U, tp, 2000, "PGNN 곡면 (논문 Fig. 8)")
    # 요약: 학습 영역 안 시험들의 MAE 비 (물리 / PGNN)
    inside = ["base", "pos_end_-1000", "pos_end_1000", "pos_end_3000", "vel_slow", "vel_mid", "vel_fast",
              "acc_500", "acc_1000", "acc_2000", "posture_-60", "posture_-30", "posture_30", "posture_60"]
    inside = [n for n in inside if n in res]
    ratio = {n: res[n]["phys"]["MAE"] / max(res[n]["pgnn"]["MAE"], 1e-12) for n in inside if "pgnn" in res[n]}
    summary = dict(tests=res, mae_ratio_phys_over_pgnn_inside=ratio,
                   mae_ratio_median=float(np.median(list(ratio.values()))) if ratio else None, builtin=binfo)
    if "builtin_opt" in bsims and "pgnn" in models:              # 내장 기능(튜닝) 대비 모델 FF: 전체 시험
        rb = {n: res[n]["builtin_opt"]["MAE"] / max(res[n]["pgnn"]["MAE"], 1e-12) for n in res}
        summary.update(mae_ratio_builtin_opt_over_pgnn=rb, mae_ratio_builtin_median=float(np.median(list(rb.values()))))
        print(f"[evaluate] 전체 시험 MAE 비 (내장 FF_SEL+Kick 튜닝 / PGNN) 중앙값 = {summary['mae_ratio_builtin_median']:.2f}")
    save_json(out / "eval.json", summary)
    if ratio:
        print(f"[evaluate] 학습 영역 안 MAE 비 (물리 / PGNN) 중앙값 = {summary['mae_ratio_median']:.2f}")
    return summary
