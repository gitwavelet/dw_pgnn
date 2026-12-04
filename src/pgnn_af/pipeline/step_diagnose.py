"""[2b] Model A 충분성 진단 (Model B 가 필요한가): diagnose/past_u.py.

  main       : 파이프라인 데이터셋(results/dataset)과 물리 모델(results/physics)로 진단.  실제 칩이라면 칩 데이터.
  scenarios  : 시뮬레이터 검증.  플랜트를 바꿔 가며 축소 데이터셋을 새로 만들고, 진단이 기대한 판정을 내는지 확인.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from ..config import deep_update, load_json, results_dir, save_json
from ..data.generate import generate_training, load_dataset
from ..diagnose.past_u import DEFAULTS, DiagFF, frf_pairs, freq_test, naive_time_regression, td_refit, verdict
from ..eval import plots
from ..eval.metrics import tracking
from ..ff.apply import FFModel
from ..model.pgnn import PGNN
from ..reference.programs import test_suite
from ..sim_bridge.servo_bridge import ServoSim
from .common import meta_a
from .step_physics import identify

FF_KEYS = ("no_ff", "phys", "base", "ext", "pastu")


def _opts(cfg) -> dict:
    o = dict(DEFAULTS)
    o.update({k: v for k, v in cfg.get("diagnose", {}).items() if k not in ("scenarios", "scenario_dataset", "tests")})
    return o


def closed_loop(sim: ServoSim, ds: dict, cfg: dict, phys: dict, ft: dict, opts: dict, tests: list[str]):
    """물리 FF, Model A 클래스 FF(base), base + y 확장 증분, base + 과거 u 증분 을 DAC(서보 필터 뒤)에 주입해 비교."""
    th = np.asarray(phys["theta_star"], float)
    ff_phys = FFModel("phys", "A", PGNN(len(th), 4, 0, phy_names=phys["names"]), th, meta=meta_a(cfg, phys))
    base = td_refit(ds, cfg, phys, opts)
    rb = ft["rel_band_hz"]
    md = float(opts["min_drop"])
    ffs = {"phys": ff_phys, "base": DiagFF(base, phys, cfg, opts)}
    if ft["G_y"] >= opts["thr_y"] and ft["drop_y"] >= md:              # 구조 검정이 양성일 때만 증분 시험
        ffs["ext"] = DiagFF(base, phys, cfg, opts, ft["models"], "M1", "M0", rb)
    if ft["G_u"] >= opts["thr_u"] and ft["drop_u"] >= md:
        ffs["pastu"] = DiagFF(base, phys, cfg, opts, ft["models"], "M2", "M1", ft["inc_band_hz"])
    lim = sim.dac_limit
    suite = {T["name"]: T for T in test_suite(cfg, sim.Ts_ms)}
    res, traces = {}, {}
    for name in tests:
        T = suite[name]
        u = {"no_ff": None}
        u.update({k: f.u_ff(T["r"], T["theta_deg"]) for k, f in ffs.items()})
        res[name], traces[name] = {}, {}
        for k in FF_KEYS:
            if k not in u:
                continue
            if u[k] is not None and not np.all(np.isfinite(u[k])):
                res[name][k] = dict(MAE=float("nan"), MSE=float("nan"), MAX=float("nan"))
                continue
            inj = None if u[k] is None else np.clip(u[k], -lim, lim)
            o = sim.run(T["r"], T["theta_deg"], inj_post=inj)
            e = o["target"] - o["fb"]
            res[name][k] = tracking(e)
            traces[name][k] = (np.zeros(len(e)) if inj is None else inj, e)
    mean = {k: (float(np.mean([res[t][k]["MAE"] for t in tests])) if k in res[tests[0]] else None) for k in FF_KEYS}
    return dict(tests=res, mean_MAE=mean, base_V_val=base["V_val"]), traces


def diagnose_one(label: str, ds: dict, phys: dict, cfg: dict, opts: dict, sim: ServoSim | None, tests, out) -> dict:
    t0 = time.time()
    F = frf_pairs(ds, cfg, opts)
    if len(F["Su"]) < 2:
        raise RuntimeError(f"[diagnose:{label}] clean/dither 짝 구간이 부족합니다 (같은 기준 궤적을 dither 없이·있이 한 번씩)")
    ft = freq_test(F, phys, cfg, opts)
    nv = naive_time_regression(ds, cfg, phys, opts)
    cl, traces = (closed_loop(sim, ds, cfg, phys, ft, opts, tests) if sim is not None else (None, None))
    v = verdict(ft, cl["mean_MAE"] if cl else None, opts)
    M = ft["models"]
    print(f"[diagnose:{label}] 주파수 응답 상대오차 (검증, 잡음 바닥 {ft['V_floor']:.2e}):  "
          f"M0 {M['M0']['V_val']:.2e}  M1 {M['M1']['V_val']:.2e}  M2 {M['M2']['V_val']:.2e}   "
          f"G_y={ft['G_y']:+.2f}  G_u={ft['G_u']:+.2f}  ρ(A2)={M['M2']['rho']:.4f}"
          + (f" ({', '.join(f'{h:.0f}' for h in M['M2']['roots_hz'])} Hz)" if M['M2']['rho'] > 0 else "")
          + f"   증분 대역 y {ft['rel_band_hz'][0]:.0f}"
            f"–{ft['rel_band_hz'][1]:.0f} Hz, u {ft['inc_band_hz'][0]:.0f}–{ft['inc_band_hz'][1]:.0f} Hz")
    print(f"[diagnose:{label}] (참고) 시간영역 단순 LS: G_u={nv['G_u']:+.4f}, c={np.round(nv['c'], 4).tolist()}")
    if cl:
        mm = cl["mean_MAE"]
        fm = lambda v: "-" if v is None else f"{v:.2f}"                # noqa: E731
        print(f"[diagnose:{label}] 폐루프 평균 MAE [code]: 무FF {fm(mm['no_ff'])}, 물리 {fm(mm['phys'])}, "
              f"Model A 클래스 {fm(mm['base'])}, +y확장 {fm(mm['ext'])}, +과거u {fm(mm['pastu'])}  (- = 구조 검정 음성)")
    print(f"[diagnose:{label}] 판정 {v['code']}: {v['message']}" + "".join(f"\n      · {n}" for n in v["notes"]))
    plots.diagnose_frf(out / f"fig_frf_{label}.png", ft, label, v["code"])
    if traces:
        t = tests[0]
        T = {T_["name"]: T_ for T_ in test_suite(cfg, sim.Ts_ms)}[t]
        plots.diagnose_tracking(out / f"fig_cl_{label}.png", np.arange(len(T["r"])) * sim.Ts_ms, T["r"], traces[t],
                                f"{label}: {t}")
    ft_save = {k: v_ for k, v_ in ft.items() if k not in ("H", "freqs", "w")}
    ft_save["models"] = {m: {k: v_ for k, v_ in d.items() if k != "Hhat"} for m, d in ft["models"].items()}
    return dict(label=label, freq=ft_save, naive=nv, closed_loop=cl, verdict=v, phys=dict(
        d=phys["d"], theta_star=phys["theta_star"], names=phys["names"], ratio_rel_err=phys["ratio_rel_err"]),
        seconds=time.time() - t0)


def run(cfg: dict, verbose: bool = True) -> dict:
    out = results_dir(cfg, "diagnose")
    dg = cfg.get("diagnose", {})
    opts = _opts(cfg)
    tests = list(dg.get("tests", ["base", "vel_fast", "acc_7000", "posture_90"]))
    result = {"options": opts, "tests": tests}
    # ---- main: 파이프라인 데이터
    ds = load_dataset(results_dir(cfg, "dataset") / "train.npz")
    phys = load_json(results_dir(cfg, "physics") / "physics_a.json")
    result["main"] = diagnose_one("main", ds, phys, cfg, opts, ServoSim(cfg), tests, out)
    # ---- scenarios: 시뮬레이터 검증
    scen = []
    for sc in dg.get("scenarios", []) or []:
        t0 = time.time()
        cfg_s = deep_update(copy.deepcopy(cfg), dg.get("scenario_dataset", {}))
        sim = ServoSim(cfg_s, plant_overrides=sc.get("plant", {}))
        print(f"\n[diagnose] 시나리오 '{sc['name']}': 플랜트 {sc.get('plant', {})}  (기대 판정 {sc.get('expect')})")
        data = generate_training(sim, cfg_s, verbose=False)
        ph_s, _, _ = identify(data, cfg_s, sim.truth_params()["ratio_g_m"], scan_prefilter=False,
                              tag=f"diagnose:{sc['name']}")
        r = diagnose_one(sc["name"], data, ph_s, cfg_s, opts, sim, tests, out)
        exp = sc.get("expect")
        exp = [exp] if isinstance(exp, str) else exp
        r.update(plant=sc.get("plant", {}), expect=exp, ok=(exp is None or r["verdict"]["code"] in exp),
                 seconds_total=time.time() - t0)
        print(f"[diagnose] 시나리오 '{sc['name']}' → {r['verdict']['code']} "
              f"({'기대와 일치' if r['ok'] else '기대 ' + str(sc.get('expect')) + ' 와 다름'}), {r['seconds_total']:.0f} s")
        scen.append(r)
    result["scenarios"] = scen
    if scen:
        plots.diagnose_summary(out / "fig_diagnose_summary.png", [result["main"]] + scen)
        print("\n[diagnose] 시뮬레이터 검증 요약")
        print(f"    {'시나리오':14s} {'G_y':>6s} {'G_u':>6s} {'ρ(A2)':>7s} {'물리':>7s} {'A클래스':>7s} {'+y확장':>7s} "
              f"{'+과거u':>7s}  판정 (기대)")
        for r in [result["main"]] + scen:
            f, m = r["freq"], (r["closed_loop"] or {}).get("mean_MAE", {})
            g = lambda k: "      -" if m.get(k) is None else f"{m[k]:7.2f}"   # noqa: E731
            print(f"    {r['label']:14s} {f['G_y']:+6.2f} {f['G_u']:+6.2f} {f['models']['M2']['rho']:7.4f} "
                  f"{g('phys')} {g('base')} {g('ext')} {g('pastu')}  "
                  f"{r['verdict']['code']} ({'/'.join(r.get('expect') or ['-'])})")
    save_json(out / "diagnose.json", result)
    return result
