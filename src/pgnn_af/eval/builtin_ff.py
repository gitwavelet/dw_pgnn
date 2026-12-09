"""시뮬레이터 내장 기능 기준선: PID + FF_SEL(2자유도 PID) + Kick, 모델 FF 없음.

"모델 FF 가 내장 기능보다 얼마나 나은가" 를 보려면 내장 기능도 제대로 맞춘 상태여야 합니다.
  - builtin     : 시뮬레이터 기본값 그대로 (Alpha 64, Beta 64, KICK_GAIN 128, KICK_HPF_A1 230)
  - builtin_opt : 4 개 파라미터를 튜닝 궤적에서 평균 MAE 최소로 맞춘 값

튜닝 궤적은 시험 궤적과 겹치지 않게, 모델이 본 것과 같은 정보 범위(학습 위치 범위, 학습 속도 등급)의
D1 형 무작위 이동을 따로 만들어 씁니다 (시드가 다름).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize

from ..reference.programs import program_D1
from ..sim_bridge.servo_bridge import ServoSim

KEYS = ("Alpha", "Beta", "KICK_GAIN", "KICK_HPF_A1")
BOUNDS = {"Alpha": (0, 128), "Beta": (0, 128), "KICK_GAIN": (0, 65535), "KICK_HPF_A1": (0, 255)}
ON = {"FF_SEL": True, "KICK_SEL": True}
GMAX = math.log2(BOUNDS["KICK_GAIN"][1] + 1)


def _to_params(x) -> dict:
    """[0, 1]⁴ → 정수 레지스터 값.  KICK_GAIN 은 로그 축 (0 ~ 65535)."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return {"Alpha": int(round(128 * x[0])), "Beta": int(round(128 * x[1])),
            "KICK_GAIN": int(round(2.0 ** (GMAX * x[2]) - 1.0)), "KICK_HPF_A1": int(round(255 * x[3]))}


def _to_x(p: dict) -> np.ndarray:
    return np.array([p["Alpha"] / 128, p["Beta"] / 128, math.log2(p["KICK_GAIN"] + 1) / GMAX, p["KICK_HPF_A1"] / 255])


def tune_trajectories(cfg: dict, Ts: float, tc: dict) -> list[tuple[np.ndarray, float]]:
    ds = cfg["dataset"]
    rng = np.random.default_rng(int(tc.get("seed", 101)))
    d1 = ds["D1"]
    out = []
    for th in tc.get("postures_deg", [0.0]):
        r = program_D1(cfg, rng, Ts, ds["train_pos"], ds["train_classes"], int(tc.get("n_moves", 40)),
                       d1["step_min"], d1["step_max"], d1["dwell_ms"])
        out.append((r, float(th)))
    return out


def tune(cfg: dict, verbose: bool = True) -> dict:
    """FF_SEL·Kick 의 4 개 파라미터를 튜닝 궤적의 평균 MAE 최소로 맞춤 (격자 → Nelder-Mead)."""
    bc = cfg.get("evaluate", {}).get("builtin", {})
    tc = bc.get("tune", {})
    sim = ServoSim(cfg, pid_overrides=dict(ON))
    trajs = tune_trajectories(cfg, sim.Ts_ms, tc)
    p0 = dict(sim.p)
    cache: dict = {}

    def cost_p(p: dict) -> float:
        key = tuple(p[k] for k in KEYS)
        if key not in cache:
            sim.p = dict(p0, **p)
            cache[key] = float(np.mean([np.mean(np.abs((o := sim.run(r, th))["target"] - o["fb"])) for r, th in trajs]))
        return cache[key]

    t0 = time.time()
    pid_only = cost_p(dict(Alpha=0, Beta=0, KICK_GAIN=0, KICK_HPF_A1=0))
    default = cost_p({k: p0[k] for k in KEYS})
    grid = tc.get("grid", {})
    best = None
    for a in grid.get("Alpha", [0, 32, 64]):
        for b in grid.get("Beta", [0, 64]):
            for g in grid.get("KICK_GAIN", [0, 512, 2048, 4096, 8192, 16384]):
                for h in grid.get("KICK_HPF_A1", [0, 128, 200, 230, 250]):
                    p = dict(Alpha=a, Beta=b, KICK_GAIN=g, KICK_HPF_A1=h)
                    c = cost_p(p)
                    if best is None or c < best[0]:
                        best = (c, p)
    n_grid = len(cache)
    x0 = _to_x(best[1])
    simplex = [x0] + [x0 + np.where(np.arange(4) == i, (0.1 if x0[i] <= 0.9 else -0.1), 0.0) for i in range(4)]
    res = minimize(lambda x: cost_p(_to_params(x)), x0, method="Nelder-Mead",
                   options=dict(maxfev=int(tc.get("budget", 150)), xatol=1e-3, fatol=1e-3,
                                initial_simplex=np.array(simplex)))
    p_nm = _to_params(res.x)
    c_nm = cost_p(p_nm)
    p_best, c_best = (p_nm, c_nm) if c_nm <= best[0] else (best[1], best[0])
    out = dict(params=p_best, tune_MAE=c_best, tune_MAE_pid_only=pid_only, tune_MAE_default=default,
               default_params={k: p0[k] for k in KEYS}, n_eval=len(cache), n_grid=n_grid,
               n_traj=len(trajs), traj_ms=[len(r) * sim.Ts_ms for r, _ in trajs], seconds=time.time() - t0)
    if verbose:
        print(f"[evaluate:builtin] 튜닝 궤적 {len(trajs)} 개 ({sum(out['traj_ms']):.0f} ms), 평가 {len(cache)} 회 "
              f"({out['seconds']:.0f} s): 평균 MAE  PID 단독 {pid_only:.2f} → 기본값 {default:.2f} → 튜닝 {c_best:.2f}  "
              f"{p_best}")
    return out


def baselines(cfg: dict, verbose: bool = True) -> tuple[dict, dict]:
    """{이름: ServoSim} 과 기록용 정보.  evaluate.builtin.enable 이 꺼져 있으면 빈 dict."""
    bc = cfg.get("evaluate", {}).get("builtin", {})
    if not bc.get("enable", True):
        return {}, {}
    sims = {"builtin": ServoSim(cfg, pid_overrides=dict(ON))}
    info = {"builtin": {k: sims["builtin"].p[k] for k in ("FF_SEL", "KICK_SEL") + KEYS}}
    if bc.get("tune", {}).get("enable", True):
        t = tune(cfg, verbose)
        sims["builtin_opt"] = ServoSim(cfg, pid_overrides=dict(ON, **t["params"]))
        info["builtin_opt"] = dict(ON, **t["params"])
        info["tune"] = t
    return sims, info
