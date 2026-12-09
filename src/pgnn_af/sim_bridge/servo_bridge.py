"""KETI Servo Controller Simulator (servo_core) 래퍼 (계획서 3.7절).

  - run(r, θ, inj_post=…)  : 서보 필터 뒤(DAC, 플랜트 입력)에 더함  → Model A 피드포워드
  - run(r, θ, inj_pre=…)   : PID 합 위치(서보 필터 앞)에 더함       → dither, Model B 피드포워드
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT

DEFAULT_SIM_DIR = PROJECT_ROOT.parent / "KETI_release" / "Servo Controller Simulator"
G = 9.8                                  # 시뮬레이터 중력 상수 (m·9.8·sin θ·gravity_gain)

# npu_learn/pid_config.py 와 같은 값 (npu_learn 을 import 하지 않아도 되게 복사)
PID_PROFILES = {
    "default": {},
    "tuned_step500": dict(Pgain=2831, Igain=165, Dgain=1465),
    "tuned_af1000": dict(Pgain=2265, Igain=25, Dgain=1831),
    "tuned_af1500": dict(Pgain=2501, Igain=61, Dgain=1636),
    "tuned_af2000": dict(Pgain=2359, Igain=58, Dgain=1079),
}

_CACHE: dict = {}


def resolve_sim_dir(d: str | None = None) -> Path:
    for cand in (d, os.environ.get("SERVO_SIM_DIR"), DEFAULT_SIM_DIR):
        if cand and Path(cand).exists():
            return Path(cand)
    raise FileNotFoundError(
        "Servo Controller Simulator 폴더를 찾지 못했습니다. configs 의 sim.dir 또는 환경변수 SERVO_SIM_DIR 를 지정하세요. "
        f"(기본 위치: {DEFAULT_SIM_DIR})")


def import_sim(sim_dir: Path):
    key = str(sim_dir)
    if key in _CACHE:
        return _CACHE[key]
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("servo_core(.pyd, cp310) 는 Python 3.10 에서만 import 됩니다. `uv run` 으로 실행하세요.")
    for p in (sim_dir, sim_dir / "src", sim_dir / "controllers"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import servo_core as core           # noqa: E402
    import ff_pid                        # noqa: E402
    _CACHE[key] = (core, ff_pid)
    return _CACHE[key]


def make_spring_map(lin, cubic, ripple_amp, ripple_period, step, full=8192):
    xs = np.arange(-full, full + 1, step, dtype=float)
    v = lin * xs + cubic * (xs / full) ** 3 + ripple_amp * np.sin(2 * np.pi * xs / ripple_period)
    return [(float(x), float(y)) for x, y in zip(xs, v)]


class ServoSim:
    def __init__(self, cfg: dict, plant_overrides: dict | None = None, servo_overrides: dict | None = None,
                 pid_overrides: dict | None = None):
        """pid_overrides: PID 컨트롤러 파라미터 덮어쓰기 (예: FF_SEL, Alpha, Beta, KICK_SEL, KICK_GAIN, KICK_HPF_A1)."""
        sc = cfg["sim"]
        self.sim_dir = resolve_sim_dir(sc.get("dir"))
        self.core, ff_pid = import_sim(self.sim_dir)
        self.PID = ff_pid.PID
        core = self.core
        c = core.defaults_of(core.COMMON_GROUPS)
        c.update(core.servo_defaults())
        c.update(fixed_point=bool(sc.get("fixed_point", True)))
        c.update(sc.get("plant", {}))
        if plant_overrides:
            c.update(plant_overrides)
        sm = sc.get("spring_map")
        if c.get("spring_map_en") and sm:
            c["spring_map"] = make_spring_map(sm["lin"], sm["cubic"], sm["ripple_amp"], sm["ripple_period"],
                                              sm["step"])
        c.update(sc.get("servo", {}))
        if servo_overrides:
            c.update(servo_overrides)
        self.c = c
        p = core.defaults_of(self.PID.PARAMS)
        p.update(PID_PROFILES[sc.get("pid_profile", "tuned_af1500")])
        if pid_overrides:
            unknown = set(pid_overrides) - set(p)
            if unknown:
                raise KeyError(f"PID 파라미터 이름이 아닙니다: {sorted(unknown)} (가능: {sorted(p)})")
            p.update(pid_overrides)
        self.p = p
        self.fs = float(c["control_freq"])
        self.Ts = 1.0 / self.fs
        self.Ts_ms = 1000.0 / self.fs
        self.fixed = bool(c["fixed_point"])
        self.dac_limit = float(c["sv_dac_limit"])
        self.n_warm = int(round(float(sc.get("warm_ms", 30.0)) * 1e-3 * self.fs))

    # ------------------------------------------------------------------ 실행
    def run(self, r, theta_deg, inj_post=None, inj_pre=None, hold_first: bool = True) -> dict:
        """hold_first: 워밍업 구간에도 주입 신호의 첫 값을 유지 (FF 를 k=0 에서 갑자기 켜지 않음)."""
        r = np.asarray(r, float)
        N = len(r)
        th = np.broadcast_to(np.asarray(theta_deg, float), (N,)).astype(float)
        nw = self.n_warm
        rr = np.concatenate([np.full(nw, r[0]), r])
        tt = np.concatenate([np.full(nw, th[0]), th])
        Nt = len(rr)
        target = [int(v) for v in np.round(rr)] if self.fixed else [float(v) for v in rr]
        post = np.zeros(Nt)
        pre = np.zeros(Nt)
        if inj_post is not None:
            post[nw:] = np.nan_to_num(np.asarray(inj_post, float))
            if hold_first:
                post[:nw] = post[nw]
        if inj_pre is not None:
            pre[nw:] = np.nan_to_num(np.asarray(inj_pre, float))
            if hold_first:
                pre[:nw] = pre[nw]
        if self.fixed:
            post = np.round(post)
            pre = np.round(pre)
            pre_l = [int(v) for v in pre]
        else:
            pre_l = [float(v) for v in pre]
        log = np.full(Nt, np.nan)
        PID = self.PID

        class PIDLog(PID):                                   # PID 합 + 주입 (서보 필터 앞)
            def update(self, inp):
                v = PID.update(self, inp) + pre_l[inp.k]
                log[inp.k] = v
                return v

        o = self.core.run_loop(self.c, PIDLog, self.p, target, tt,
                               inj=post if inj_post is not None else None, x0_code=float(rr[0]))
        out = {}
        for k in ("fb", "fb_raw", "true", "dac", "u_plant", "target", "err"):
            out[k] = np.asarray(o[k], float)[nw:]
        lg = log[nw:]
        if np.isnan(lg).any():                                # 마지막 샘플 등 호출되지 않은 곳은 앞 값으로
            idx = np.where(~np.isnan(lg), np.arange(len(lg)), 0)
            np.maximum.accumulate(idx, out=idx)
            lg = lg[idx]
            lg = np.nan_to_num(lg)
        out["u_pre"] = lg
        out["r"] = r
        out["theta_deg"] = th
        out["inj_post"] = post[nw:]
        out["inj_pre"] = pre[nw:]
        return out

    # ------------------------------------------------------------------ 참 물리 파라미터 (Model A 단위)
    def truth_params(self) -> dict:
        """2.2절 표의 참값 [DAC, code, ms 단위]. 시뮬레이터 플랜트 파라미터에서 계산."""
        c = self.c
        rho = c["stroke_um"] * 1e-6 / 16384.0                # m / code
        kfc = c["kf"] * self.core.amp_per_dac(c)            # N / DAC
        m = c["m_g"] * 1e-3
        if c.get("spring_map_en") and c.get("spring_map"):
            tb = np.asarray(c["spring_map"], float)               # 표의 최소제곱 기울기 (선형 등가)
            sm_lin = float(np.polyfit(tb[:, 0], tb[:, 1], 1)[0])
        else:
            sm_lin = c["k"] * rho / kfc
        th = dict(
            theta_m=m * rho * 1e6 / kfc,                     # DAC / (code/ms²)
            theta_b=c["b"] * rho * 1e3 / kfc,                # DAC / (code/ms)
            theta_c=c["Fk_mN"] * 1e-3 / kfc,                 # DAC (운동 마찰)
            theta_c_static=c["Fs_mN"] * 1e-3 / kfc,          # DAC (정지 마찰)
            theta_k=sm_lin,                                  # DAC / code (표를 쓰면 표의 선형 등가)
            theta_g=m * G * c["gravity_gain"] / kfc,         # DAC (s_θ = 1 일 때)
        )
        th["ratio_g_m"] = G * c["gravity_gain"] / (rho * 1e6)   # θ_g/θ_m 이론값 [code/ms²]
        th["rho_um_per_code"] = rho * 1e6
        th["N_per_dac"] = kfc
        return th

    def hold_dac(self, x_code: np.ndarray) -> np.ndarray:
        """위치별 유지 DAC (복원력, 중력 제외): 진단용."""
        return np.array([self.core.static_feedback(dict(self.c, theta_deg=0.0), float(x))[1] for x in x_code])
