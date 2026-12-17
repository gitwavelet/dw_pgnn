"""[plugin] 학습한 FF(Model A)를 KETI 시뮬레이터 컨트롤러 플러그인으로 내보내기.

  <시뮬레이터>/controllers/pgnn_ff.py               플러그인 (PGNN-FF = FFPID + DAC 주입 FF + S자 프로파일,
                                                    PGNN-FF (RPC) = RPC + 같은 FF + 속도 지령 FF, Kick 기본 꺼짐)
  <시뮬레이터>/controllers/pgnn_ff_models/*.json    모델 (가중치, 특징 설정, 학습 플랜트 요약)
  <시뮬레이터>/settings/pgnn_af_plant.json          학습한 플랜트·PID 와 같은 화면 설정 (설정 열기)
  <시뮬레이터>/settings/pgnn_af_plant_rpc.json      같은 플랜트, RPC 비교 슬롯

내보낸 뒤 플러그인을 시뮬레이터 엔진으로 직접 돌려, 저장소의 평가(inj_post)와 같은 결과가 나오는지 확인합니다.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

from ..config import results_dir, save_json
from ..ff.apply import FFModel
from ..reference.profiles import scurve_move
from ..sim_bridge.servo_bridge import ServoSim, resolve_sim_dir

PLUGIN_SRC = Path(__file__).resolve().parents[1] / "sim_plugin" / "pgnn_ff.py"
EXPORT = {                                   # 파일 이름 : (저장소 경로, 설명)
    "pgnn": (("models", "ff_pgnn.npz"), "PGNN (물리 + NN, γ*)"),
    "pgnn_g0": (("models", "ff_pgnn_g0.npz"), "PGNN γ=0"),
    "phys": (("physics", "ff_phys.npz"), "물리 모델만 (LS θ*)"),
    "nn": (("models", "ff_nn.npz"), "블랙박스 NN (비교용)"),
    "pinn": (("models", "ff_pinn.npz"), "PINN (비교용)"),
}
PLANT_KEYS = ("control_freq", "m_g", "kf", "dac_fs", "current_limit_mA", "stroke_um", "gravity_gain", "friction_en",
              "fric_model", "Fs_mN", "Fk_mN", "b", "spring_map_en", "coil_flux_en", "coil_flux_pos", "coil_flux_bot",
              "coil_flux_top", "flux_comp_ratio", "delay_smp", "sensor_lpf", "mode2_en", "hall_nonlin")


def _plain(v):
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def model_json(ff: FFModel, desc: str, cfg: dict, sim: ServoSim) -> dict:
    m, th = ff.model, ff.theta
    if ff.kind != "A":
        raise ValueError(f"{ff.name}: Model A 만 내보낼 수 있습니다 (kind={ff.kind})")
    if m.x_zero is not None:
        raise ValueError(f"{ff.name}: x_zero 가 있는 모델은 지원하지 않습니다")
    W1 = th[m.sl_W1].reshape(m.n_h, m.n_in) if m.n_h else np.zeros((0, 0))
    return dict(
        name=ff.name, desc=desc, kind="A", source="pgnn_af",
        Ts_ms=float(ff.meta["Ts_ms"]), d=int(ff.meta["d"]), lpf_a=float(ff.meta["lpf_a"]),
        sign_mode=ff.meta["sign_mode"], v_s=float(ff.meta["v_s"]), extra_sgn_cos=bool(ff.meta.get("extra_sgn_cos")),
        nn_input=ff.meta.get("nn_input", "feat"),
        phy_names=list(m.phy_names) if m.n_phy else [],
        theta_phy=th[m.sl_phy].tolist(), W1=W1.tolist(), B1=th[m.sl_B1].tolist(), W2=th[m.sl_W2].tolist(),
        B2=th[m.sl_B2].tolist(),
        mu=None if ff.mu is None else ff.mu.tolist(), sigma=None if ff.sigma is None else ff.sigma.tolist(),
        speed_classes={k: [float(x) for x in v] for k, v in cfg["reference"]["speed_classes"].items()},
        train_pos=[float(x) for x in cfg["dataset"]["train_pos"]],
        plant={k: _plain(sim.c[k]) for k in PLANT_KEYS if k in sim.c},
    )


def settings_json(sim: ServoSim, idx: dict, ctrl_name: str) -> dict:
    """시뮬레이터 [설정 열기] 형식: 학습 플랜트 + 슬롯 A~F."""
    core = sim.core
    common = {k: _plain(sim.c[k]) for k in core.defaults_of(core.COMMON_GROUPS)}
    common["comp_cfg"] = {}
    servo = {k: _plain(sim.c[k]) for k in core.servo_defaults()}
    pid = {k: _plain(v) for k, v in sim.p.items()}

    def ff_slot(name, model, en=True, ff_en=True):
        vals = dict(pid, ff_model=idx.get(model, 0), ff_en=ff_en, ff_gain=100, ref_mode=0, speed=1, posture=0,
                    theta_fix=0.0)
        return dict(enabled=en, name=name, ctrl=ctrl_name, values={ctrl_name: vals}, servo=servo, servo_open=False)

    slots = [ff_slot("PID (프로파일, FF 없음)", "pgnn", ff_en=False),
             ff_slot("PID + PGNN FF", "pgnn"),
             ff_slot("PID + 물리 FF", "phys"),
             ff_slot("PID + NN FF", "nn", en=False),
             ff_slot("PID + PINN FF", "pinn", en=False),
             dict(enabled=False, name="FFPID (스텝 그대로)", ctrl="FFPID", values={"FFPID": pid}, servo=servo,
                  servo_open=False)]
    return dict(common=common, slots=slots)


def settings_json_rpc(sim: ServoSim, idx: dict, ctrl_name: str, rpc_params: dict, pid_ctrl: str) -> dict:
    """RPC 비교용 화면 설정: 같은 학습 플랜트 + RPC 슬롯 (RPC 게인은 RPC 기본값) + FFPID 비교 슬롯."""
    base = settings_json(sim, idx, pid_ctrl)
    servo = base["slots"][0]["servo"]
    rp = {k: _plain(v) for k, v in rpc_params.items()}

    def slot(name, model, ff_en=True, vff_en=True, en=True):
        vals = dict(rp, kick_gain=0, ff_model=idx.get(model, 0), ff_en=ff_en, vff_en=vff_en, ff_gain=100, ref_mode=0,
                    speed=1, posture=0, theta_fix=0.0)
        return dict(enabled=en, name=name, ctrl=ctrl_name, values={ctrl_name: vals}, servo=servo, servo_open=False)

    slots = [slot("RPC (프로파일, FF 없음)", "pgnn", ff_en=False, vff_en=False),
             slot("RPC + PGNN FF + 속도 FF", "pgnn"),
             slot("RPC + PGNN FF (속도 FF 없음)", "pgnn", vff_en=False),
             base["slots"][0] | dict(name="FFPID (프로파일, FF 없음)"),          # FFPID 비교 (PGNN-FF, FF 끔)
             base["slots"][1] | dict(name="FFPID + PGNN FF"),
             dict(enabled=True, name="RPC (스텝 그대로, Kick 켬)", ctrl="RPC", values={"RPC": rp}, servo=servo,
                  servo_open=False)]
    return dict(common=base["common"], slots=slots)


def load_plugin(ctrl_dir: Path):
    """시뮬레이터 ui/plugins.py 와 같은 방식으로 읽기."""
    spec = importlib.util.spec_from_file_location("ctrl_pgnn_ff", ctrl_dir / "pgnn_ff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify(sim: ServoSim, mod, ff: FFModel, idx: int, cfg: dict, amp=3000.0, theta=45.0, cls="mid") -> dict:
    """같은 스텝을 (1) 플러그인, (2) 저장소 평가 방식 (프로파일 r + inj_post) 으로 돌려 비교."""
    core = sim.core
    Ts = sim.Ts_ms
    n0, n1 = int(5 / Ts), int(25 / Ts)
    T = np.r_[np.zeros(n0), np.full(n1, amp)]
    th = np.full(len(T), theta)
    c = dict(sim.c, theta_deg=theta, theta_step_deg=0.0)
    base = dict(sim.p, ff_model=idx, ff_gain=100, ref_mode=0, speed=["slow", "mid", "fast", "vfast"].index(cls),
                posture=1, theta_fix=theta)
    out = {}
    for name, en in (("plugin_ff_off", False), ("plugin_ff_on", True)):
        o = core.run_loop(c, mod.PGNNFF, dict(base, ff_en=en), [int(v) for v in T], th, x0_code=0.0)
        out[name] = o
    P = mod.FFNet(json.loads(json.dumps(model_json(ff, "", cfg, sim)))).preview
    v, a, j = cfg["reference"]["speed_classes"][cls]
    mv = scurve_move(0.0, amp, v, a, j, Ts)
    r = np.r_[np.zeros(n0 + P), mv[1:]]
    r = np.r_[r, np.full(max(len(T) - len(r), 0), amp)][: len(T)]
    u = np.clip(ff.u_ff(r, theta), -sim.dac_limit, sim.dac_limit)
    o_ref = core.run_loop(c, sim.PID, sim.p, [int(v) for v in np.round(r)], th, inj=np.round(u), x0_code=0.0)
    ff_plug = np.asarray(out["plugin_ff_on"]["mon"]["ff_out"], float) if isinstance(out["plugin_ff_on"].get("mon"), dict) \
        else None
    res = {}
    for name, o in (("plugin_ff_off", out["plugin_ff_off"]), ("plugin_ff_on", out["plugin_ff_on"]), ("repo_inj_post", o_ref)):
        fb = np.asarray(o["fb"], float)
        res[name] = dict(MAE_vs_r=float(np.mean(np.abs(r - fb))), max_err_vs_r=float(np.max(np.abs(r - fb))))
    res["fb_max_diff_plugin_vs_repo"] = float(np.max(np.abs(np.asarray(out["plugin_ff_on"]["fb"], float)
                                                        - np.asarray(o_ref["fb"], float))))
    if ff_plug is not None and len(ff_plug) == len(u):
        res["ff_max_diff_plugin_vs_repo"] = float(np.max(np.abs(ff_plug - np.round(u))))
    res["test"] = dict(step=f"0 → {amp:g} code", theta_deg=theta, speed=cls, preview_samples=P)
    return res


def verify_rpc(sim: ServoSim, mod, ff: FFModel, idx: int, cfg: dict, amp=3000.0, theta=45.0, cls="mid") -> dict:
    """PGNN-FF (RPC): 플러그인 ↔ RPC 에 (r + 속도 FF 앞당김) 목표와 inj_post 를 직접 준 것. FF·속도 FF 끔/켬 4 가지."""
    core = sim.core
    R, VK = mod.PGNNFF_RPC, mod.vel_kick.Vel_Kick
    Ts = sim.Ts_ms
    n0, n1 = int(5 / Ts), int(25 / Ts)
    T = np.r_[np.zeros(n0), np.full(n1, amp)]
    th = np.full(len(T), theta)
    c = dict(sim.c, theta_deg=theta, theta_step_deg=0.0)
    pr = {p[0]: p[3] for p in R.PARAMS}
    base = dict(pr, ff_model=idx, ff_gain=100, ref_mode=0, speed=["slow", "mid", "fast", "vfast"].index(cls),
                posture=1, theta_fix=theta)
    kp = pr["loop_gain"] / 4096 * pr["pos_pgain"] / 2048
    lead_k = (pr["vel_fb_gain"] / 16) / kp
    res = {}
    for name, en, vff in (("off", False, False), ("ff", True, False), ("vff", False, True), ("ff_vff", True, True)):
        o = core.run_loop(c, R, dict(base, ff_en=en, vff_en=vff), [int(v) for v in T], th, x0_code=0.0)
        r = np.asarray(o["mon"]["ref"], float)                             # 플러그인이 쓴 r (3 샘플 지연 포함)
        u = np.clip(ff.u_ff(r, theta), -sim.dac_limit, sim.dac_limit)
        tgt = r + lead_k * (r - np.r_[r[0], r[:-1]]) if vff else r
        o_ref = core.run_loop(c, VK, pr, [int(v) for v in np.round(tgt)], th, inj=np.round(u) if en else None,
                              x0_code=0.0)
        fb = np.asarray(o["fb"], float)
        res[name] = dict(MAE_vs_r=float(np.mean(np.abs(r - fb))), max_err_vs_r=float(np.max(np.abs(r - fb))),
                         fb_max_diff_plugin_vs_repo=float(np.max(np.abs(fb - np.asarray(o_ref["fb"], float)))))
    res["test"] = dict(step=f"0 → {amp:g} code", theta_deg=theta, speed=cls, kick_gain=int(pr["kick_gain"]),
                       lead_k=lead_k)
    return res


def run(cfg: dict, verbose: bool = True, sim_dir: str | None = None) -> dict:
    sim_root = resolve_sim_dir(sim_dir or cfg["sim"].get("dir"))
    ctrl = sim_root / "controllers"
    mdir = ctrl / "pgnn_ff_models"
    mdir.mkdir(parents=True, exist_ok=True)
    sim = ServoSim(cfg)
    written, models = [], {}
    for name, (rel, desc) in EXPORT.items():
        p = results_dir(cfg, *rel[:-1]) / rel[-1]
        if not p.exists():
            if verbose:
                print(f"[plugin] 건너뜀 (없음): {p}")
            continue
        ff = FFModel.load(p)
        js = model_json(ff, desc, cfg, sim)
        (mdir / f"{name}.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
        written.append(name)
        models[name] = ff
    if not written:
        raise FileNotFoundError("내보낼 모델이 없습니다. 먼저 uv run pgnn-af all (또는 physics, train) 을 실행하세요.")
    shutil.copyfile(PLUGIN_SRC, ctrl / "pgnn_ff.py")
    names = sorted(p.stem for p in mdir.glob("*.json"))              # 플러그인의 choice 순서와 같음
    idx = {n: i for i, n in enumerate(names)}
    mod = load_plugin(ctrl)
    sdir = sim_root / "settings"
    sdir.mkdir(exist_ok=True)
    sp = sdir / "pgnn_af_plant.json"
    sp.write_text(json.dumps(settings_json(sim, idx, mod.PGNNFF.NAME), ensure_ascii=False, indent=2), encoding="utf-8")
    has_rpc = hasattr(mod, "PGNNFF_RPC")
    sp_rpc = sdir / "pgnn_af_plant_rpc.json"
    if has_rpc:
        rpc_p = {p[0]: p[3] for p in mod.vel_kick.Vel_Kick.PARAMS}
        sp_rpc.write_text(json.dumps(settings_json_rpc(sim, idx, mod.PGNNFF_RPC.NAME, rpc_p, mod.PGNNFF.NAME), ensure_ascii=False,
                                     indent=2), encoding="utf-8")
    if verbose:
        print(f"[plugin] 플러그인 → {ctrl / 'pgnn_ff.py'}")
        print(f"[plugin] 모델 {written} → {mdir}")
        print(f"[plugin] 화면 설정 → {sp}" + (f", {sp_rpc.name}" if has_rpc else "  (RPC 없음: PGNN-FF (RPC) 생략)"))
    chk = {}
    for name in [n for n in ("pgnn", "phys") if n in models]:
        chk[name] = verify(sim, mod, models[name], idx[name], cfg)
        if verbose:
            c = chk[name]
            print(f"[plugin] 확인 {name:5s} ({c['test']['step']}, θ={c['test']['theta_deg']:g}°, {c['test']['speed']}): "
                  f"MAE FF 끔 {c['plugin_ff_off']['MAE_vs_r']:.2f} → 켬 {c['plugin_ff_on']['MAE_vs_r']:.2f} code"
                  f"  (저장소 평가 {c['repo_inj_post']['MAE_vs_r']:.2f},"
                  f" Feedback 최대 차 {c['fb_max_diff_plugin_vs_repo']:.3g})")
    if has_rpc and "pgnn" in models:
        chk["rpc_pgnn"] = c = verify_rpc(sim, mod, models["pgnn"], idx["pgnn"], cfg)
        if verbose:
            print(f"[plugin] 확인 RPC pgnn ({c['test']['step']}, Kick {c['test']['kick_gain']}): MAE FF 끔 "
                  f"{c['off']['MAE_vs_r']:.2f} → FF {c['ff']['MAE_vs_r']:.2f} → FF + 속도 FF {c['ff_vff']['MAE_vs_r']:.2f} code"
                  f"  (Feedback 최대 차 {max(c[k]['fb_max_diff_plugin_vs_repo'] for k in ('off', 'ff', 'vff', 'ff_vff')):.3g})")
    summary = dict(sim_dir=str(sim_root), plugin=str(ctrl / "pgnn_ff.py"), models=written, settings=str(sp),
                   settings_rpc=str(sp_rpc) if has_rpc else None, check=chk)
    save_json(results_dir(cfg, "plugin") / "plugin.json", summary)
    return summary
