"""시뮬레이터 플러그인(PGNN-FF)의 한 샘플씩 계산이 저장소의 FF(FFModel.u_ff)와 같은지."""
import json

import numpy as np
import pytest

from pgnn_af.config import load_config, results_dir
from pgnn_af.reference.profiles import scurve_move


@pytest.fixture(scope="module")
def setup():
    try:
        from pgnn_af.sim_bridge.servo_bridge import ServoSim
        sim = ServoSim(load_config())
    except Exception as e:                                   # 시뮬레이터 폴더가 없는 환경
        pytest.skip(f"시뮬레이터 없음: {e}")
    import importlib.util

    from pgnn_af.pipeline import step_plugin
    spec = importlib.util.spec_from_file_location("ctrl_pgnn_ff_test", step_plugin.PLUGIN_SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return sim, mod, step_plugin


def test_scurve_same(setup):
    _, mod, _ = setup
    for D, cls in ((3000.0, (800, 2000, 20000)), (37.0, (200, 500, 5000)), (-6000.0, (2000, 4000, 40000))):
        a = scurve_move(100.0, 100.0 + D, *cls, 0.05)
        b = np.asarray(mod.scurve_move(100.0, 100.0 + D, *cls, 0.05))
        assert a.shape == b.shape
        assert np.max(np.abs(a - b)) < 1e-9


def test_err_r_monitor(setup):
    """오차 패널의 `오차 r − Feedback` 모니터 = (PID 에 준 기준 r) − (그래프의 Feedback). 경계 샘플은 컨트롤러가 안 불릴 수 있어 뺌."""
    sim, mod, _ = setup
    T = [0] * 300 + [1500] * 900 + [-800] * 800
    o = sim.core.run_loop(sim.c, mod.PGNNFF, dict(sim.p, ff_en=False), T, np.zeros(len(T)), x0_code=0.0)
    ref = np.asarray(o["mon"]["ref"], float)
    err = np.asarray(o["mon"]["err_r"], float)
    fb = np.asarray(o["fb"], float)
    r_pid = np.round(ref) if sim.fixed else ref
    assert np.max(np.abs(err - (r_pid - fb))[1:-1]) == 0
    assert np.max(np.abs(err)) < np.max(np.abs(np.asarray(T, float) - fb))   # r 기준 오차가 계단 기준보다 작음


def test_rpc_variant(setup):
    """PGNN-FF (RPC): Kick 기본 0, RPC 에 (r + 속도 FF 앞당김) 목표를 직접 준 것과 Feedback 이 같음."""
    sim, mod, _ = setup
    if not hasattr(mod, "PGNNFF_RPC"):
        pytest.skip("시뮬레이터에 RPC(vel_kick) 없음")
    R, VK = mod.PGNNFF_RPC, mod.vel_kick.Vel_Kick
    pr = {p[0]: p[3] for p in R.PARAMS}
    assert pr["kick_gain"] == 0 and pr["vff_en"] is True
    T = [0] * 200 + [2500] * 1000
    th = np.zeros(len(T))
    lead_k = (pr["vel_fb_gain"] / 16) / (pr["loop_gain"] / 4096 * pr["pos_pgain"] / 2048)
    for vff in (False, True):
        o = sim.core.run_loop(sim.c, R, dict(pr, ff_en=False, vff_en=vff), T, th, x0_code=0.0)
        r = np.asarray(o["mon"]["ref"], float)
        tgt = r + lead_k * (r - np.r_[r[0], r[:-1]]) if vff else r
        o2 = sim.core.run_loop(sim.c, VK, pr, [int(v) for v in np.round(tgt)], th, x0_code=0.0)
        assert np.max(np.abs(np.asarray(o["fb"], float) - np.asarray(o2["fb"], float))) == 0
        err = np.asarray(o["mon"]["err_r"], float)
        assert np.max(np.abs(err - (np.round(r) - np.asarray(o["fb"], float)))[1:-1]) == 0


@pytest.mark.parametrize("name,rel", [("pgnn", ("models", "ff_pgnn.npz")), ("nn", ("models", "ff_nn.npz")),
                                      ("phys", ("physics", "ff_phys.npz"))])
def test_ffnet_matches_repo(setup, name, rel):
    sim, mod, sp = setup
    from pgnn_af.ff.apply import FFModel
    cfg = load_config()
    p = results_dir(cfg, *rel[:-1]) / rel[-1]
    if not p.exists():
        pytest.skip(f"모델 없음: {p}")
    ff = FFModel.load(p)
    net = mod.FFNet(json.loads(json.dumps(sp.model_json(ff, "", cfg, sim))))
    r = np.r_[np.zeros(40), scurve_move(0.0, 2500.0, 800, 2000, 20000, 0.05), np.full(40, 2500.0)]
    theta = 30.0
    u_repo = ff.u_ff(r, theta)
    s = np.sin(np.deg2rad(theta))
    P, H = net.preview, net.history
    rp = np.r_[np.full(H, r[0]), r, np.full(P, r[-1])]
    u_plug = np.array([sum(net.eval(list(rp[k:k + H + P + 1]), s)) for k in range(len(r))])
    assert np.max(np.abs(u_plug - u_repo)) < 1e-6 * max(1.0, np.max(np.abs(u_repo)))


def test_d_ff_monitor(setup, monkeypatch):
    """`FF 추정 외란` = θ_m·a(r) − FF. 학습한 플랜트에서 이동 중에는 d_true(플랜트가 받은 외란) 와 거의 같아야 함."""
    sim, mod, sp = setup
    from pgnn_af.ff.apply import FFModel
    cfg = load_config()
    p = results_dir(cfg, "models") / "ff_pgnn.npz"
    if not p.exists():
        pytest.skip(f"모델 없음: {p}")
    m = json.loads(json.dumps(sp.model_json(FFModel.load(p), "", cfg, sim)))
    monkeypatch.setitem(mod._MODELS, "pgnn", m)
    monkeypatch.setattr(mod, "MODEL_NAMES", ["pgnn"])
    th = 30.0
    T = [0] * 400 + [2000] * 1600
    o = sim.core.run_loop(dict(sim.c, theta_deg=th), mod.PGNNFF, dict(sim.p, ff_model=0), T,
                          np.full(len(T), th), x0_code=0.0)
    d_ff = np.asarray(o["mon"]["d_ff"], float)
    d_true = np.asarray(o["d_true"], float)
    ff = np.asarray(o["mon"]["ff_out"], float)
    assert np.allclose(d_ff[50:350], -ff[50:350], atol=1.0)                  # 정지 : FF 가 가정한 외란 = −FF
    mv = slice(400, 700)                                                       # 이동 구간
    assert np.sqrt(np.mean((d_ff[mv] - d_true[mv]) ** 2)) < 0.1 * np.max(np.abs(d_true[mv]))
