"""PGNN 모델·초기화·학습 (계획서 12장: Jacobian, Prop. 3.1, Prop. 3.2)."""
import numpy as np

from pgnn_af.loss.costs import Block, Objective, data_block, mse
from pgnn_af.model.init import optimal_theta_L
from pgnn_af.model.pgnn import PGNN
from pgnn_af.physics.identify import ls_fit
from pgnn_af.train.hparams import lambda_phy_eq38
from pgnn_af.train.lm import levenberg_marquardt
from pgnn_af.train.trainer import TrainSpec, train


def _fd_jac(model, th, T, X, h=1e-6):
    J = np.zeros((len(X), model.p))
    for i in range(model.p):
        e = np.zeros(model.p)
        e[i] = h
        J[:, i] = (model.predict(th + e, T, X) - model.predict(th - e, T, X)) / (2 * h)
    return J


def test_jacobian_matches_finite_difference():
    rng = np.random.default_rng(0)
    T = rng.normal(size=(40, 3))
    X = rng.normal(size=(40, 4))
    for kw in (dict(), dict(out_bias=True), dict(x_zero=rng.normal(size=4))):
        m = PGNN(3, 4, 5, **kw)
        th = rng.normal(size=m.p)
        assert np.allclose(m.jacobian(th, T, X), _fd_jac(m, th, T, X), atol=1e-6)


def test_x_zero_gives_zero_nn_output():
    rng = np.random.default_rng(1)
    x0 = rng.normal(size=3)
    m = PGNN(0, 3, 6, x_zero=x0)
    th = rng.normal(size=m.p)
    assert abs(m.nn_out(th, x0[None, :])[0]) < 1e-12


def _teacher(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 3))
    T = np.column_stack([X[:, 0], X[:, 1], np.ones(n)])
    th_true = np.array([2.0, -1.0, 0.5])
    g = 0.6 * np.tanh(2 * X[:, 0] * X[:, 2]) + 0.3 * np.sin(3 * X[:, 1])
    u = T @ th_true + g
    return T, X, u


def test_prop32_optimal_init_never_worse_than_physics():
    T, X, u = _teacher()
    th_star, _ = ls_fit(T, u)
    rng = np.random.default_rng(3)
    for lam_nn in (0.0, 1e-3):
        m = PGNN(3, 3, 8)
        lam = np.full(m.p, lam_nn)
        lam[m.sl_phy] = lambda_phy_eq38(th_star, ls_fit(T, u)[1]["mse"])
        tb = np.zeros(m.p)
        tb[m.sl_phy] = th_star
        obj = Objective(m, [data_block("data", T, X, u)], lam, tb)
        for _ in range(5):
            th = m.init_random(rng)
            th_bar = th.copy()
            th_bar[m.idx_L] = tb[m.idx_L]
            th0, _ = optimal_theta_L(m, th, obj)
            assert obj.cost(th0) <= obj.cost(th_bar) + 1e-12                       # 식 (30)
            blk = obj.blocks[0]
            assert mse(m, th0, blk) <= mse(m, th_bar, blk) + 1e-12                # 식 (32), Λ = 0


def test_prop31_physics_params_stay_near_lstsq():
    T, X, u = _teacher()
    th_star, info = ls_fit(T, u)
    m = PGNN(3, 3, 12)
    lam = np.zeros(m.p)                                                            # Λ_NN = 0
    lam[m.sl_phy] = lambda_phy_eq38(th_star, info["mse"])                          # Λ_phy full rank
    tb = np.zeros(m.p)
    tb[m.sl_phy] = th_star
    obj = Objective(m, [data_block("data", T, X, u)], lam, tb)
    res = train(m, obj, None, TrainSpec(restarts=2, max_epochs=150, patience=0, seed=0), theta_phy0=th_star)
    tp = res.theta[m.sl_phy]
    assert np.all(np.abs(tp - th_star) <= 0.05 * np.abs(th_star) + 0.02)
    assert mse(m, res.theta, obj.blocks[0]) < 0.1 * info["mse"]


def test_lm_decreases_and_respects_fixed():
    T, X, u = _teacher(800)
    m = PGNN(3, 3, 4)
    fixed = np.zeros(m.p, bool)
    fixed[m.idx_phy[2]] = True
    tb = np.zeros(m.p)
    tb[m.idx_phy[2]] = 0.123
    obj = Objective(m, [data_block("data", T, X, u)], np.zeros(m.p), tb, fixed)
    th = m.init_random(np.random.default_rng(0))
    th[fixed] = 0.123
    V0 = obj.cost(th)
    th2, hist = levenberg_marquardt(obj, th, 30, None, 0)
    assert obj.cost(th2) < V0 and th2[m.idx_phy[2]] == 0.123
    assert all(hist[i + 1]["V"] <= hist[i]["V"] for i in range(len(hist) - 1))


def test_lambda_phy_guard():
    lam = lambda_phy_eq38(np.array([2.0, 1e-15]), 4.0, 1.0, se=np.array([0.1, 0.1]))
    assert np.all(np.isfinite(lam)) and np.isclose(lam[0], np.sqrt(4.0 / 2) / 2.0)
    assert np.isclose(lam[1], np.sqrt(4.0 / 2) / 0.3)


def test_extra_blocks_weighting():
    T, X, u = _teacher(500)
    m = PGNN(3, 3, 3)
    th = m.init_random(np.random.default_rng(0))
    b1 = data_block("data", T, X, u)
    b2 = Block("phy_E", T[:100], X[:100], u[:100], 0.5 / 100)
    obj = Objective(m, [b1, b2])
    p = obj.parts(th)
    assert np.isclose(p["total"], p["data"] + p["phy_E"] + p["reg"])
    assert np.isclose(p["data"], mse(m, th, b1))
