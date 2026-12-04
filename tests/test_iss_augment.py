"""ISS·NMP·Algorithm 1 (계획서 12장)."""
import numpy as np

from pgnn_af.augment.algorithm1 import design_ZE
from pgnn_af.model.pgnn import PGNN
from pgnn_af.physics.identify import ls_fit
from pgnn_af.physics.model_b import rows_b
from pgnn_af.sim_bridge import nmp_plant
from pgnn_af.stability import iss, nmp


def test_lyapunov_and_beta():
    th = np.array([0.5, -0.2, 0.1])
    A = iss.companion(th)
    assert iss.spectral_radius(A) < 1
    P = iss.lyapunov_P(A)
    assert np.allclose(A.T @ P @ A - P + np.eye(3), 0, atol=1e-10)
    assert np.linalg.eigvalsh(P).min() > 0
    b, bound = iss.beta_opt(A, P, np.eye(3))
    b48 = iss.beta_eq48(A, P, np.eye(3))
    assert abs(b - b48) < 1e-4
    assert np.isclose(bound, iss.iss_rhs(A, P, np.eye(3), b48), rtol=1e-6)


def test_projection_enforces_bound_and_boundedness():
    rng = np.random.default_rng(0)
    th_u = np.array([0.6, -0.1])
    cert0 = iss.certificate(th_u)
    m = PGNN(0, 5, 8)
    th = m.init_random(rng)
    th[m.sl_W2] = rng.normal(0, 30, 8)                       # 일부러 큰 이득
    sig = np.ones(5)
    u_cols = np.array([3, 4])
    proj = iss.make_projector(m, u_cols, sig[u_cols], cert0["bound"], 0.95)
    th2 = proj(th)
    K = m.lipschitz_K(th2, sig)[u_cols]
    assert K @ K <= 0.95 * cert0["bound"] + 1e-12
    cert = iss.certificate(th_u, K)
    assert cert["iss"]
    # 유한 입력 → 유한 출력
    buf = np.zeros(2)
    umax = 0
    for k in range(20000):
        x = np.concatenate([rng.uniform(-1, 1, 3), buf])
        v = th_u @ buf + m.nn_out(th2, x[None])[0] + rng.uniform(-1, 1)
        buf = np.array([v, buf[0]])
        umax = max(umax, abs(v))
    assert np.isfinite(umax) and umax < 1e4


def test_unconstrained_counterexample_can_diverge():
    th_u = np.array([0.6, -0.1])
    m = PGNN(0, 2, 1)
    th = np.zeros(m.p)
    th[m.sl_W1] = [5.0, 0.0]
    th[m.sl_W2] = [3.0]                                       # u(k) ≈ 0.6u + 3 tanh(5u) … 원점 불안정
    buf = np.array([1e-3, 0.0])
    for _ in range(200):
        v = th_u @ buf + m.nn_out(th, buf[None])[0]
        buf = np.array([v, buf[0]])
    assert abs(buf[0]) > 1.0                                  # 원점에서 멀어짐 (제약 없으면 보장 없음)
    K = m.lipschitz_K(th)
    assert K @ K > iss.certificate(th_u)["bound"]


def test_stable_factor():
    roots = np.array([1.8, 0.5, -0.3])
    a = np.poly(roots)
    th = -a[1:]
    assert nmp.n_unstable(th) == 1
    ths = nmp.stable_factor(th)
    assert np.allclose(np.sort(np.abs(nmp.eigs(ths))), [0.3, 0.5])


def test_paper_nmp_example_detects_unstable_inverse_and_preview_fixes():
    """논문 5.2: ZOH 이산화 역모델에 불안정 고유값 1 개, 프리뷰 n_pw=20 으로 Schur 회복."""
    rng = np.random.default_rng(0)
    r = nmp_plant.reference(1000.0)
    runs = [nmp_plant.run(r, 1000.0, noise=rng.normal(0, np.sqrt(50.0), len(r))) for _ in range(2)]

    def ident(n_pw, n_u):
        T, u = [], []
        for o in runs:
            rb = rows_b(o["y"], o["u"], 0.0, 1.0, 0, 4, n_pw, n_u, 0, use_sgn=False, use_s=False, use_one=False)
            T.append(rb["T"][rb["valid"]])
            u.append(o["u"][rb["valid"]])
        th, _ = ls_fit(np.concatenate(T), np.concatenate(u))
        return th[rb["idx_u"]]

    th_u = ident(0, 3)
    assert nmp.n_unstable(th_u) == 1
    th_u2 = ident(20, 2)
    assert iss.spectral_radius(iss.companion(th_u2)) < 1


def test_algorithm1_coverage():
    rng = np.random.default_rng(0)
    FN = rng.uniform(0, 0.5, size=(500, 2))
    FC = rng.uniform(0, 1, size=(4000, 2))
    sel, trace = design_ZE(FN, FC, 10000, eps=0.002)
    assert np.all(np.diff(trace) <= 1e-12)                    # max-min 거리 단조 감소
    assert trace[-1] <= 0.002 and len(sel) > 0
    assert np.mean(FC[sel].max(1) > 0.5) > 0.8               # 대부분 데이터 밖에서 선택
    sel2, _ = design_ZE(FN, FN.copy(), 100, eps=1e-9)
    assert len(sel2) == 0
