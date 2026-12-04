"""ISS 보장 (논문 4장; 계획서 7장).

상태공간 (식 40):  φ_u(k+1) = A(θ_u) φ_u(k) + B (θ_rᵀφ_r + f_NN(φ_r, φ_u)),   A = 동반행렬 (첫 행 θ_uᵀ)
Theorem 4.1:  A Schur, P − AᵀPA = Q ≻ 0,  K_uᵀK_u < (1−β)λ_min(Q)/c_β  ⇒ ISS
c_β = Bᵀ P (I + AAᵀP/(β λ_min(Q))) B   (식 46),  β* 는 식 (48)
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize_scalar


def companion(theta_u) -> np.ndarray:
    th = np.asarray(theta_u, float).ravel()
    n = len(th)
    A = np.zeros((n, n))
    if n:
        A[0, :] = th
        A[1:, :-1] = np.eye(n - 1)
    return A


def spectral_radius(A) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(A)))) if A.size else 0.0


def lyapunov_P(A, Q=None) -> np.ndarray:
    """AᵀPA − P + Q = 0  (scipy 는 a X aᴴ − X + q = 0 을 풀므로 a = Aᵀ)."""
    Q = np.eye(len(A)) if Q is None else Q
    P = solve_discrete_lyapunov(A.T, Q)
    return 0.5 * (P + P.T)


def _e1(n):
    B = np.zeros(n)
    B[0] = 1.0
    return B


def c_beta(A, P, Q, beta) -> float:
    lam = float(np.linalg.eigvalsh(Q).min())
    B = _e1(len(A))
    return float(B @ P @ (np.eye(len(A)) + A @ A.T @ P / (beta * lam)) @ B)


def iss_rhs(A, P, Q, beta) -> float:
    lam = float(np.linalg.eigvalsh(Q).min())
    return (1.0 - beta) * lam / c_beta(A, P, Q, beta)


def beta_eq48(A, P, Q) -> float:
    lam = float(np.linalg.eigvalsh(Q).min())
    B = _e1(len(A))
    s = float(B @ P @ B)
    t = float(B @ P @ A @ A.T @ P @ B)
    if t <= 0:
        return 1e-6
    return (-t + np.sqrt(t * (t + s * lam))) / (lam * s)


def beta_opt(A, P, Q):
    """(β*, b*) = argmax_β (1−β)λ_min/c_β.  1 차원 탐색, 식 (48) 과 교차검증."""
    res = minimize_scalar(lambda b: -iss_rhs(A, P, Q, b), bounds=(1e-9, 1 - 1e-9), method="bounded",
                          options=dict(xatol=1e-12))
    return float(res.x), float(-res.fun)


def certificate(theta_u, K_u=None, Q=None) -> dict:
    """Theorem 4.1 확인 결과 (dict)."""
    theta_u = np.asarray(theta_u, float).ravel()
    n = len(theta_u)
    if n == 0:
        return dict(n=0, schur=True, rho=0.0, iss=True, note="과거 입력 없음 (n_b = 1): 정적 사상이라 ISS 자명")
    A = companion(theta_u)
    rho = spectral_radius(A)
    out = dict(n=n, rho=rho, schur=rho < 1.0, eig_abs=np.abs(np.linalg.eigvals(A)))
    if not out["schur"]:
        out.update(iss=False, note="A(θ_u) 가 Schur 가 아님 (Assumption 4.2 위반)")
        return out
    Q = np.eye(n) if Q is None else Q
    P = lyapunov_P(A, Q)
    b, bound = beta_opt(A, P, Q)
    b48 = beta_eq48(A, P, Q)
    KtK = float(np.dot(K_u, K_u)) if K_u is not None and len(K_u) else 0.0
    out.update(P_min=float(np.linalg.eigvalsh(P).min()), P_max=float(np.linalg.eigvalsh(P).max()),
               beta=b, beta_eq48=float(b48), bound=bound, bound_eq48=iss_rhs(A, P, Q, b48), KtK=KtK,
               iss=KtK < bound)
    return out


def make_projector(model, u_cols, sigma_u, b_star: float, margin: float = 0.95):
    """Lemma 4.1 사영: ‖K_u‖² ≤ margin·b*.  K_u = |W₂||W₁[:, u]|/σ_u 는 W₁ 의 u 열에 선형 → 열 배율로 정확히 사영."""
    u_cols = np.asarray(u_cols, int)
    sig = np.asarray(sigma_u, float)
    lim = margin * b_star

    def proj(th):
        if model.n_h == 0 or len(u_cols) == 0:
            return th
        W1 = th[model.sl_W1].reshape(model.n_h, model.n_in).copy()
        K = (np.abs(th[model.sl_W2]) @ np.abs(W1[:, u_cols])) / sig
        s2 = float(K @ K)
        if s2 > lim:
            W1[:, u_cols] *= np.sqrt(lim / s2)
            th = th.copy()
            th[model.sl_W1] = W1.ravel()
        return th

    return proj


def output_bound_c5(theta_u, theta_r, K_r, K_u, sup_phi_r: float, Q=None, grid=None) -> dict:
    """부록 C (C.5) 에서 유도한 limsup |u_ff| 상한 (계획서 7.4).  β₁, β₂ 는 격자 탐색으로 최소화."""
    A = companion(theta_u)
    n = len(A)
    Q = np.eye(n) if Q is None else Q
    P = lyapunov_P(A, Q)
    beta, _ = beta_opt(A, P, Q)
    cb = c_beta(A, P, Q, beta)
    lam = float(np.linalg.eigvalsh(Q).min())
    pmin, pmax = float(np.linalg.eigvalsh(P).min()), float(np.linalg.eigvalsh(P).max())
    Kr = np.asarray(K_r, float)
    tr = np.asarray(theta_r, float)
    ku2 = float(np.dot(K_u, K_u)) if K_u is not None and len(K_u) else 0.0
    grid = np.logspace(-3, 3, 61) if grid is None else grid
    U = np.column_stack([Kr, tr])
    G = U.T @ U
    best = dict(bound=np.inf)
    for b1 in grid:
        for b2 in grid:
            m1 = (1 - beta) * lam - cb * (1 + b1) * (1 + b2) * ku2
            if m1 <= 0:
                continue
            D = np.diag([cb * (1 + b1) * (1 + 1 / b2), cb * (1 + 1 / b1)])
            Ds = np.sqrt(D)
            m2 = float(np.linalg.eigvalsh(Ds @ G @ Ds).max())
            bound = sup_phi_r * np.sqrt(pmax * m2 / (pmin * m1))
            if bound < best["bound"]:
                best = dict(bound=float(bound), beta1=float(b1), beta2=float(b2), lam_min_M1=m1, lam_max_M2=m2)
    best.update(beta=beta, c_beta=cb, P_min=pmin, P_max=pmax)
    return best


def l1_gain_bound(theta_u, n_imp: int = 20000) -> float:
    """선형 재귀 u(k) = θ_uᵀ[u(k−1)…] + w(k) 의 ℓ1 이득 ‖h‖₁ (K_u = 0 일 때 |u_ff| ≤ ‖h‖₁ sup|w|)."""
    th = np.asarray(theta_u, float).ravel()
    n = len(th)
    if n == 0:
        return 1.0
    h = np.zeros(n_imp)
    buf = np.zeros(n)
    for k in range(n_imp):
        v = (1.0 if k == 0 else 0.0) + th @ buf
        h[k] = v
        buf = np.roll(buf, 1)
        buf[0] = v
        if k > 200 and abs(v) < 1e-14 * max(np.abs(h[:k]).max(), 1e-300):
            break
    return float(np.abs(h).sum())
