"""PGNN (논문 식 (17)) — 물리 레이어 + 은닉층 1 개 tanh NN.

    û(θ, φ) = T_phy(φ)·θ_phy + W₂ tanh(W₁ x + B₁) (+ B₂),   x = (T(φ) − μ)/σ

L = 1 이므로 Jacobian 을 해석적으로 계산합니다 (numpy, float64).
x_zero 를 주면 f_NN(x_zero) = 0 이 되도록 출력을 이동합니다 (Assumption 4.1, Model B ISS).
n_phy = 0 이면 블랙박스 NN (식 13), n_hidden = 0 이면 물리 모델만 (식 12).
"""
from __future__ import annotations

import numpy as np


class PGNN:
    def __init__(self, n_phy: int, n_in: int, n_hidden: int, out_bias: bool = False, x_zero=None,
                 phy_names=None):
        self.n_phy, self.n_in, self.n_h = int(n_phy), int(n_in), int(n_hidden)
        self.out_bias = bool(out_bias)
        self.x_zero = None if x_zero is None else np.asarray(x_zero, float).ravel()
        self.phy_names = list(phy_names) if phy_names else [f"phy{i}" for i in range(self.n_phy)]
        o = 0

        def take(n):
            nonlocal o
            s = slice(o, o + n)
            o += n
            return s

        self.sl_phy = take(self.n_phy)
        self.sl_W1 = take(self.n_h * self.n_in)
        self.sl_B1 = take(self.n_h)
        self.sl_W2 = take(self.n_h)
        self.sl_B2 = take(1 if self.out_bias else 0)
        self.p = o

    # ---------------------------------------------------------------- 인덱스
    @staticmethod
    def _r(s: slice) -> np.ndarray:
        return np.arange(s.start, s.stop)

    @property
    def idx_phy(self):
        return self._r(self.sl_phy)

    @property
    def idx_W2(self):
        return self._r(self.sl_W2)

    @property
    def idx_B2(self):
        return self._r(self.sl_B2)

    @property
    def idx_NL(self):                                    # 은닉층 (θ_NL)
        return np.concatenate([self._r(self.sl_W1), self._r(self.sl_B1)])

    @property
    def idx_L(self):                                     # 출력에 선형인 파라미터 (θ_L, 식 26)
        return np.concatenate([self.idx_W2, self.idx_B2, self.idx_phy])

    @property
    def idx_NN(self):
        return np.concatenate([self.idx_NL, self.idx_W2, self.idx_B2])

    # ---------------------------------------------------------------- 계산
    def W1(self, th):
        return th[self.sl_W1].reshape(self.n_h, self.n_in)

    def hidden(self, th, X) -> np.ndarray:
        if self.n_h == 0:
            return np.zeros((len(X) if X is not None else 0, 0))
        W1, B1 = self.W1(th), th[self.sl_B1]
        H = np.tanh(X @ W1.T + B1)
        if self.x_zero is not None:
            H = H - np.tanh(self.x_zero @ W1.T + B1)
        return H

    def nn_out(self, th, X) -> np.ndarray:
        if self.n_h == 0:
            n = len(X) if X is not None else 0
            out = np.zeros(n)
        else:
            out = self.hidden(th, X) @ th[self.sl_W2]
        if self.out_bias:
            out = out + th[self.sl_B2][0]
        return out

    def phy_out(self, th, T) -> np.ndarray:
        return T @ th[self.sl_phy] if self.n_phy else 0.0

    def predict(self, th, T, X) -> np.ndarray:
        if self.n_phy and self.n_h == 0 and not self.out_bias:
            return T @ th[self.sl_phy]
        return self.phy_out(th, T) + self.nn_out(th, X)

    def jacobian(self, th, T, X) -> np.ndarray:
        N = len(T) if T is not None else len(X)
        J = np.zeros((N, self.p))
        if self.n_phy:
            J[:, self.sl_phy] = T
        if self.n_h:
            W1, B1, W2 = self.W1(th), th[self.sl_B1], th[self.sl_W2]
            Th = np.tanh(X @ W1.T + B1)
            SW = (1.0 - Th * Th) * W2                     # ∂û/∂z_j
            JW1 = SW[:, :, None] * X[:, None, :]
            JB1 = SW
            H = Th
            if self.x_zero is not None:
                t0 = np.tanh(self.x_zero @ W1.T + B1)
                S0W = (1.0 - t0 * t0) * W2
                JW1 = JW1 - (S0W[:, None] * self.x_zero[None, :])[None]
                JB1 = JB1 - S0W
                H = Th - t0
            J[:, self.sl_W1] = JW1.reshape(N, -1)
            J[:, self.sl_B1] = JB1
            J[:, self.sl_W2] = H
        if self.out_bias:
            J[:, self.sl_B2] = 1.0
        return J

    def init_random(self, rng) -> np.ndarray:
        """Glorot 균등 (입력은 정규화되어 있다고 가정). W₂ 는 0 (식 28 로 채움)."""
        th = np.zeros(self.p)
        if self.n_h:
            lim = np.sqrt(6.0 / (self.n_in + self.n_h))
            th[self.sl_W1] = rng.uniform(-lim, lim, self.n_h * self.n_in)
            th[self.sl_B1] = rng.normal(0.0, 0.1, self.n_h)
        return th

    def lipschitz_K(self, th, sigma=None) -> np.ndarray:
        """식 (44): Kᵀ = |W₂| |W₁| (tanh' ≤ 1), 원래 단위 입력 기준이면 diag(1/σ)."""
        if self.n_h == 0:
            return np.zeros(self.n_in)
        K = np.abs(th[self.sl_W2]) @ np.abs(self.W1(th))
        return K / np.asarray(sigma, float) if sigma is not None else K

    def spec(self) -> dict:
        return dict(n_phy=self.n_phy, n_in=self.n_in, n_hidden=self.n_h, out_bias=self.out_bias,
                    x_zero=None if self.x_zero is None else self.x_zero.tolist(), phy_names=self.phy_names)

    @classmethod
    def from_spec(cls, s: dict) -> "PGNN":
        return cls(s["n_phy"], s["n_in"], s["n_hidden"], s["out_bias"], s.get("x_zero"), s.get("phy_names"))
