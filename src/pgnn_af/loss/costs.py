"""비용 함수 (논문 식 (10), (14), (15), (18), (19), (35), (36); 계획서 5장).

V(θ) = Σ_b w_b ‖t_b − û(θ, φ_b)‖² + ‖Λ (θ − θ̄)‖²

    데이터 블록     w = 1/N,    t = u                   → V_MSE
    Z^E 블록        w = γ/E,    t = f_phy(θ*, φ^E)      → γ·V_phy (식 36)
    PINN 블록       w = c/N,    t = f_phy(θ*, φ_i)      → c·V_phy (식 15)
    정규화          Λ = diag(Λ_phy, Λ_NN)  (블록 대각 → 식 27 의 교차항 Λ = 0)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Block:
    name: str
    T: np.ndarray | None
    X: np.ndarray | None
    target: np.ndarray
    weight: float

    @property
    def n(self) -> int:
        return len(self.target)


def data_block(name, T, X, u) -> Block:
    return Block(name, T, X, np.asarray(u, float), 1.0 / max(len(u), 1))


class Objective:
    def __init__(self, model, blocks, lam_vec=None, theta_bar=None, fixed=None, chunk: int = 20000):
        self.model = model
        self.blocks = [b for b in blocks if b is not None and b.weight > 0 and b.n > 0]
        p = model.p
        self.lam = np.zeros(p) if lam_vec is None else np.asarray(lam_vec, float)
        self.theta_bar = np.zeros(p) if theta_bar is None else np.asarray(theta_bar, float)
        self.fixed = np.zeros(p, bool) if fixed is None else np.asarray(fixed, bool)
        self.free = ~self.fixed
        self.chunk = int(chunk)

    def _chunks(self, b: Block):
        for s in range(0, b.n, self.chunk):
            sl = slice(s, s + self.chunk)
            yield (b.T[sl] if b.T is not None else None, b.X[sl] if b.X is not None else None, b.target[sl])

    def block_cost(self, th, b: Block) -> float:
        tot = 0.0
        for T, X, t in self._chunks(b):
            r = t - self.model.predict(th, T, X)
            tot += float(r @ r)
        return b.weight * tot

    def reg_cost(self, th) -> float:
        d = self.lam * (th - self.theta_bar)
        return float(d @ d)

    def cost(self, th) -> float:
        return sum(self.block_cost(th, b) for b in self.blocks) + self.reg_cost(th)

    def parts(self, th) -> dict:
        out = {b.name: self.block_cost(th, b) for b in self.blocks}
        out["reg"] = self.reg_cost(th)
        out["total"] = sum(out.values())
        return out

    def gn_system(self, th):
        """Gauss-Newton: H = Σ w JᵀJ + Λ²,  g = −Σ w Jᵀ r + Λ²(θ − θ̄)   (자유 파라미터만)."""
        f = self.free
        pf = int(f.sum())
        H = np.zeros((pf, pf))
        g = np.zeros(pf)
        for b in self.blocks:
            for T, X, t in self._chunks(b):
                J = self.model.jacobian(th, T, X)[:, f]
                r = t - self.model.predict(th, T, X)
                H += b.weight * (J.T @ J)
                g -= b.weight * (J.T @ r)
        lf = self.lam[f]
        H[np.diag_indices(pf)] += lf * lf
        g += lf * lf * (th[f] - self.theta_bar[f])
        return H, g


def mse(model, th, blk: Block) -> float:
    r = blk.target - model.predict(th, blk.T, blk.X)
    return float(np.mean(r * r))
