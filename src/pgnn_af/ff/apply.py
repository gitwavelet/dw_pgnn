"""피드포워드 적용 (계획서 9.5절): 기준 궤적 r → u_ff.  학습과 같은 특징 함수를 r 에 적용합니다.

Model A : u_ff(k) = PGNN(φ_ff(k)),  서보 필터 뒤(DAC)에 주입
Model B : u_ff(k) = θ_rᵀφ_r(k) + θ_uᵀ[u_ff(k−1)…] + f_NN(…) 를 순차 계산, 서보 필터 앞에 주입
"""
from __future__ import annotations

import json

import numpy as np

from ..model.pgnn import PGNN
from ..physics.model_a import features_a, tphy_a, window_a, xraw_a
from ..physics.model_b import ref_part_b

PAD = 64


class FFModel:
    """저장·불러오기 가능한 피드포워드 모델 묶음."""

    def __init__(self, name: str, kind: str, model: PGNN, theta, mu=None, sigma=None, meta=None):
        self.name, self.kind, self.model = name, kind, model
        self.theta = np.asarray(theta, float)
        self.mu = None if mu is None else np.asarray(mu, float)
        self.sigma = None if sigma is None else np.asarray(sigma, float)
        self.meta = dict(meta or {})

    # ------------------------------------------------------------------ 입력 정규화
    def norm(self, X):
        if X is None or self.mu is None:
            return X
        return (X - self.mu) / self.sigma

    # ------------------------------------------------------------------ Model A
    def _rows_a(self, r, theta_deg):
        m = self.meta
        rp = np.concatenate([np.full(PAD, r[0]), r, np.full(PAD, r[-1])])
        s = np.sin(np.deg2rad(np.broadcast_to(np.asarray(theta_deg, float), (len(r),))))
        sp = np.concatenate([np.full(PAD, s[0]), s, np.full(PAD, s[-1])])
        f = features_a(rp, sp, m["Ts_ms"], m["d"], m["lpf_a"], m["sign_mode"], m["v_s"])
        T = tphy_a(f, m.get("extra_sgn_cos", False))
        X = window_a(rp, sp, m["d"], m["lpf_a"]) if m.get("nn_input") == "window" else xraw_a(f)
        sl = slice(PAD, PAD + len(r))
        return T[sl], X[sl]

    def parts(self, r, theta_deg):
        """(f_phy, f_NN) 분해 (논문 Fig. 4)."""
        r = np.asarray(r, float)
        T, X = self._rows_a(r, theta_deg)
        Xn = self.norm(X)
        th = self.theta
        fp = self.model.phy_out(th, T) if self.model.n_phy else np.zeros(len(r))
        fn = self.model.nn_out(th, Xn) if (self.model.n_h or self.model.out_bias) else np.zeros(len(r))
        return np.nan_to_num(np.broadcast_to(fp, (len(r),))), np.nan_to_num(fn)

    def u_ff(self, r, theta_deg) -> np.ndarray:
        if self.kind == "none":
            return np.zeros(len(r))
        if self.kind == "A":
            fp, fn = self.parts(r, theta_deg)
            return fp + fn
        return self._u_ff_b(np.asarray(r, float), theta_deg)

    # ------------------------------------------------------------------ Model B (순차)
    def _u_ff_b(self, r, theta_deg):
        m = self.meta
        N = len(r)
        rp = np.concatenate([np.full(PAD, r[0]), r, np.full(PAD, r[-1])])
        s = np.sin(np.deg2rad(np.broadcast_to(np.asarray(theta_deg, float), (N,))))
        sp = np.concatenate([np.full(PAD, s[0]), s, np.full(PAD, s[-1])])
        R, Xf, W = ref_part_b(rp, sp, m["Ts_ms"], m["n_k"], m["n_a"], m["n_pw"], m["d_feat"], m["sign_mode"],
                              m["v_s"], m["use_sgn"], m["use_s"], m["use_one"])
        Xr = Xf if m.get("nn_input", "feat") == "feat" else W
        if m.get("nn_cols") is not None:                 # 입력 변환 T(φ): 물리적으로 정한 일부 특징만 (정의 3.1)
            Xr = Xr[:, list(m["nn_cols"])]
        R = np.nan_to_num(R)
        Xr = np.nan_to_num(Xr)
        n_w = W.shape[1]
        n_u = int(m["n_u"])
        th = self.theta
        model = self.model
        tp = th[model.sl_phy]
        th_r = np.concatenate([tp[:n_w], tp[n_w + n_u:]])
        th_u = tp[n_w:n_w + n_u]
        c_r = R @ th_r
        nn_with_u = bool(m.get("nn_with_u", False))
        nn = model.nn_out(th, self.norm(Xr)) if (model.n_h and not nn_with_u) else None

        def step(k, buf):
            v = c_r[k] + (th_u @ buf if n_u else 0.0)
            if model.n_h:
                if nn_with_u:
                    v += model.nn_out(th, self.norm(np.concatenate([Xr[k], buf])[None, :]))[0]
                else:
                    v += nn[k]
            return v

        buf = np.zeros(n_u)
        if n_u:                                    # 시작 상태: 첫 샘플 조건의 정상상태 (과도 응답 제거)
            for _ in range(5000):
                v = step(0, buf)
                nb = np.roll(buf, 1)
                nb[0] = v
                if np.max(np.abs(nb - buf)) < 1e-9 * (1 + abs(v)):
                    buf = nb
                    break
                buf = nb
        out = np.zeros(len(rp))
        for k in range(len(rp)):
            v = step(k, buf)
            out[k] = v
            if n_u:
                buf = np.roll(buf, 1)
                buf[0] = v
        return out[PAD:PAD + N]

    # ------------------------------------------------------------------ 저장
    def save(self, path) -> None:
        np.savez(path, theta=self.theta, mu=np.array([]) if self.mu is None else self.mu,
                 sigma=np.array([]) if self.sigma is None else self.sigma,
                 info=json.dumps(dict(name=self.name, kind=self.kind, spec=self.model.spec(), meta=self.meta)))

    @classmethod
    def load(cls, path) -> "FFModel":
        z = np.load(path, allow_pickle=False)
        info = json.loads(str(z["info"]))
        mu = z["mu"] if z["mu"].size else None
        sg = z["sigma"] if z["sigma"].size else None
        return cls(info["name"], info["kind"], PGNN.from_spec(info["spec"]), z["theta"], mu, sg, info["meta"])


def no_ff() -> FFModel:
    return FFModel("no_ff", "none", PGNN(0, 0, 0), np.zeros(0))
