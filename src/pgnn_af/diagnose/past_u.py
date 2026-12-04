"""Model A 충분성 진단: Model A 가 설명하지 못한 부분을 과거 DAC u(k−1), u(k−2), … 가 설명하는가.

중첩 모델 (역모델 H = u/y 의 선형부, 같은 데이터·같은 분할):

    M0 : Model A 의 선형부  z^d L⁻¹ Δ · {δ², δ, 1}                  ← 지금 쓰는 물리 구조
    M1 : y 창 FIR  Σ_{j=d−K}^{d+K} h_j z^j                            ← 대조군: 어떤 y 창 정적 사상이든 그 선형부
                                                                         (센서 LPF·지연 어긋남 같은 y 쪽 동특성 포함)
    M2 : M1 / A(z),  A = 1 − Σ c_ℓ z^(−ℓ)  (A 는 Schur)              ← 시험 대상: 어떤 y 창으로도 안 되는 과거 u 항

    G_y = 1 − V(M1)/V(M0) : 창을 넓히거나 알려진 연산자를 넣으면 좋아지는 정도 (Model A 안에서 해결)
    G_u = 1 − V(M2)/V(M1) : 과거 u 가 꼭 필요한 정도 (n_b > 1 → Model B)

[주 검정] dither 차분 주파수 응답
  같은 기준 궤적을 dither 없이/있이 두 번 돌린 데이터의 차이 (Δu, Δy) 는 기준 궤적 성분이 상쇄되고 dither 에 대한
  응답만 남습니다.  주기 multisine 의 주기마다 FFT 해서 평균하고, dither 스펙트럼을 기준으로
      역모델  H(f) = ΣΔU·D* / ΣΔY·D*      (폐루프에서도 일관된 간접법)
  를 구합니다.  V_m = Σ w |1 − Ĥ_m/H|² / Σ w  (w: 역분산 가중, 쌍 사이 퍼짐으로 추정).
  학습/검증은 (자세 × 프로그램) 쌍 2-fold, 잡음 바닥은 두 절반의 차이로 추정.

[참고] 시간영역 단순 회귀 (LS)
  û(k) = Φ(y 창)β + Σ c_ℓ u(k−ℓ) 를 그대로 맞추면, 20 kHz 에서 DAC 가 매끄러워 u(k) ≈ 2u(k−1) − u(k−2) 가
  거의 항등식으로 성립해 플랜트와 무관하게 "과거 u 가 필요" 로 나옵니다 (거짓 양성).  함정을 보여 주려고 함께 계산합니다.

[확인] 폐루프 FF  (시뮬레이터에서, 실제 칩에서도 같은 방식: FF 를 DAC 에 주입하고 추종 오차를 잼)
  주파수 응답에 과거 u 구조가 있어도 기준 궤적이 그 대역을 거의 건드리지 않으면 FF 에는 의미가 없으므로,
  "실제 FF 가 좋아지는가" 를 마지막으로 확인합니다.
  base  : Model A 클래스 FF = [T_phy, 정적 기저](r 창) θ, 대신호 LS  (NN 대신 위치 RBF·속도 tanh)
  ext   : base + (Ĥ_M1 − Ĥ_M0)·r      (구조 검정에서 y 창 확장이 양성일 때만)
  pastu : base + (Ĥ_M2 − Ĥ_M1)·r      (구조 검정에서 과거 u 가 양성일 때만) ← 극점 고유주파수 ½–2 배 대역만
  주파수 응답은 소신호 선형화(BLA)라 마찰의 소신호 강성·감쇠가 섞여 있어 계수를 대신호 FF 에 직접 쓰지 않고,
  측정이 믿을 만한 대역(역분산 가중이 큰 곳)의 증분만 더합니다 (기준 궤적을 미리 알므로 FFT 영위상 필터).
  과거 u 증분을 M1 기준으로 잡는 이유: M0 와 FIR(M1) 의 차이에는 마찰 선형화 같은 소신호 특성이 섞여 대신호 FF 를
  망치지만, M2 − M1 은 FIR 로 표현할 수 없는 부분(극점 근처)에만 남습니다.
  실시간 순차 계산(IIR) 가능성은 ρ(A) < 1 로 따로 봅니다 (≥ 1 이면 Model B 의 프리뷰/ISS 절차 필요).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import minimize

from ..data.preprocess import _dilate, exclusion, prefilter, segments
from ..physics.model_a import features_a, shift, tphy_a

DEFAULTS = dict(
    u_lags=[1, 2],                 # 과거 DAC 지연 (샘플)
    band_hz=[20.0, 1000.0],        # 주파수 응답 맞춤 대역
    period=None,                   # dither 주기 [샘플] (None → dataset.dither.period)
    skip_frames=1,                 # 각 구간 앞에서 버리는 주기 수 (과도 응답)
    fir_half=6,                    # M1: y 창 FIR 반폭 K (탭 2K+1 개, z^d 중심)
    rho_max=0.999,                 # M2 극점 반경 상한 (순차 계산 안정 여유)
    rel_band=0.05,                 # 폐루프 증분을 넣는 "믿을 만한 대역": 역분산 가중이 최대의 이 비율 이상인 범위
    thr_y=0.25,                    # 판정: M0 → M1 검증 오차 감소율
    thr_u=0.25,                    # 판정: M1 → M2 검증 오차 감소율
    min_drop=2.0,                  # 판정: 오차 감소가 잡음 바닥의 몇 배 이상이어야 하는지
    thr_ff=0.05,                   # 판정: 폐루프 평균 MAE 개선율 (Model A 클래스 FF 대비)
    # 폐루프 확인용 Model A 클래스 FF (대신호 LS)
    td_rows=150000, n_rbf=33, tanh_widths=[0.25, 4.0, 16.0], block=2000, val_frac=0.3, skip=120,
    # 시간영역 단순 회귀 (참고)
    rows=100000,
)


# ============================================================================================== 공용 특징
def _x(seq, d, lpf_a):
    x = shift(np.asarray(seq, float), int(d))
    if lpf_a:
        x = (x - lpf_a * shift(x, -1)) / (1.0 - lpf_a)
    return x


def _D(z):
    return 0.5 * (shift(z, 1) + z)


def ext_features(seq, Ts: float, d: int, lpf_a: float) -> np.ndarray:
    """y 창 확장: Δ 저크, Δ 스냅 (중심차분, features_a 와 같은 방식)  ↔  z^d L⁻¹ Δ · {δ³, δ⁴}."""
    x = _x(seq, d, lpf_a)
    acc = (shift(x, 2) - 2.0 * x + shift(x, -2)) / (4.0 * Ts * Ts)
    jerk = (shift(acc, 1) - shift(acc, -1)) / (2.0 * Ts)
    snap = (shift(acc, 2) - 2.0 * acc + shift(acc, -2)) / (4.0 * Ts * Ts)
    return np.column_stack([_D(jerk), _D(snap)])


def static_basis(f: dict, v_s: float, opts: dict) -> np.ndarray:
    """정적 비선형 기저: Model A 의 NN 이 맡는 정적 사상(스프링 맵, 마찰 모양, 자세)의 선형 대용."""
    pos, vel, s = f["pos"], f["vel"], f["s_theta"]
    c = np.linspace(-8192.0, 8192.0, int(opts["n_rbf"]))
    w = c[1] - c[0]
    rbf = np.exp(-0.5 * ((pos[:, None] - c[None, :]) / w) ** 2)
    th = np.tanh(vel[:, None] / (float(v_s) * np.asarray(opts["tanh_widths"], float)[None, :]))
    return np.column_stack([rbf, th, s * pos / 8192.0, s * f["sgn"]])


def base_features(seq, s, Ts, phys, cfg, opts, ext: bool = False):
    """[T_phy, 정적 기저 (, 저크, 스냅)] — Model A 클래스 (y 창의 정적 함수)."""
    ph = cfg["physics"]
    f = features_a(seq, s, Ts, phys["d"], ph["lpf_a"], ph["sign_mode"], phys["v_s"])
    cols = [tphy_a(f, ph["extra_sgn_cos"]), static_basis(f, phys["v_s"], opts)]
    if ext:
        cols.append(ext_features(seq, Ts, int(phys["d"]), float(ph["lpf_a"])))
    return np.column_stack(cols)


# ============================================================================================== 주 검정: 주파수 응답
def pair_segments(ds: dict) -> list[tuple[int, int, int, int]]:
    """(clean 시작, clean 끝, dither 시작, dither 끝): 같은 자세·같은 기준 궤적의 clean/dither 패스 짝."""
    segs = segments(ds["seg_id"])
    clean = {}
    for a, b in segs:
        if not ds["dither"][a]:
            key = (round(float(ds["theta_deg"][a]), 3), int(ds["set_id"][a]), b - a)
            clean.setdefault(key, []).append((a, b))
    pairs = []
    for a, b in segs:
        if not ds["dither"][a]:
            continue
        key = (round(float(ds["theta_deg"][a]), 3), int(ds["set_id"][a]), b - a)
        for ca, cb in clean.get(key, []):
            if np.allclose(ds["r"][ca:cb], ds["r"][a:b]):
                pairs.append((ca, cb, a, b))
                break
    return pairs


def frf_pairs(ds: dict, cfg: dict, opts: dict) -> dict:
    """쌍마다 dither 기준 평균 교차 스펙트럼 ΔU·D*, ΔY·D*, |D|²."""
    P = int(opts.get("period") or cfg["dataset"]["dither"]["period"])
    fs = float(ds["fs"])
    ykey = cfg["preprocess"]["y_signal"]
    freqs = np.fft.rfftfreq(P, 1.0 / fs)
    out = dict(freqs=freqs, Su=[], Sy=[], Sd=[], n_frames=[], theta=[], set_id=[], P=P)
    k0 = int(opts["skip_frames"])
    for ca, cb, a, b in pair_segments(ds):
        n = (b - a) // P
        if n - k0 < 2:
            continue
        sl = slice(k0 * P, n * P)

        def spec(key):
            x = ds[key][a:b] - ds[key][ca:cb]
            return np.fft.rfft(x[sl].reshape(-1, P), axis=1)

        Dd = np.fft.rfft(ds["inj_pre"][a:b][sl].reshape(-1, P), axis=1).mean(0)
        for k, key in (("Su", "u_plant"), ("Sy", ykey)):
            out[k].append((spec(key) * np.conj(Dd)).mean(0))
        out["Sd"].append(np.abs(Dd) ** 2)
        out["n_frames"].append(n - k0)
        out["theta"].append(float(ds["theta_deg"][a]))
        out["set_id"].append(int(ds["set_id"][a]))
    for k in ("Su", "Sy", "Sd"):
        out[k] = np.array(out[k])
    return out


def pooled_H(F: dict, idx) -> np.ndarray:
    idx = np.asarray(idx)
    with np.errstate(divide="ignore", invalid="ignore"):        # 여기 안 된 bin (0/0) 은 나중에 sel 로 빠짐
        return F["Su"][idx].sum(0) / F["Sy"][idx].sum(0)


def basis_z(f_hz, Ts_ms, d, lpf_a, model: str, K: int = 6):
    """M0: z^d L⁻¹ Δ {δ², δ, 1}.   M1/M2: y 창 FIR {z^j, j = d−K … d+K} (M0 을 포함)."""
    z = np.exp(1j * 2.0 * np.pi * np.asarray(f_hz, float) * Ts_ms * 1e-3)
    if model == "M0":
        dl = (z - 1.0 / z) / (2.0 * Ts_ms)
        pre = z ** d * (z + 1.0) / 2.0
        if lpf_a:
            pre = pre * (1.0 - lpf_a / z) / (1.0 - lpf_a)
        return np.column_stack([pre * dl ** 2, pre * dl, pre]), z
    return np.column_stack([z ** j for j in range(d - K, d + K + 1)]), z


def A_poly(c, lags, z):
    a = np.ones_like(z)
    for ci, l in zip(c, lags):
        a = a - ci * z ** (-int(l))
    return a


def model_H(fit: dict, f_hz, Ts, d, lpf_a, lags) -> np.ndarray:
    """맞춘 모델의 주파수 응답 Ĥ(f)."""
    th = np.asarray(fit["theta"], float)
    B, z = basis_z(f_hz, Ts, d, lpf_a, fit["model"], fit.get("K", 6))
    H = B @ th
    if len(fit["c"]):
        H = H / A_poly(fit["c"], lags, z)
    return H


def recursion_poly(c, lags):
    """A(z) = 1 − Σ c_ℓ z^(−ℓ) 의 근 (특성다항식 z^L − Σ c_ℓ z^(L−ℓ)), 스펙트럼 반경."""
    if len(c) == 0 or not np.any(c):
        return np.zeros(0), 0.0
    L = int(max(lags))
    p = np.zeros(L + 1)
    p[0] = 1.0
    for ci, l in zip(c, lags):
        p[int(l)] -= ci
    roots = np.roots(p)
    return roots, (float(np.max(np.abs(roots))) if len(roots) else 0.0)


def _wls_real(A: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """복소 가중 최소제곱, 실수 파라미터: min Σ w |b − A θ|²."""
    sw = np.sqrt(w)[:, None]
    Ar = np.vstack([(sw * A).real, (sw * A).imag])
    br = np.concatenate([(sw[:, 0] * b).real, (sw[:, 0] * b).imag])
    sc = np.linalg.norm(Ar, axis=0)
    sc[sc <= 0] = 1.0
    th = np.linalg.lstsq(Ar / sc, br, rcond=1e-12)[0]
    return th / sc


def rel_err(H, Hhat, w) -> float:
    return float(np.sum(w * np.abs(1.0 - Hhat / H) ** 2) / np.sum(w))


def _theta_given_c(H, B, z, w, c, lags):
    """c 고정 → Σ w |1 − Bθ/(A H)|² = Σ w |HA − Bθ|²/|HA|² 는 θ 에 선형 (변수 사영)."""
    A = A_poly(c, lags, z)
    th = _wls_real(B, H * A, w / np.abs(H * A) ** 2)
    Hh = (B @ th) / A
    return th, Hh, rel_err(H, Hh, w)


def _c_inits(lags, Ts_ms):
    """분모 초기값: 0 (= M1), 그리고 lags == [1, 2] 이면 대역 전체의 2차 극점 격자."""
    inits = [np.zeros(len(lags))]
    if list(lags) == [1, 2]:
        for fp in np.geomspace(30.0, 2000.0, 24):
            for zeta in (0.03, 0.1, 0.3, 0.7):
                wn = 2 * np.pi * fp * Ts_ms * 1e-3
                rr = np.exp(-zeta * wn)
                ph = wn * np.sqrt(max(1 - zeta ** 2, 1e-6))
                inits.append(np.array([2 * rr * np.cos(ph), -rr * rr]))
        for p1 in (0.5, 0.9, 0.97, 0.99):
            inits.append(np.array([p1, 0.0]))
    return inits


def bin_weights(F: dict, sel) -> np.ndarray:
    """역분산 가중: 1 / (합친 추정치의 상대 분산).  분산은 쌍(자세 × 프로그램) 사이 퍼짐으로 추정 → 잡음과
    운전점에 따른 변동을 함께 반영.  이웃 5 점 중앙값으로 매끄럽게."""
    Hi = F["Su"][:, sel] / F["Sy"][:, sel]
    H = F["Su"][:, sel].sum(0) / F["Sy"][:, sel].sum(0)
    wi = np.abs(F["Sy"][:, sel]) ** 2
    var1 = np.sum(wi * np.abs(Hi / H - 1.0) ** 2, 0) / np.sum(wi, 0)
    n_eff = np.sum(wi, 0) ** 2 / np.sum(wi ** 2, 0)
    s2 = median_filter(var1 / np.maximum(n_eff - 1.0, 1.0), size=5, mode="nearest")
    w = 1.0 / np.maximum(s2, 1e-6)
    return w / w.sum()


def fit_freq(H, f, w, Ts, d, lpf_a, model: str, lags, rho_max=0.999, K: int = 6) -> dict:
    """주파수 응답에 M0/M1/M2 맞춤.  기준: Σ w |1 − Ĥ/H|².
    M2 는 변수 사영(c 고정 시 θ 선형) + 극점 격자 초기화 + Nelder–Mead.  c = 0 이 M1 이므로 V(M2) ≤ V(M1).
    극점은 |p| < rho_max, 그리고 주파수가 맞춤 대역 상한의 1.5 배 이하인 것만 허용합니다
    (대역 밖 극점은 대역 안에서 다항식처럼 쓰여 과적합하고, 순차 FF 에서는 대역 밖 진동을 만듦)."""
    B, z = basis_z(f, Ts, d, lpf_a, model, K)
    if model != "M2":
        th = _wls_real(B, H, w / np.abs(H) ** 2)
        return dict(model=model, K=K, lags=list(lags), theta=th, c=np.zeros(0), Hhat=B @ th)
    ang_max = 2 * np.pi * 1.5 * float(np.max(f)) * Ts * 1e-3

    def obj(c):
        roots, rho = recursion_poly(c, lags)
        if rho >= rho_max or (len(roots) and np.max(np.abs(np.angle(roots))) > ang_max):
            return 1e6
        return _theta_given_c(H, B, z, w, c, lags)[2]

    best = None
    for c0 in sorted(_c_inits(lags, Ts), key=obj)[:4]:
        rr = minimize(obj, c0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12, maxiter=400 * len(lags)))
        if best is None or rr.fun < best.fun:
            best = rr
    c = best.x if best.fun < obj(np.zeros(len(lags))) else np.zeros(len(lags))
    th, Hh, _ = _theta_given_c(H, B, z, w, c, lags)
    return dict(model=model, K=K, lags=list(lags), theta=th, c=c, Hhat=Hh)


def freq_test(F: dict, phys: dict, cfg: dict, opts: dict) -> dict:
    """역분산 가중으로 M0/M1/M2 를 맞추고 2-fold (쌍 단위) 검증."""
    f = F["freqs"]
    lo, hi = opts["band_hz"]
    exc = F["Sd"].mean(0) > 1e-9 * F["Sd"].mean(0).max()
    sel = exc & (f >= lo) & (f <= hi)
    fb = f[sel]
    w = bin_weights(F, sel)
    Ts, d, lpf_a = phys["Ts_ms"], int(phys["d"]), float(cfg["physics"]["lpf_a"])
    lags, K, rho_max = list(opts["u_lags"]), int(opts["fir_half"]), float(opts["rho_max"])
    n = len(F["Su"])
    folds = [np.arange(0, n, 2), np.arange(1, n, 2)]
    H_all = pooled_H(F, np.arange(n))[sel]
    Hf = [pooled_H(F, fo)[sel] for fo in folds]
    res = {"freqs": fb, "H": H_all, "w": w, "models": {}, "band_hz": [lo, hi]}
    res["V_floor"] = rel_err(Hf[1], Hf[0], w) / 2.0      # 두 절반의 차이 → 단일 LTI 모델로 설명 못 하는 변동
    for m in ("M0", "M1", "M2"):
        vals = []
        for i in (0, 1):
            fit = fit_freq(Hf[i], fb, w, Ts, d, lpf_a, m, lags, rho_max, K)
            vals.append(rel_err(Hf[1 - i], fit["Hhat"], w))
        full = fit_freq(H_all, fb, w, Ts, d, lpf_a, m, lags, rho_max, K)
        roots, rho = recursion_poly(full["c"], lags)
        res["models"][m] = dict(model=m, K=K, lags=lags, V_val=float(np.mean(vals)), V_fit=rel_err(H_all, full["Hhat"], w),
                                theta=full["theta"], c=full["c"], rho=rho, roots_abs=np.sort(np.abs(roots))[::-1],
                                roots_hz=np.sort(np.abs(np.angle(roots)))[::-1] / (2 * np.pi * Ts * 1e-3),
                                Hhat=full["Hhat"])
    V = {m: res["models"][m]["V_val"] for m in res["models"]}
    res["G_y"] = 1.0 - V["M1"] / V["M0"]
    res["G_u"] = 1.0 - V["M2"] / V["M1"]
    res["drop_y"] = (V["M0"] - V["M1"]) / max(res["V_floor"], 1e-12)
    res["drop_u"] = (V["M1"] - V["M2"]) / max(res["V_floor"], 1e-12)
    wm = median_filter(w, size=9, mode="nearest")
    rb = fb[wm >= float(opts["rel_band"]) * wm.max()]
    res["rel_band_hz"] = [float(rb.min()), float(rb.max())] if len(rb) else [lo, hi]
    res["inc_band_hz"] = pole_band(res["models"]["M2"], Ts, res["rel_band_hz"])
    res["n_pairs"] = n
    res["n_frames"] = int(np.sum(F["n_frames"]))
    return res


def pole_band(fit: dict, Ts_ms: float, rel_band) -> list[float]:
    """1/A 의 극점 고유주파수 f_n 의 [½, 2] 배 ∩ 믿을 만한 대역.  M1(y 창 FIR) 로 표현할 수 없는 부분이 남는 곳.
    극점이 없으면 믿을 만한 대역 전체."""
    roots, rho = recursion_poly(fit["c"], fit.get("lags", [1, 2]))
    lo, hi = float(rel_band[0]), float(rel_band[1])
    if rho <= 0 or not len(roots):
        return [lo, hi]
    fn = np.abs(np.log(roots[np.abs(roots) > 1e-6].astype(complex))) / (2 * np.pi * Ts_ms * 1e-3)
    a, b = max(lo, 0.5 * float(fn.min())), min(hi, 2.0 * float(fn.max()))
    return [a, b] if b > a else [lo, hi]


# ============================================================================================== 확인: 폐루프 FF
def td_refit(ds: dict, cfg: dict, phys: dict, opts: dict, seed: int = 0) -> dict:
    """Model A 클래스 FF 의 대신호 LS:  û = [T_phy, 정적 기저](y 창) θ  (물리 단계와 같은 사전 필터·제외 구간)."""
    pp = cfg["preprocess"]
    fs = float(ds["fs"])
    Ts = 1000.0 / fs
    fc, order = pp["prefilter_hz"], pp["prefilter_order"]
    d = int(phys["d"])
    ex_all = exclusion(ds, cfg)
    rng = np.random.default_rng(seed)
    segs = segments(ds["seg_id"])
    n_tot = sum(b - a for a, b in segs)
    keep_p = min(1.0, float(opts["td_rows"]) / max(0.9 * n_tot, 1.0))
    Xs, us, blks = [], [], []
    blk0 = 0
    for a, b in segs:
        y = prefilter(ds[pp["y_signal"]][a:b], fc, fs, order)
        u = prefilter(ds["u_plant"][a:b], fc, fs, order)
        s = np.sin(np.deg2rad(ds["theta_deg"][a:b]))
        X = base_features(y, s, Ts, phys, cfg, opts)
        exd = shift(_dilate(ex_all[a:b], 8).astype(float), d) > 0
        ok = np.isfinite(X).all(1) & ~exd
        ok[: int(opts["skip"])] = False
        ok &= rng.random(len(ok)) < keep_p
        i = np.flatnonzero(ok)
        Xs.append(X[i])
        us.append(u[i])
        blks.append(blk0 + i // int(opts["block"]))
        blk0 += (b - a) // int(opts["block"]) + 1
    X, u, blk = np.concatenate(Xs), np.concatenate(us), np.concatenate(blks)
    ub = np.unique(blk)
    va = np.isin(blk, ub[rng.random(len(ub)) < float(opts["val_frac"])])
    tr = ~va
    sc = np.sqrt(np.mean(X[tr] ** 2, 0))
    sc[sc < 1e-12] = 1.0
    th = np.linalg.lstsq(X[tr] / sc, u[tr], rcond=1e-10)[0] / sc
    return dict(theta=th, V_val=float(np.mean((u[va] - X[va] @ th) ** 2)),
                V_train=float(np.mean((u[tr] - X[tr] @ th) ** 2)))


class DiagFF:
    """진단용 FF.  base = [T_phy, 정적 기저](r 창) θ,  inc = (Ĥ_model − Ĥ_ref)·r (믿을 만한 대역 안, FFT 영위상)."""

    PAD = 2048

    def __init__(self, base_fit: dict, phys: dict, cfg: dict, opts: dict, fits: dict | None = None,
                 model: str | None = None, ref: str = "M0", band_hz=None):
        self.th = np.asarray(base_fit["theta"], float)
        self.phys, self.cfg, self.opts = phys, cfg, opts
        self.fits, self.model, self.ref = fits, model, ref
        self.band = tuple(band_hz) if band_hz is not None else tuple(opts["band_hz"])

    def increment(self, r) -> np.ndarray:
        r = np.asarray(r, float)
        N, P = len(r), self.PAD
        rp = np.concatenate([np.full(P, r[0]), r, np.full(P, r[-1])])
        Ts, d, lpf_a, lags = self.phys["Ts_ms"], int(self.phys["d"]), float(self.cfg["physics"]["lpf_a"]), \
            self.opts["u_lags"]
        f = np.fft.rfftfreq(len(rp), Ts * 1e-3)
        lo, hi = self.band
        # 대역 안쪽에서만 1 (양 끝 1/3 옥타브는 코사인으로 0 까지).  대역 밖은 맞춤 근거가 없고, 특히 y 창 FIR 은
        # 대역 위에서 크게 발산하므로 0 이어야 함.
        e = 2.0 ** (1.0 / 3.0)
        tap = np.zeros_like(f)
        tap[(f >= lo * e) & (f <= hi / e)] = 1.0
        m = (f >= lo) & (f < lo * e)
        tap[m] = 0.5 - 0.5 * np.cos(np.pi * np.log(f[m] / lo) / np.log(e))
        m = (f > hi / e) & (f <= hi)
        tap[m] = 0.5 + 0.5 * np.cos(np.pi * np.log(f[m] / (hi / e)) / np.log(e))
        dH = model_H(self.fits[self.model], f, Ts, d, lpf_a, lags) - model_H(self.fits[self.ref], f, Ts, d, lpf_a, lags)
        inc = np.fft.irfft(np.fft.rfft(rp - rp[0]) * dH * tap, len(rp))
        return inc[P:P + N]

    def u_ff(self, r, theta_deg) -> np.ndarray:
        r = np.asarray(r, float)
        N, P = len(r), 64
        rp = np.concatenate([np.full(P, r[0]), r, np.full(P, r[-1])])
        s = np.sin(np.deg2rad(np.broadcast_to(np.asarray(theta_deg, float), (N,))))
        sp = np.concatenate([np.full(P, s[0]), s, np.full(P, s[-1])])
        X = np.nan_to_num(base_features(rp, sp, self.phys["Ts_ms"], self.phys, self.cfg, self.opts))
        u = (X @ self.th)[P:P + N]
        if self.model:
            u = u + self.increment(r)
        return u


# ============================================================================================== 참고: 시간영역 단순 회귀
def naive_time_regression(ds: dict, cfg: dict, phys: dict, opts: dict, seed: int = 0) -> dict:
    """M1 (y 창 + 확장 + 정적 기저) vs M2 (+ 측정된 과거 u) 를 LS 로.  dither 구간, 블록 단위 검증."""
    pp = cfg["preprocess"]
    fs = float(ds["fs"])
    Ts = 1000.0 / fs
    fc, order = pp["prefilter_hz"], pp["prefilter_order"]
    d = int(phys["d"])
    lags = list(opts["u_lags"])
    ex_all = exclusion(ds, cfg)
    segs = [(a, b) for a, b in segments(ds["seg_id"]) if ds["dither"][a]]
    n_tot = sum(b - a for a, b in segs)
    keep_p = min(1.0, float(opts["rows"]) / max(0.9 * n_tot, 1.0))
    rng = np.random.default_rng(seed)
    Xs, Us, ULs, blks = [], [], [], []
    blk0 = 0
    for a, b in segs:
        y = prefilter(ds[pp["y_signal"]][a:b], fc, fs, order)
        u = prefilter(ds["u_plant"][a:b], fc, fs, order)
        s = np.sin(np.deg2rad(ds["theta_deg"][a:b]))
        X = base_features(y, s, Ts, phys, cfg, opts, ext=True)
        UL = np.column_stack([shift(u, -int(l)) for l in lags])
        exd = shift(_dilate(ex_all[a:b], 8).astype(float), d) > 0
        ok = np.isfinite(X).all(1) & np.isfinite(UL).all(1) & ~exd
        ok[: int(opts["skip"])] = False
        ok &= rng.random(len(ok)) < keep_p
        i = np.flatnonzero(ok)
        Xs.append(X[i])
        ULs.append(UL[i])
        Us.append(u[i])
        blks.append(blk0 + i // int(opts["block"]))
        blk0 += (b - a) // int(opts["block"]) + 1
    X, UL, u, blk = (np.concatenate(v) for v in (Xs, ULs, Us, blks))
    ub = np.unique(blk)
    va = np.isin(blk, ub[rng.random(len(ub)) < float(opts["val_frac"])])
    tr = ~va

    def fit(Phi):
        sc = np.sqrt(np.mean(Phi[tr] ** 2, 0))
        sc[sc < 1e-12] = 1.0
        b = np.linalg.lstsq(Phi[tr] / sc, u[tr], rcond=1e-10)[0] / sc
        return b, float(np.mean((u[va] - Phi[va] @ b) ** 2))

    _, V1 = fit(X)
    b2, V2 = fit(np.column_stack([X, UL]))
    c = b2[-len(lags):]
    return dict(V_M1=V1, V_M2=V2, G_u=1.0 - V2 / V1, c=c, rho=recursion_poly(c, lags)[1],
                var_u=float(np.var(u[va])), n_rows=int(len(u)))


# ============================================================================================== 판정
def verdict(ft: dict, cl: dict | None, opts: dict) -> dict:
    """ft: freq_test 결과,  cl: 폐루프 평균 MAE {'base', 'ext', 'pastu'} (None 이면 주파수 검정만 → 'B?')."""
    md = float(opts.get("min_drop") or 2.0)
    y_ext = ft["G_y"] >= opts["thr_y"] and ft["drop_y"] >= md
    past_u = ft["G_u"] >= opts["thr_u"] and ft["drop_u"] >= md
    stable = ft["models"]["M2"]["rho"] < 1.0

    def gain(k):                                               # Model A 클래스 FF 대비 폐루프 MAE 개선율
        v = (cl or {}).get(k)
        return 1.0 - v / cl["base"] if (v is not None and np.isfinite(v) and cl.get("base")) else None

    g_y, g_u = gain("ext"), gain("pastu")
    notes = []
    if past_u and g_u is None:
        code, msg = "B?", "주파수 검정상 과거 DAC 가 필요 (폐루프 FF 확인 전)"
    elif past_u and g_u >= opts["thr_ff"]:
        code = "B"
        msg = "과거 DAC 가 필요하고 폐루프 FF 도 개선됨 → Model A 로 부족, Model B(ARX + ISS) 필요"
        if not stable:
            msg += " (A 가 Schur 가 아니라 순차 계산 불가 → 프리뷰/부분 역 필요)"
    elif past_u:
        code, msg = "A", "주파수 응답에는 과거 DAC 성분이 있지만 기준 궤적 추종에는 영향이 작음 → Model A 로 충분"
    else:
        code, msg = "A", "과거 DAC 로 설명되는 동특성이 없음 → Model A 로 충분"
    if y_ext and code == "A":
        if g_y is None or g_y >= opts["thr_ff"]:
            code = "A+ext"
            notes.append("y 창을 넓히면 오차가 줄어듦 → 센서 LPF 같은 알려진 연산자를 Model A 물리 레이어에 넣거나 "
                         "창을 넓히면 됨 (과거 u 는 불필요)")
        else:
            notes.append("y 창을 넓히면 주파수 응답 오차는 줄지만 폐루프 FF 이득은 없음 (물리 구조로 충분)")
    return dict(code=code, message=msg, notes=notes, G_y=ft["G_y"], G_u=ft["G_u"], drop_y=ft["drop_y"],
                drop_u=ft["drop_u"], rho_M2=ft["models"]["M2"]["rho"], ff_gain_y=g_y, ff_gain_u=g_u)
