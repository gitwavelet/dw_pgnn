"""전처리 (계획서 3.5절): 영위상 사전 필터, 제외 구간, 지연 스캔, v_s 추정, Model A 회귀 행렬."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..physics.model_a import features_a, shift, tphy_a, window_a, xraw_a


def segments(seg_id: np.ndarray):
    """연속 구간 (start, stop) 목록."""
    seg_id = np.asarray(seg_id)
    cut = np.flatnonzero(np.diff(seg_id)) + 1
    starts = np.concatenate([[0], cut])
    stops = np.concatenate([cut, [len(seg_id)]])
    return list(zip(starts, stops))


def prefilter(x: np.ndarray, fc: float, fs: float, order: int = 4) -> np.ndarray:
    if not fc or fc <= 0 or fc >= 0.5 * fs:
        return np.asarray(x, float)
    sos = butter(int(order), float(fc), fs=float(fs), output="sos")
    return sosfiltfilt(sos, np.asarray(x, float))


def exclusion(ds: dict, cfg: dict) -> np.ndarray:
    pp = cfg["preprocess"]
    lim = float(ds["dac_limit"])
    ex = np.abs(ds["u_plant"]) >= pp["dac_frac"] * lim
    ex |= np.abs(ds[pp["y_signal"]]) >= 8192 - pp["end_margin"]
    return ex


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if not mask.any():
        return mask
    return np.convolve(mask.astype(float), np.ones(2 * r + 1), "same") > 0


def segment_signals(ds, cfg, fc=None, u_key="u_plant"):
    """구간별로 필터한 (y, u, s_θ, 제외, 메타) 를 차례로 돌려줌."""
    pp = cfg["preprocess"]
    fs = float(ds["fs"])
    fc = pp["prefilter_hz"] if fc is None else fc
    ex_all = exclusion(ds, cfg)
    for a, b in segments(ds["seg_id"]):
        y = prefilter(ds[pp["y_signal"]][a:b], fc, fs, pp["prefilter_order"])
        u = prefilter(ds[u_key][a:b], fc, fs, pp["prefilter_order"])
        yield dict(a=a, b=b, y=y, u=u, s=np.sin(np.deg2rad(ds["theta_deg"][a:b])), ex=ex_all[a:b],
                   r=ds["r"][a:b], dither=ds["dither"][a:b], set_id=ds["set_id"][a:b], seg=ds["seg_id"][a:b])


def estimate_v_s(ds, cfg, d=0, fc=None) -> float:
    """정지 구간(기준 궤적 정지, dither 없음)의 속도 잡음 σ_v → v_s = 3σ_v (하한 0.5 code/ms)."""
    Ts = 1000.0 / float(ds["fs"])
    vs = []
    for sg in segment_signals(ds, cfg, fc):
        if sg["dither"][0]:
            continue
        f = features_a(sg["y"], sg["s"], Ts, d, cfg["physics"]["lpf_a"], "sign", 1.0)
        rv = np.abs(np.gradient(sg["r"]))
        still = (_dilate(rv > 0, 200) == 0) & f["valid"]
        vs.append(f["vel"][still])
    v = np.concatenate(vs) if vs else np.zeros(0)
    sig = float(np.std(v)) if len(v) > 10 else 1.0
    return max(3.0 * sig, 0.5)


def rows_model_a(ds, cfg, d: int, v_s: float, fc=None, u_key: str = "u_plant") -> dict:
    """Model A 회귀 행렬 전체 (부분 샘플링 전)."""
    ph = cfg["physics"]
    Ts = 1000.0 / float(ds["fs"])
    out = {k: [] for k in ("T", "X", "W", "u", "seg", "dither", "set_id", "idx")}
    for sg in segment_signals(ds, cfg, fc, u_key):
        f = features_a(sg["y"], sg["s"], Ts, d, ph["lpf_a"], ph["sign_mode"], v_s)
        W = window_a(sg["y"], sg["s"], d, ph["lpf_a"])
        exd = shift(_dilate(sg["ex"], 4).astype(float), d) > 0
        ok = f["valid"] & ~exd & np.isfinite(W).all(1)
        ok[:30] = False                                                  # 구간 시작 직후 제외
        out["T"].append(tphy_a(f, ph["extra_sgn_cos"])[ok])
        out["X"].append(xraw_a(f)[ok])
        out["W"].append(W[ok])
        out["u"].append(sg["u"][ok])
        out["seg"].append(sg["seg"][ok])
        out["dither"].append(sg["dither"][ok])
        out["set_id"].append(sg["set_id"][ok])
        out["idx"].append(np.arange(sg["a"], sg["b"])[ok])
    return {k: np.concatenate(v) for k, v in out.items()}


def subsample_split(rows: dict, stride: int, n_max: int, val_frac: float, seed: int) -> dict:
    """stride 서브샘플 → 무작위 n_max 행 → 무작위 70/30 분할 (논문)."""
    rng = np.random.default_rng(seed)
    n = len(rows["u"])
    idx = np.arange(0, n, max(int(stride), 1))
    if len(idx) > n_max:
        idx = np.sort(rng.choice(idx, int(n_max), replace=False))
    is_val = rng.random(len(idx)) < val_frac
    sub = {k: v[idx] for k, v in rows.items()}
    sub["is_val"] = is_val
    return sub


def take(rows: dict, mask) -> dict:
    return {k: v[mask] for k, v in rows.items() if isinstance(v, np.ndarray) and len(v) == len(mask)}
