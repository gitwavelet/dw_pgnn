"""평가 지표 (계획서 9.2절): MAE (논문 식 58), MSE, AF 스텝 지표."""
from __future__ import annotations

import numpy as np


def tracking(e: np.ndarray) -> dict:
    e = np.asarray(e, float)
    return dict(MAE=float(np.mean(np.abs(e))), MSE=float(np.mean(e * e)), MAX=float(np.max(np.abs(e))))


def step_metrics(y: np.ndarray, y0: float, y1: float, Ts_ms: float, tols=(0.02, 20.0, 10.0)) -> dict:
    """y: 이동 시작 시점부터의 위치.  Rising 10~90 %, 오버슈트 %, 정착 시간(판정 폭별), 최종 오차."""
    A = y1 - y0
    if abs(A) < 1e-9:
        return {}
    z = np.sign(A) * (np.asarray(y, float) - y0)
    a = abs(A)
    t = np.arange(len(z)) * Ts_ms

    def cross(lv):
        i = np.flatnonzero(z >= lv * a)
        return t[i[0]] if len(i) else np.nan

    out = dict(rise_ms=float(cross(0.9) - cross(0.1)), overshoot_pct=float(max(z.max() - a, 0.0) / a * 100),
               final_err=float(np.mean(np.abs(z[-20:] - a))))
    for tol in tols:
        w = tol * a if tol < 1 else tol
        bad = np.flatnonzero(np.abs(z - a) > w)
        key = f"settle_ms_{'%gpct' % (tol * 100) if tol < 1 else '%gcode' % tol}"
        out[key] = float(t[bad[-1]] + Ts_ms) if len(bad) else 0.0
    return out


def move_segments(r: np.ndarray):
    """기준 궤적에서 이동 구간 (시작, 끝, 다음 이동 시작) 찾기."""
    mv = np.abs(np.diff(r)) > 1e-9
    idx = np.flatnonzero(mv)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[cuts + 1]])
    ends = np.concatenate([idx[cuts], [idx[-1]]]) + 1
    nxt = np.concatenate([starts[1:], [len(r) - 1]])
    return list(zip(starts, ends, nxt))
