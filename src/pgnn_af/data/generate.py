"""폐루프 데이터셋 Z^N 생성 (계획서 3장, Phase 0/1).

자세마다 D1(프로파일 이동), D2(등속 스윕), D3(사인) 를 두 번씩 실행: 깨끗한 패스 + dither 패스(실험 후반부, 논문).
dither 는 PID 합 위치(서보 필터 앞)에 더하므로 u_pre, u_plant 모두에 들어갑니다.
"""
from __future__ import annotations

import time

import numpy as np

from ..reference.programs import training_programs
from .dither import multisine, tiled

SETS = {"D1": 1, "D2": 2, "D3": 3}
KEYS = ("r", "theta_deg", "fb", "fb_raw", "true", "dac", "u_plant", "u_pre", "inj_pre")


def generate_training(sim, cfg: dict, verbose: bool = True) -> dict:
    ds = cfg["dataset"]
    rng = np.random.default_rng(int(ds["seed"]))
    dth = ds["dither"]
    ms = multisine(int(dth["period"]), sim.fs, dth["f_lo"], dth["f_hi"], dth["rms"], rng)
    cols = {k: [] for k in KEYS}
    seg, set_id, dith = [], [], []
    sid = 0
    t0 = time.time()
    for th in ds["postures_deg"]:
        progs = training_programs(cfg, sim.Ts_ms, rng)
        for name, r in progs.items():
            for dpass in (0, 1):
                inj = tiled(np.roll(ms, int(rng.integers(len(ms)))), len(r)) if dpass else None
                out = sim.run(r, float(th), inj_pre=inj, hold_first=False)
                for k in KEYS:
                    cols[k].append(np.asarray(out[k], float))
                n = len(r)
                seg.append(np.full(n, sid, np.int32))
                set_id.append(np.full(n, SETS[name], np.int8))
                dith.append(np.full(n, dpass, np.int8))
                if verbose:
                    print(f"  posture {th:+5.0f}°  {name}  {'dither' if dpass else 'clean '}  "
                          f"{n:7d} samples  max|err|={np.max(np.abs(out['target'] - out['fb'])):.0f} code  "
                          f"max|u|={np.max(np.abs(out['u_plant'])):.0f} DAC")
                sid += 1
    data = {k: np.concatenate(v) for k, v in cols.items()}
    data.update(seg_id=np.concatenate(seg), set_id=np.concatenate(set_id), dither=np.concatenate(dith))
    data["fs"] = np.array(sim.fs)
    data["dac_limit"] = np.array(sim.dac_limit)
    if verbose:
        print(f"  총 {len(data['r'])} 샘플, {sid} 블록, {time.time() - t0:.1f} s")
    return data


def save_dataset(path, data: dict) -> None:
    out = {}
    for k, v in data.items():
        v = np.asarray(v)
        if v.dtype == np.float64 and k not in ("r", "fs", "dac_limit"):
            v = v.astype(np.float32)
        out[k] = v
    np.savez(path, **out)


def load_dataset(path) -> dict:
    z = np.load(path)
    return {k: (z[k].astype(float) if z[k].dtype == np.float32 else z[k]) for k in z.files}
