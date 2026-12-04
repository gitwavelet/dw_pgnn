"""[1] 학습 데이터셋 Z^N 생성 (계획서 3장)."""
from __future__ import annotations

from ..config import results_dir, save_json
from ..data.generate import generate_training, save_dataset
from ..sim_bridge.servo_bridge import ServoSim


def run(cfg: dict, verbose: bool = True) -> dict:
    out = results_dir(cfg, "dataset")
    sim = ServoSim(cfg)
    print(f"[dataset] 시뮬레이터: {sim.sim_dir}")
    print(f"[dataset] f_c={sim.fs:.0f} Hz, 고정소수점={sim.fixed}, DAC 리밋={sim.dac_limit:.0f}")
    data = generate_training(sim, cfg, verbose)
    save_dataset(out / "train.npz", data)
    truth = sim.truth_params()
    meta = dict(n_samples=len(data["r"]), fs=sim.fs, Ts_ms=sim.Ts_ms, truth=truth,
                plant={k: sim.c[k] for k in ("m_g", "kf", "current_limit_mA", "dac_fs", "stroke_um", "Fs_mN", "Fk_mN",
                                              "b", "gravity_gain", "fric_model", "hall_noise", "delay_smp",
                                              "coil_flux_slope", "coil_flux_pos", "spring_map_en", "sv_lpf1")},
                postures_deg=cfg["dataset"]["postures_deg"])
    save_json(out / "meta.json", meta)
    print(f"[dataset] 저장: {out / 'train.npz'}")
    print("[dataset] 참 물리 파라미터 (Model A 단위):",
          {k: round(v, 5) for k, v in truth.items() if isinstance(v, float)})
    return meta
