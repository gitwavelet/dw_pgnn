"""명령줄: uv run pgnn-af <단계> [--quick] [--config 경로]

단계 (계획서 11장 순서):
  dataset   Z^N 생성 (KETI 시뮬레이터 폐루프)              → results/dataset
  physics   지연·사전필터 스캔, LS θ*, 잔차 분석           → results/physics
  diagnose  Model A 충분성 진단 (과거 DAC 가 필요한가)      → results/diagnose
  hparams   n₁ 스윕, Λ_phy (식 38), L-curve λ            → results/hparams
  augment   운전 조건 라이브러리 + Algorithm 1 → Z^E      → results/augment
  train     γ 스캔, NN / PINN / PGNN 학습                 → results/models
  evaluate  폐루프 평가, 논문 Fig. 2·8·11~13 재현          → results/eval
  modelb    Model B + ISS (Schur/NMP, Lemma 4.1, Thm 4.1) → results/model_b
  nmp       논문 5.2절 NMP 예제 재현 (시뮬레이터 불필요)    → results/nmp_demo
  report    results/report.md 생성
  all       위 단계를 순서대로 모두
  plugin    학습한 FF 를 시뮬레이터 컨트롤러 플러그인(PGNN-FF)으로 내보내고 확인 (all 에는 포함 안 됨)
            → <시뮬레이터>/controllers/pgnn_ff.py, pgnn_ff_models/, settings/pgnn_af_plant.json
"""
from __future__ import annotations

import argparse
import sys
import time

from .config import load_config

STEPS = ["dataset", "physics", "diagnose", "hparams", "augment", "train", "evaluate", "modelb", "nmp", "report"]


def _step(name):
    from .pipeline import (report, step_augment, step_dataset, step_diagnose, step_evaluate, step_hparams, step_model_b,
                           step_nmp, step_physics, step_train)
    return dict(dataset=step_dataset.run, physics=step_physics.run, diagnose=step_diagnose.run, hparams=step_hparams.run,
                augment=step_augment.run, train=step_train.run, evaluate=step_evaluate.run,
                modelb=step_model_b.run, nmp=step_nmp.run, report=report.run)[name]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pgnn-af", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS + ["all", "plugin"])
    ap.add_argument("--quick", action="store_true", help="축소 설정 (빠른 동작 확인)")
    ap.add_argument("--config", default=None, help="설정 파일 (기본 configs/default.yaml)")
    ap.add_argument("--from", dest="start", default=None, choices=STEPS, help="all 일 때 이 단계부터")
    ap.add_argument("--sim-dir", default=None, help="plugin: 설치할 시뮬레이터 폴더 (기본: sim.dir 설정과 같은 곳)")
    a = ap.parse_args(argv)
    try:                                   # 파일로 리디렉션해도 진행 상황이 바로 기록되게 (줄 단위 flush)
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    cfg = load_config(a.config, a.quick)
    if a.step == "plugin":
        from .pipeline import step_plugin
        step_plugin.run(cfg, sim_dir=a.sim_dir)
        return
    steps = STEPS if a.step == "all" else [a.step]
    if a.step == "all" and a.start:
        steps = steps[steps.index(a.start):]
    for s in steps:
        t0 = time.time()
        print(f"\n===== {s} =====")
        _step(s)(cfg)
        print(f"----- {s}: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
