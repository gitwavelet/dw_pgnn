# PGNN-AF

Bolderman et al., *Physics-guided neural networks for feedforward control with input-to-state-stability guarantees* (2023) 를
볼 타입 VCM + 내장 Hall AF 드라이버(예: DW9827C) 피드포워드에 적용한 구현입니다.
설계와 근거는 [`docs/PGNN_AF_implementation_plan.md`](docs/PGNN_AF_implementation_plan.md) 에 있습니다.

## 준비

- Windows x64, [uv](https://docs.astral.sh/uv/)
- KETI Servo Controller Simulator 폴더 (기본 위치 `../KETI_release/Servo Controller Simulator`).
  다른 곳에 있으면 `configs/default.yaml` 의 `sim.dir` 또는 환경변수 `SERVO_SIM_DIR` 로 지정합니다.
  시뮬레이터의 `servo_core` 가 cp310 `.pyd` 라서 이 프로젝트는 Python 3.10 을 씁니다 (uv 가 자동 설치).

```powershell
cd pgnn
uv sync                      # .venv 생성 + 의존성 설치
uv run pytest                # 단위 테스트 (논문 명제·ISS·Algorithm 1 등)
```

## 실행

```powershell
uv run pgnn-af all --quick   # 축소 설정으로 전 과정 (수 분) → results_quick/report.md
uv run pgnn-af all           # 기본 설정 (논문 수준: 재시작 10 회 등, 수십 분) → results/report.md
uv run pgnn-af all --from train      # 특정 단계부터 다시
uv run pgnn-af evaluate              # 한 단계만
```

| 단계 | 내용 (계획서 장) | 결과 |
|---|---|---|
| `dataset` | 폐루프 Z^N 생성: 자세 × D1 이동 / D2 스윕 / D3 사인 × (깨끗한 + dither) (3장) | `dataset/train.npz`, 참 물리 파라미터 |
| `physics` | 지연 스캔, 사전 필터 스캔, LS θ*, 잔차 분석, θ_g/θ_m 일관성 (2.6장) | `physics/physics_a.json`, 물리 FF |
| `diagnose` | Model A 충분성 진단: 과거 DAC u(k−1), u(k−2) 가 필요한가 (dither 차분 주파수 응답 + 폐루프 확인). 시뮬레이터 시나리오로 진단 자체도 검증 | `diagnose/diagnose.json`, 그림 |
| `hparams` | n₁ 스윕, Λ_phy 식 (38), L-curve λ (8장) | `hparams/hparams.json`, Fig. 6 |
| `augment` | 운전 조건 라이브러리 → Algorithm 1 → Z^E (4장) | `augment/ze.npz`, Fig. 7 |
| `train` | γ 스캔, NN / PINN / PGNN(MSE only, γ=0, γ*) 학습 (5, 6장) | `models/ff_*.npz`, Fig. 4, 5 |
| `evaluate` | 폐루프 평가 (DAC 주입), Fig. 2, 8, 11~13, 자세, 동운 표준 항목 (9장). 기준선: PID 단독, 시뮬레이터 내장 FF_SEL+Kick (기본값 / 튜닝) | `eval/eval.json` |
| `modelb` | Model B: Schur/NMP 처리, Lemma 4.1 제약 학습, Theorem 4.1 인증, 출력 bound (7장) | `model_b/model_b.json` |
| `nmp` | 논문 5.2절 비최소위상 예제 재현 (Table 2 형식) | `nmp_demo/nmp_demo.json`, Fig. 15 |
| `report` | 요약 `report.md` | |
| `plugin` | 학습한 FF 를 시뮬레이터 컨트롤러 플러그인으로 내보내고 확인 (`all` 에는 포함 안 됨, 아래 절) | 시뮬레이터 `controllers/`, `settings/` |

## 구조

```
src/pgnn_af/
  sim_bridge/   servo_bridge.py (KETI 시뮬레이터 래퍼), nmp_plant.py (논문 5.2 예제)
  reference/    profiles.py (3차 S-curve 등), programs.py (D1~D3, 운전 조건 라이브러리, 시험 세트)
  data/         dither.py, generate.py, preprocess.py
  physics/      model_a.py (Model A 회귀, δ·Δ 연산자), model_b.py (ARX + 차분 기저), identify.py (LS)
  diagnose/     past_u.py (Model A 충분성 진단: 중첩 모델 M0/M1/M2, 폐루프 확인)
  model/        pgnn.py (PGNN, 해석적 Jacobian), init.py (식 28 최적 초기화)
  loss/         costs.py (식 10, 15, 19, 35, 36)
  train/        lm.py (청크 LM), trainer.py (재시작·early stop·식 25), hparams.py (n₁, 식 38, L-curve)
  augment/      algorithm1.py
  stability/    iss.py (Theorem 4.1, 식 46~48, Lemma 4.1 사영, 출력 bound), nmp.py
  ff/           apply.py (r → u_ff, Model A / B)
  sim_plugin/   pgnn_ff.py (시뮬레이터 컨트롤러 플러그인 PGNN-FF, numpy·표준 라이브러리만 사용)
  eval/         metrics.py, plots.py
  pipeline/     단계별 실행
```

## 시뮬레이터 플러그인 (`plugin`)

```powershell
uv run pgnn-af plugin                       # 기본: sim.dir 와 같은 시뮬레이터 폴더에 설치
uv run pgnn-af plugin --sim-dir "<폴더>"     # 다른 시뮬레이터 폴더 (예: dist/ServoSimulator)
```

| 만드는 파일 (시뮬레이터 폴더) | 내용 |
|---|---|
| `controllers/pgnn_ff.py` | 컨트롤러 **PGNN-FF** = FFPID + 서보 필터 뒤(DAC) FF (`u_post`) + S자 프로파일 기준 궤적,<br>**PGNN-FF (RPC)** = RPC (위치 P → 속도 PI) + 같은 FF + 속도 지령 FF (Kick 기본 꺼짐) |
| `controllers/pgnn_ff_models/*.json` | `pgnn`, `pgnn_g0`, `phys`, `nn`, `pinn` (Model A 만. 가중치, 특징 설정, 학습 플랜트 요약) |
| `settings/pgnn_af_plant.json` | 학습한 플랜트·PID 와 같은 화면 설정. 슬롯 A: FF 없음, B: PGNN FF, C: 물리 FF (D~F 는 꺼짐) |
| `settings/pgnn_af_plant_rpc.json` | 같은 플랜트, RPC 기본 게인. A: RPC FF 없음, B: RPC + PGNN FF + 속도 FF, C: RPC + PGNN FF (속도 FF 없음), D: FFPID FF 없음, E: FFPID + PGNN FF, F: RPC 원래 (스텝, Kick 켬) |

시뮬레이터에서: [설정 열기] → `pgnn_af_plant.json` → 실행.  모델을 다시 학습했으면 `plugin` 을 다시 실행하고
시뮬레이터에서 [컨트롤러 다시 읽기].

- **기준 궤적**: 화면의 시험 목표는 계단이라 FF 를 그대로 걸면 가속도가 무한대가 됩니다. "S자 프로파일" (기본) 은 목표가
  바뀔 때 학습과 같은 3차 프로파일(속도 등급 slow / mid / fast / vfast)을 만들어 PID 와 FF 에 함께 줍니다. 화면의 기본
  오차(`Target − 위치`)는 계단 기준이라 이동 중에 크게 보이므로, 오차 패널의 모니터 `오차 r − Feedback` (PID 가 실제로
  보는 오차, 기본 표시)으로 보세요. 기존 `오차` 와 같은 색의 실선이라, 구분하려면 파형 표시 표에서 `오차` 를 끄세요. 위치 패널의 `기준 궤적 r` 도 같이 그려집니다. 사인처럼 매끄러운 목표는 "목표 그대로" 를
  씁니다 (정수 목표의 반올림 때문에 FF 에 ±10 DAC 정도 잔떨림).
- **미리보기 지연**: FF 는 r(k+3) 까지 필요해 기준 궤적이 3 샘플 (0.15 ms) 늦게 출발합니다.
- **자세**: 기본은 시험 조건의 자세·자세 변화를 따릅니다. 실시간 스코프에서 자세를 바꿀 때는 "고정값" 으로.
- **플랜트**: 모델은 학습한 플랜트에서만 맞습니다. 설계값 탭의 `FF 플랜트` 줄이 다른 항목을 보여 줍니다
  (시뮬레이터 기본값은 중력 배율 20 등으로 학습 플랜트와 다름).
- **FF 추정 외란** (`d_ff`, Disturbance 패널, 기본 표시): 플랜트는 `m·a = u + d_true` (DAC 단위, d_true = 코일 힘 이외의
  중력·마찰·복원력) 이고 FF 는 `m·a − d` 를 미리 내는 것이므로, `d_ff = θ_m·a(r) − FF` 가 FF 가 가정한 외란입니다.
  d_true 점선과 겹쳐 보면 FF 의 마찰·복원력·중력 추정이 어디서 틀리는지 보입니다. 학습 플랜트(pgnn, 0 → 1000 code)에서
  이동 중 피크 d_true −462 / d_ff −453, 차이 rms 약 20 DAC. 정지 구간은 d_true = −DAC (정지 마찰 범위 안에서 PID 적분이 정함)
  라 d_ff(= −FF) 와 20 DAC 안팎 다릅니다. FF 사용을 꺼도 모델이 가정한 값으로 그려집니다. NN 만 있는 모델(nn, pinn)은
  phys 모델의 θ_m 을 씁니다.
- 목표가 이동 중에 바뀌면 지금 기준 위치에서 속도 0 으로 새 프로파일을 시작합니다 (속도 불연속).
- **RPC 와 속도 지령 FF**: RPC 는 속도 지령을 위치 오차로만 만들고 속도 루프가 측정 속도로 감쇠를 겁니다. FF 가 렌즈를
  r 대로 움직이면 위치 오차는 0 인데 속도 피드백이 남아 FF 를 막습니다. `속도 지령 FF` (기본 켜짐) 는 RPC 코드는 그대로
  두고 목표를 `vel_fb_gain/16 ÷ 위치 게인 × Δr` 만큼 앞당겨 속도 지령에 r 의 속도를 더합니다. 또 RPC 의 속도 지령 리밋
  (기본 230) 때문에 이 플랜트에서 최대 속도가 약 830 code/ms 라 fast 이상 프로파일은 따라가지 못합니다 (설계값 탭 `속도 리밋`).

`plugin` 은 설치 뒤 플러그인을 엔진으로 직접 돌려 저장소 평가(프로파일 r + `inj_post`)와 비교합니다. 0 → 3000 code,
θ = 45°, mid 에서 Feedback 이 샘플 단위로 같고 (최대 차 0), MAE 는 FF 없음 125.8 → PGNN 14.2 code 입니다.
RPC 는 같은 조건에서 r 기준 MAE 가 FF 없음 87.6 → PGNN FF 47.9 → PGNN FF + 속도 FF 3.4 code 입니다 (RPC 에 앞당긴 목표와
`inj_post` 를 직접 준 것과 Feedback 최대 차 0).
시뮬레이터 `tools/check.py` (플러그인, 실시간 엔진, 화면 자가 진단) 도 모두 통과합니다.

## Model A 충분성 진단 (`diagnose`)

서보 필터 뒤(DAC)에 FF 를 넣을 수 있다면 Model A (n_b = 1) 로 충분한지, 아니면 과거 DAC 가 필요한(Model B) 플랜트인지 판정합니다.

1. **dither 차분 주파수 응답**: 같은 기준 궤적을 dither 없이/있이 돌린 차이 (Δu, Δy) 로 역모델 H = ΔU/ΔY 를 구하고
   (폐루프 간접법), 같은 데이터·같은 2-fold 분할에서 중첩 모델을 비교합니다.
   - M0: Model A 물리 구조 (z^d L⁻¹ Δ {δ², δ, 1})
   - M1: y 창 FIR (대조군: 센서 LPF 같은 y 쪽 동특성은 여기서 흡수)
   - M2: M1 / A(z), A = 1 − c₁z⁻¹ − c₂z⁻² (과거 u)
   - G_u = 1 − V(M2)/V(M1) 이 문턱(0.25)과 잡음 바닥의 2 배를 넘으면 "구조상 과거 u 필요".
2. **폐루프 확인**: 구조 검정이 양성이면 Model A 클래스 FF(물리 + 정적 기저, 대신호 LS)에 (Ĥ_M2 − Ĥ_M1)·r 증분
   (극점 고유주파수 ½–2 배 대역, FFT 영위상)을 더해 DAC 에 주입하고, 평균 MAE 가 5 % 이상 좋아지면 **B**,
   아니면 **A** ("구조는 있지만 추종에는 영향이 작음") 로 판정합니다. 실제 칩에서도 같은 방식으로 할 수 있습니다.

시간영역에서 u(k) 를 y 창 + u(k−1), u(k−2) 로 그냥 회귀하면 안 됩니다. 20 kHz 의 DAC 는 매끄러워서
u(k) ≈ 2u(k−1) − u(k−2) 가 거의 항등식이므로 플랜트와 상관없이 G_u ≈ 1 (거짓 양성)이 나옵니다.
진단은 이 값을 "(참고)" 로만 출력합니다.

시뮬레이터 검증 (`configs/default.yaml` 의 `diagnose.scenarios`, 약 1 분):

| 시나리오 | 플랜트 | G_u | A 클래스 → +과거 u MAE | 판정 (기대) |
|---|---|---|---|---|
| main / default | 기본 | 0.00–0.02 | (시험 안 함) | A (A) |
| sensor_lpf | 홀 경로 LPF a = 0.8 | 0.02 | (시험 안 함) | A (A) — 대조군 |
| mode_400 | DAC→홀 공진 400 Hz, 0.3 code/DAC | 0.91 | 7.50 → 6.54 | B (B) |
| mode_200 | DAC→홀 공진 200 Hz, 0.5 code/DAC | 0.69 | 10.17 → 7.13 | B (B) |
| mode_1300 | 시뮬레이터 기본 2차 모드 (대역 밖) | 0.00 | (시험 안 함) | A (A) |

데이터 seed 를 바꿔 (11, 23) 다시 돌려도 G_u 는 음성 ≤ 0.03, 양성 0.66–0.97 로 안정적입니다.
mode_400 의 폐루프 개선율은 10–14 % 로 문턱(5 %)에 가까운 편입니다. 코일→홀 결합 보상을 끈 플랜트
(`flux_comp_ratio: 0`) 는 주파수 응답에 과거 u 구조가 보이지만 (G_u 0.67), 선형 증분으로는 FF 가 좋아지지 않아
A 로 나옵니다. 이 경우 "선형 과거 u 항은 도움이 안 된다" 는 뜻이지 "Model A 로 최선" 이라는 뜻은 아닙니다.

계획서와 다른 점: 은닉층이 1 개라 Jacobian 을 해석적으로 계산할 수 있어 PyTorch 대신 numpy 로 구현했습니다.
