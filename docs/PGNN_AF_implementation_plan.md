# PGNN 피드포워드 — 볼 타입 VCM AF 적용 구현 계획서

| 항목 | 내용 |
|---|---|
| 대상 논문 | M. Bolderman et al., *Physics-guided neural networks for feedforward control with input-to-state-stability guarantees*, arXiv:2301.08568v2 (2023) |
| 대상 시스템 | 볼 타입 VCM + 내장 Hall 폐루프 AF 드라이버 IC (예: DW9827C), IC 내부 PID 폐루프 |
| 범위 | PGNN 모델 구현만 다룹니다. 물리 모델, 데이터셋 취득, Extrapolation 증강, 비용 함수, ISS 보장, 하이퍼파라미터를 포함합니다 |
| 범위 밖 | 피드포워드 주입 경로나 Hall 데이터 접근 방법 같은 IC 레지스터 이슈. 이 문서는 u, y 를 로깅할 수 있고 u 에 신호를 더할 수 있다고 가정합니다 |
| 참고 자료 | `../DW_Anatech_Control_System_(외부공유).pdf`, `../KETI_release/Servo Controller Simulator/doc/*`, `.../npu_learn/학습데이터_취득_방법론.md` |

본문에서 "식 (n)"은 논문의 식 번호입니다. "가정값"이라고 적은 수치는 시뮬레이터 기본값에서 나온 예시이므로, 실측이나 플랜트 피팅 값으로 교체해야 합니다.

> **구현 상태 (2026-12-01)**: 이 계획은 `src/pgnn_af` 에 구현되어 있고 `uv run pgnn-af all` 로 실행됩니다 (README 참고).
> 구현하면서 계획과 달라진 점과 그 근거는 **부록 B** 에 정리했습니다.

---

## 0. 한눈에 보기

```
[기준 궤적 r]──▶ φ_ff(k) ──▶ PGNN  û = f_phy(θ_phy, φ) + f_NN(θ_NN, T(φ)) ──▶ u_ff ──▶ (+ PID) ──▶ 플랜트
                              ▲ 학습: V = V_MSE + V_reg + γ·V_phy   (식 35)
                              │        └ Z^N: 폐루프 로그 (u, y)
                              │        └ Z^E: 데이터가 없는 운전 조건 (Algorithm 1)
                              └ ISS: 학습 전 Schur/NMP 처리 → 학습 중 Lipschitz 제약 → 학습 후 인증 (Thm 4.1)
```

**두 가지 모델 변형**을 단계적으로 구현합니다.

| 변형 | 논문 대응 | u 의 정의 | 구조 | ISS |
|---|---|---|---|---|
| **Model A** | 5.1절 (CLM) | DAC 출력. 서보 필터와 리밋을 거친 뒤의 코일 전류 지령 | n_b = 1. 과거 u 를 쓰지 않는 정적 사상이고, 물리 항은 질량·마찰·복원력·중력 | 자명하게 성립합니다. 출력 bound 만 계산합니다 |
| **Model B** | 5.2절 (NMP 예제) | 주입 지점 신호. 서보 필터 앞, PID 합과 같은 위치 | n_b > 1. ARX 선형 물리 항 + 비선형 항 | Schur/NMP 처리와 Lemma 4.1 제약 학습, Theorem 4.1 인증이 필요합니다 |

- Model A 로 논문 5.1절의 결과(물리 FF 대비 MAE 약 2배 개선, 외삽 강건성)를 먼저 재현합니다.
- 서보 필터, 센서 지연·LPF, 2차 구조 모드, 코일 결합까지 모델에 넣어야 할 때 Model B 로 확장합니다. 이 경우 역모델이 불안정해지기 쉬워서 4장 ISS 절차가 실제로 필요해집니다.

**npu_learn T2 방식과의 차이**: T2 방식은 스텝 조건마다 최적화로 정답 파형을 찾습니다. PGNN 은 **폐루프 로그 (u, y) 자체가 학습 라벨**이므로 정답 탐색이 필요 없습니다. 또한 기준 궤적의 매 샘플에서 u_ff 를 계산하므로, 스텝 크기·위치·자세가 달라도 같은 모델 하나로 대응합니다.

**동운 자료에서 제기된 문제와 PGNN 구성요소의 대응**

| 동운 자료의 문제 | PGNN 에서 대응하는 항 |
|---|---|
| 느린 액추에이터에 Kick 이 필요함 (p.8) | 가속 항 θ_m·Δδ²r 이 기준 궤적의 가속 구간에서 Kick 을 자동으로 만듭니다 |
| 이동거리에 따라 응답이 다름 (p.9) | 비선형 마찰과 복원력을 NN 레이어가 학습하고, 역모델이 정확하면 거리와 무관해집니다 |
| 자세·방향에 따라 응답이 다름 (p.10) | 중력 항 θ_g·s_θ, 쿨롱 항 θ_c·sgn, 자세를 입력으로 받는 NN |
| 사인 추종 시 양 끝에서 힘·복원력 부족 (p.11) | 복원력 항 θ_k·x 와, 위치에 따라 달라지는 NN 보정 |

---

## 1. 대상 시스템과 신호 정의

### 1.1 기호와 단위

| 기호 | 의미 | 단위 (권장 내부 단위) |
|---|---|---|
| k | 샘플 인덱스. 제어 주파수는 f_c 이고 Ts = 1/f_c | 시뮬레이터 f_c = 20 kHz (실물 약 20.16 kHz). OIS 칩(DW9786)은 15 kHz |
| y(k) | 위치 feedback. 펌웨어 보상(Coil flux, Linearity)을 거친 값 | code. 시뮬레이터는 14 bit ±8192, 실물 펌웨어는 13 bit |
| u(k) | 입력. Model A 는 DAC code, Model B 는 주입 지점 code | DAC code (±4096) |
| r(k) | 기준 궤적. y 가 따라가야 할 목표 | code |
| s_θ(k) | **광축 방향 중력 성분** (단위 g, −1 ~ +1) | – |
| 시간 미분 | 내부 계산은 **ms 단위**로 합니다. 속도는 code/ms, 가속도는 code/ms² | 회귀 행렬의 조건수를 줄이기 위해서입니다 |

> **자세 기준 주의**: 두 자료의 각도 기준이 서로 다릅니다.
> - 시뮬레이터: 0° = 수평, 중력 = m·9.8·sin(자세)
> - 동운 슬라이드 p.10: 0° = 렌즈가 위를 향함
>
> 그래서 모델 입력은 각도 대신 **s_θ (광축 방향 중력 성분)** 하나로 정의합니다.
> - 시뮬레이터: s_θ = sin(θ_sim)
> - 실기: 휴대폰 IMU 중력 벡터를 광축에 투영한 값

### 1.2 u 와 y 를 어디서 정의할 것인가

- **y 는 보상 후 feedback 을 씁니다.** 컨트롤러가 실제로 추종하는 신호이고, 실물 툴의 Position 과 같은 기준입니다.
  - Coil flux 보상이 꺼진 로그라면, 플랜트 피팅에서 얻은 결합 기울기로 전처리 단계에서 y ← y − κ·LPF(u) 를 적용합니다.
  - 남은 코일 결합은 u 에 직접 의존하므로, n_b = 1 인 Model A 로는 표현하지 못합니다. ARX 구조인 Model B 는 선형 결합 성분을 계수에 흡수할 수 있습니다.
- **u 의 정의에 따라 모델 차수가 달라집니다.** 시뮬레이터에서 NN 출력은 `PID 합 + NN → 서보 필터 → DAC 리밋 → 플랜트` 위치에 더해집니다 (npu_learn 과 같은 위치).
  - **Model A**: u = DAC (필터 뒤). 플랜트만 모델링하면 되므로 n_b = 1 입니다.
    - 배치할 때는 펌웨어가 알고 있는 서보 필터 F(q) 의 역 F⁻¹ 을 PGNN 출력 뒤에 붙입니다. 이 역필터는 **고정 연산자**이고 학습하지 않습니다.
    - F 가 LPF1 뿐이면 F⁻¹ 은 FIR 이라서 안정합니다.
    - F 에 노치 같은 2차 IIR 이 있으면 F 의 영점이 역필터의 극점이 됩니다. 이 경우 F⁻¹ 의 안정성을 따로 확인하거나 Model B 로 갑니다.
  - **Model B**: u = 주입 지점 신호. 서보 필터, 2차 모드, 센서 동특성을 한꺼번에 식별하므로 n_b > 1 이 되고 ISS 절차가 필요합니다.
- **로깅 항목**: r, u_inj (필터 앞), u_dac (필터 뒤), y (보상 후), y_raw (보상 전), s_θ. 시뮬레이터에서는 진짜 위치 x 도 함께 남깁니다 (진단용).

---

## 2. 물리 모델 설계

### 2.1 연속시간 운동방정식 (볼 타입 AF, moving magnet)

플랜트의 물리적 구성은 다음과 같습니다.
- 캐리어(렌즈와 자석)는 볼 위에서 광축 방향으로 움직입니다.
- 요크가 자석을 끌어당겨 예압(preload)을 걸고, 동시에 광축 방향 복원력도 만듭니다.
- 스프링은 없거나 약합니다.

시뮬레이터 플랜트(설명서 2장)와 같은 구조로 다음 식을 씁니다.

$$
m\ddot x = K_f c_I\,u \;-\; b\dot x \;-\; F_c\,\mathrm{sgn}(\dot x) \;-\; F_r(x) \;-\; m g\, s_\theta \;+\; d(\cdot)
$$

각 항의 의미는 다음과 같습니다.
- c_I = I_lim / DAC_FS: DAC code 를 전류로 바꾸는 계수
- F_r(x) ≈ k(x − x₀): 요크에 의한 복원력의 선형 근사
- d(·): 모델링하지 않은 성분. 아래 항목들이 여기에 들어가며, **NN 레이어가 학습할 대상**입니다.
  - Stribeck, 미끄러지기 전 탄성(LuGre / 다중 요소)
  - 위치에 따라 달라지는 K_f(x)
  - 복원력의 비선형성
  - 자세에 따라 달라지는 예압 마찰
  - 스트로크 끝 효과
  - 남은 코일 결합과 Hall 비선형

### 2.2 역모델: 파라미터에 선형(LIP)인 형태

양변을 K_f·c_I 로 나누면 u 단위의 역모델이 됩니다.

$$
u = \theta_m\ddot x + \theta_b\dot x + \theta_c\,\mathrm{sgn}(\dot x) + \theta_k x + \theta_0 + \theta_g s_\theta \;+\; g(\cdot)
$$

| 파라미터 | 물리 의미 | 시뮬레이터 기본값으로 본 크기 (가정값) |
|---|---|---|
| θ_m = m/(K_f c_I) | 관성 | m = 2 g, K_f = 10 N/A, c_I = 200 mA/8192 이면 약 2×10⁻⁷ DAC/(code/s²). 1000 code 를 1 ms 에 움직일 때 약 800 DAC |
| θ_b = b/(K_f c_I) | 점성 | 작음 |
| θ_c = F_c/(K_f c_I) | 쿨롱 마찰 | F_k = 6.5 mN 이면 약 27 DAC |
| θ_k = k/(K_f c_I) | 복원 강성 | k = 50 N/m 이면 스트로크 끝에서 약 ±41 DAC |
| θ_0 | 오프셋 (복원력 중립점, Hall 오프셋) | – |
| θ_g = m g/(K_f c_I) | 중력 | gravity_gain = 1 이면 약 80 DAC |

**설계 원칙**
1. **물리 레이어는 반드시 LIP 형태로 만듭니다.** 그래야 식 (26)–(29)의 최적 초기화(Prop. 3.2)를 닫힌해로 쓸 수 있습니다. sgn 을 부드럽게 바꾸는 tanh(v/v_s) 를 쓰더라도 v_s 는 학습 파라미터가 아니라 고정 하이퍼파라미터로 둡니다.
2. **물리적 일관성 검사**: 위치를 code 단위로 쓰면 θ_g/θ_m = g/ρ 이어야 합니다 (ρ = µm/code, 시뮬레이터는 400/16384 µm). 식별된 값이 이 비율에서 크게 벗어나면, 데이터 여기가 부족하거나 단위가 어긋난 것입니다.
3. **선택 항 (P1+)**: 동운 슬라이드 p.10 처럼 자세에 따라 예압 마찰이 바뀌는 현상이 실기에서 두드러지면 sgn(ẋ)·c_⊥ 를 추가합니다. c_⊥ 는 예압 방향의 중력 성분입니다. 기본 모델에는 넣지 않고, 2.6절 잔차 분석에서 필요성이 확인될 때만 넣습니다.
4. **시뮬레이터 주의**: 시뮬레이터의 `gravity_gain` 기본값은 20 입니다 (원본 모델 값). 실제 중력에 맞추려면 1 로 바꿉니다.

### 2.3 이산화 (Model A, 논문 식 (53)과 같은 방식)

$$
\delta := \frac{q - q^{-1}}{2T_s},\qquad \Delta := \frac{q+1}{2}\ (\text{ZOH 반 샘플 지연 근사}),\qquad \hat x(k) := L^{-1}(q)\,q^{d}\,y(k)
$$

- **알려진 동특성은 고정 연산자로 물리 레이어 안에 넣고 학습하지 않습니다.** 센서 경로의 지연 d 샘플과 센서 1차 LPF L(q) = (1−a)/(1−a q⁻¹) 가 여기에 해당합니다. L⁻¹ 은 FIR 이므로 n_b 는 늘지 않고 n_a 만 1 늘어납니다.
- 물리 회귀벡터는 다음과 같습니다.

$$
T_\text{phy}(\phi(k)) = \Delta\big[\,\delta^2\hat x,\ \delta\hat x,\ \mathrm{sgn}(\delta\hat x),\ \hat x,\ 1,\ s_\theta\,\big]^{\!T}(k),\qquad \theta_\text{phy}=[\theta_m,\theta_b,\theta_c,\theta_k,\theta_0,\theta_g]^T
$$

- 회귀 창은 φ(k) = [y(k+n_k+1), …, y(k+n_k−n_a+1)] 에 s_θ(k) 를 더한 것입니다.

| 조건 | n_a | n_k | 창 범위 |
|---|---|---|---|
| 기본 (지연·LPF 없음) | 5 | 2 | y(k+3) … y(k−2) |
| 지연 d 와 1차 LPF 가 있을 때 | 6 | 2+d | y(k+3+d) … y(k−3+d) |

- 피드포워드로 쓸 때는 y 대신 r 을 넣어 φ_ff 를 만듭니다. 따라서 **기준 궤적을 n_k+1 샘플 미리 알아야** 합니다 (논문의 Reference preview 가정).

### 2.4 NN 레이어 (Model A)

논문 식 (57)처럼 물리적으로 의미 있는 특징을 입력으로 씁니다.

$$
f_\text{NN}(\theta_\text{NN},T(\phi)) = W_2\tanh\!\big(W_1\,\mathrm{norm}(\Delta[\hat x,\delta\hat x,\delta^2\hat x],\ s_\theta) + B_1\big)\ (+B_2)
$$

- 입력은 4개, 은닉층은 1개, 활성함수는 tanh 입니다. 은닉 뉴런 수 n₁ 은 8장 방법으로 정합니다.
- norm 은 z-score 정규화이고, 평균과 표준편차는 **Z^N 학습 분할에서만** 구합니다.
- **출력 bias B₂ 는 넣지 않는 것을 기본으로 합니다.** 물리 레이어의 θ₀ 와 똑같은 상수항이라 과파라미터화가 심해지고, 식 (29)의 M 행렬 조건수도 나빠집니다.

### 2.5 Model B (ARX 물리 항 + 비선형 항, 논문 식 (39)와 (51))

$$
\hat u(k) = \theta_y^T\phi_y(k) + \theta_{u}^T\phi_u(k) + \theta_c\,\Delta\mathrm{sgn}(\delta y) + \theta_g s_\theta + \theta_0 + f_\text{NN}\big(\theta_\text{NN},T(\phi_y, s_\theta\,[,\phi_u])\big)
$$
$$
\phi_y=[y(k+n_k+n_{pw}+1),\dots,y(k+n_k-n_a+1)],\qquad \phi_u=[u(k-1),\dots,u(k-n_b+n_{us}+1)]
$$

- 논문 4장 표기로는 θ_r 이 θ_y 와 비선형 항 계수에, θ_uff 가 θ_u 에 해당합니다. sgn 항과 중력 항은 기준 궤적에만 의존하므로 외부 입력 쪽에 속하고, ISS 조건(A 행렬)에는 영향을 주지 않습니다 (Remark 4.3).
- **NN 입력은 기본적으로 φ_u 를 빼고 기준 궤적 쪽 특징만 씁니다.** 이렇게 하면 K_uff = 0 이 되어 ISS 가 선형 부분의 Schur 조건만으로 결정됩니다. φ_u 를 NN 에 넣는 확장형은 Lemma 4.1 제약 학습이 필요합니다 (7장).
- **차수 정하기**
  - n_k: 지연 추정으로 정합니다.
  - n_a, n_b: 정방향 플랜트 차수에서 시작합니다. 강체 2차 + 센서 LPF + 2차 모드 + 서보 필터 차수입니다. 시뮬레이터의 `fit_linear` 결과를 참고하고, 검증 MSE 가 더 이상 줄지 않는 지점에서 멈춥니다.
- **역모델이 불안정해지는 이유**: 20 kHz 처럼 빠르게 샘플링하면 ZOH 이산화의 샘플링 영점이 생깁니다. 상대차수가 3 이면 영점이 약 −3.7 로 단위원 밖입니다. 2차 모드처럼 병렬 경로가 있으면 비최소위상 영점도 생길 수 있습니다. 이 영점들이 역모델의 **불안정 극점**이 되므로 A(θ_uff) 가 Schur 가 아닐 가능성이 높습니다. 7.2절 절차로 처리합니다.

### 2.6 물리 파라미터 θ*_phy 식별 (식 (9), (10), (12))

1. 최소제곱으로 θ* = argmin (1/N) Σ (u_i − θᵀT_phy(φ_i))² 를 구합니다 (`numpy.linalg.lstsq`). 이 값은 **물리 기반 FF 베이스라인**으로도 쓰고, 정규화 기준점으로도 씁니다.
2. 함께 출력할 항목
   - 표준오차 SE_j = sqrt(σ̂²[(ΦᵀΦ)⁻¹]_jj)
   - 회귀 행렬의 조건수
   - θ_g/θ_m 일관성
3. **잔차 분석** e_i = u_i − f_phy(θ*, φ_i). 아래처럼 나눠서 그립니다. 이 그림은 NN 이 학습해야 할 구조 오차 g(φ) (식 (20))를 미리 보여 주고, 논문 Fig. 2 와 같은 진단 역할을 합니다.
   - 위치에 대해 그리기 (속도 부호별로 나눠서)
   - 속도에 대해 그리기
   - s_θ 에 대해 그리기
   - x·ẍ 와의 상관 (K_f 가 위치에 따라 변하는지 확인)
4. 잔차에 깨끗한 물리 구조가 크게 보이면 해당 회귀 항을 물리 레이어에 추가합니다 (2.2절 P1+). 나머지는 NN 에 맡깁니다.

---

## 3. 학습 데이터셋 Z^N 획득

### 3.1 원칙 (논문 5.1절에 AF 특성을 더한 것)

- **폐루프에서 취득합니다.** IC 의 PID 를 켠 채로 기준 궤적을 넣고, 일부 구간에서는 입력에 dither 를 더합니다 (논문: 실험 후반부에 백색잡음).
- **운전 조건을 덮도록 설계합니다.** 위치, 속도, 가속도, 방향, 자세가 모두 포함되어야 합니다 (Assumption 3.2 지속 여기). 특히 **자세 s_θ 를 바꾸지 않으면 θ₀ 와 θ_g 를 서로 구분할 수 없습니다.** 이때 식 (29)의 M 행렬이 특이해집니다.
- **피드포워드는 아직 쓰지 않습니다** (논문과 같은 조건).

### 3.2 실험 세트

| 세트 | 기준 궤적 | 목적 | 비고 |
|---|---|---|---|
| **D1 프로파일 이동** | 3차(jerk 제한) S-curve 점대점 이동. 여러 시작 위치 × 스텝 크기 (±50 ~ ±8000 code) × 방향 × 프로파일 속도, 이동 사이 정지 10–30 ms | 관성·마찰·Kick 동특성. 주 학습 데이터 | AF 실사용 조건(1000–2000 code 이동)을 중심으로 합니다. 작은 스텝(50–300)은 마찰 영역이라 포함합니다 |
| **D2 등속 스윕** | 스트로크를 가로지르는 삼각파. 1 ~ 100 code/ms 의 여러 속도 | 위치에 따른 마찰과 복원력 (논문 CLM 실험, 시뮬레이터의 "폐루프 원시 스윕") | 위치 의존성을 식별합니다 |
| **D3 사인 추종** | 여러 주파수(예: 5–100 Hz)와 진폭 | 방향 전환과 양 끝 동작 (동운 p.11) | |
| **D4 dither** | D1–D3 의 **후반부**에 u 주입 지점으로 주기적 multisine 을 더함 | 지속 여기와 SNR 확보 (논문 식 (7)의 데이터 조건) | 3.4절 참고 |
| **정지 구간** | 각 위치에서 정지 (D1 의 정지 구간 포함) | 유지 DAC 로 θ_k, θ₀, θ_g 식별 | 동운 문서의 "중앙 유지 DAC" 와 같은 정보 |

- **자세**: 시뮬레이터에서는 θ_sim ∈ {−90°, −45°, 0°, +45°, +90°} (s_θ = −1, −0.71, 0, 0.71, 1) 로 각 세트를 반복합니다. ±30°, ±60° 는 시험용으로 남겨 둡니다. 실기에서는 회전 지그를 씁니다.
- **반복**: 같은 주기 블록을 P 번(4–8회) 반복합니다. 그러면 평균을 내서 잡음을 줄일 수 있고(SNR 이 √P 배 좋아짐), 반복 간 분산으로 잡음 수준도 추정할 수 있습니다.
- **기준 궤적 생성기** (`reference/profiles.py`)
  - 3차 S-curve 의 파라미터는 v_max, a_max, j_max 입니다. 동운 방법론의 critically damped 곡선 y_ref(t) = Y₀ + A[1 − (1+t/τ)e^{−t/τ}] 도 선택지로 둡니다.
  - **실행 가능성 제약**: |θ*_m·a_max| + |정적 항| ≤ 0.8 × DAC 리밋 (4096). θ*_m 은 예비 실험에서 얻은 값을 씁니다.
  - 가속도 범위 예시 (시뮬레이터 기본 플랜트 기준 가정값): a_max ∈ {250, 500, 1000, 2000, 4000} code/ms². 1000 code 이동이면 이동 시간이 약 0.5–4 ms 이고, 관성 항이 약 50–800 DAC 입니다.
- **안전 규칙** (npu_learn 방법론 5.4절)
  - 시작점과 도착점은 스트로크 양 끝에서 1000 code 이상 떨어뜨립니다.
  - 스토퍼에 닿거나 DAC 가 포화된 샘플은 학습에서 제외합니다.
  - 스텝 전에 렌즈를 충분히 정지시킵니다 (≥ 100 ms 권장).

### 3.3 데이터 양

- 논문은 1 kHz 로 146 s, N = 146k 를 썼습니다.
- AF 는 20 kHz 이므로 자세 5개 × 세트당 약 20 s ≈ 2M 샘플이 됩니다.
- Model A 는 창(window) 단위의 정적 사상이라 연속성이 필요 없습니다. 그래서 **stride 서브샘플링으로 학습 행 수를 약 3–5×10⁵ 개로 줄여도** 정보 손실이 작습니다. 정지 구간의 중복 샘플은 비중을 낮춥니다.

### 3.4 dither 설계

- **신호**: random-phase multisine, 주기는 블록 길이와 같게 하여 반복 평균이 가능하도록 합니다. 대역은 약 10 Hz – 2 kHz (2차 모드 위로는 넣지 않음), crest factor ≤ 3.
- **크기**: 초기 RMS 는 θ_c 의 1–2배 (시뮬레이터 기준 약 30–60 DAC) 로 시작합니다. 위치 흔들림이 50–100 code 이내가 되도록 조정합니다. 논문은 마찰과 비슷한 크기의 dither 를 썼습니다 (분산 50 N²).

### 3.5 전처리 파이프라인 (`data/preprocess.py`)

1. **시간축 검증**: 일정 간격으로 스텝을 준 로그에서 Ts 를 확인합니다. 시뮬레이터 설명서에 "20 kHz 로 찍혔는데 15 kHz 기준으로 표시된" 사례가 있습니다.
2. **단위 확인**: 위치 bit 수(13/14 bit)와 DAC 스케일을 맞춥니다. 설명서 표 6 기준으로, 어긋나면 루프 이득이 2배 차이 납니다.
3. **y 결정**: 보상 후 feedback 을 씁니다. 보상이 꺼진 로그라면 오프라인으로 보상합니다.
4. **지연 n_k 추정**: 물리 모델 LS 에서 d 를 0, 1, 2, … 로 바꿔 가며 MSE 가 최소인 값을 고릅니다. 상호상관으로 교차검증합니다.
5. **사전 필터 (prefilter)**: u 와 y 에 **같은** 영위상 저역필터를 적용합니다 (4차 Butterworth, `filtfilt`).
   - 필요한 이유: 미분 잡음과 양자화를 줄이기 위해서입니다. 논문 Fig. 13c 에서 가속도 양자화 때문에 성능이 떨어진 문제와 같습니다.
   - 양자화 기준식: Δa_q = q_y/(2Ts)². 14 bit (0.0244 µm), 20 kHz 이면 약 2.4 m/s² 입니다. Hall 잡음 σ = 2 code 이면 δ² 의 잡음 표준편차는 약 12 m/s² 로 훨씬 큽니다.
   - 차단주파수 f_pf 는 {300, 500, 800, 1200} Hz 를 스캔해서, **θ*_phy 가 평탄해지고 2차 모드(기본 1.3 kHz)보다 낮은 값**을 고릅니다.
   - FF 로 쓸 때는 r 이 매끈하므로 필터를 적용하지 않습니다.
6. **제외 구간**: 워밍업, 스토퍼 접촉, DAC 포화, 큰 외란 구간을 뺍니다.
7. **회귀 행렬 생성** (`data/regressors.py`): φ_i, T_phy(φ_i), NN 입력 T(φ_i) 를 만듭니다. FF 에서도 **같은 코드 경로**를 써서 r 로 φ_ff 를 만듭니다.
8. **반복 평균** (선택): 주기 실험이면 블록 평균을 냅니다. 폐루프 잡음이 회귀자와 출력 사이에 상관을 만들어 생기는 편향(errors-in-variables)을 줄여 줍니다.

### 3.6 분할

- **학습/검증**: Z^N 을 무작위 샘플 70 / 30 으로 나눕니다. 검증 데이터는 early stopping 에만 씁니다 (논문 5장과 같은 방식).
- **시험**: 학습에 쓰지 않은 **별도 실험**을 씁니다. 학습에 없던 궤적, 자세(±30°, ±60°), 스텝 크기를 넣습니다. 9장의 평가 세트입니다.
- **의도적 데이터 제한 (외삽 시험용, 시뮬레이터에서)**: 논문 Fig. 7 처럼 학습 영역을 일부러 좁힙니다. 예를 들어 |p| ≤ 5000 code, 속도 ≤ 0.6 v_max, 자세 {−90°, 0°, +90°} 만 씁니다. 그 바깥은 4장의 Z^E 와 시험 세트로만 다룹니다.

### 3.7 Phase 0: 시뮬레이터로 생성하기 (KETI Servo Simulator)

- **환경**: Python **3.10** 이 필요합니다. `servo_core` 가 cp310 `.pyd` 로 제공되기 때문입니다. npu_learn 과 같은 방식으로 sys.path 를 잡습니다.
- **호출 패턴** (`npu_learn/label_gen.py` 와 같음)
  ```python
  c = core.defaults_of(core.COMMON_GROUPS); c.update(core.servo_defaults())
  c.update(theta_deg=..., gravity_gain=1.0, ...)          # 플랜트·자세·고정소수점 설정
  p = pid_config.apply(core.defaults_of(PID.PARAMS))       # IC PID 프로필
  class PIDInj(PID):                                       # dither / FF 주입 (PID 합 위치 = 서보 필터 앞)
      W = inj
      def update(self, inp): return PID.update(self, inp) + self.W[inp.k]
  o = core.run_loop(c, PIDInj, p, T, TH)                   # T: 기준 궤적(목표) 배열, TH: 자세 배열
  ```
  - 출력 dict 에서 `'fb'` 키는 확인했습니다. DAC (필터 뒤), PID 합 (필터 앞), 진짜 위치의 키 이름은 **확인이 필요합니다.** 방법론 문서 10장에 따르면 해당 시계열은 저장되므로 키는 존재합니다.
- **플랜트 설정**: 마찰 모델은 설명서 표 4 가 우선 추천하는 LuGre 를 씁니다. 그 밖의 설정은 다음과 같습니다.
  - 위치별 복원력 표, 코일 결합, Hall 비선형, 센서 LPF·지연, 2차 모드를 **켭니다**. 그래야 NN 이 배울 구조 오차가 생깁니다.
  - gravity_gain = 1, Hall 잡음 σ = 1–2 code 로 둡니다.
  - 실물 플랜트 피팅 결과가 있으면 그 값으로 바꿉니다.
- **단위 진리값 확보**: 시뮬레이터는 플랜트 파라미터를 알고 있으므로, 2.2절 표의 θ 참값을 계산해 두고 식별 결과와 비교합니다.

---

## 4. Extrapolation 을 위한 데이터 증강 Z^E (논문 3.3절)

### 4.1 운전 조건 R 정의 (Definition 3.3)

R := Φ_ff ∪ Z^N 입니다. Φ_ff 는 **앞으로 FF 에 들어갈 모든 기준 궤적의 회귀 점 집합**입니다.
- 구현에서는 **기준 궤적 라이브러리** (`reference/library.py`) 로 Φ_ff 를 만듭니다.
  - 사용 스트로크 전체(실사용 14 bit 1000–15000 = 시뮬레이터 −7192 ~ +6808)
  - 계획된 모든 스텝 크기와 프로파일 속도
  - s_θ ∈ [−1, 1] 범위의 조밀한 격자
- 이 방식의 장점은 두 가지입니다. 상자(box) 형태의 R 과 달리 **물리적으로 가능한 (위치, 속도, 가속도) 조합만** 들어갑니다. 또 각 점이 실제 창(window) 이므로 φ^E 를 따로 합성할 필요가 없습니다.
- **거리 계산용 특징 공간**: z = (Δx̂, Δδx̂, Δδ²x̂, s_θ) 입니다. 축마다 R 의 범위로 [0, 1] 정규화합니다. 단위가 서로 달라 정규화하지 않으면 한 축이 거리를 지배합니다.

### 4.2 Algorithm 1 구현 (`augment/algorithm1.py`)

탐욕적 최원점 샘플링이며, 목적함수는 식 (37) C(ζ) = min_{φ∈Z^N∪Z^E} ‖φ − ζ‖² 입니다.

```python
def design_ZE(Z_N_feat, cand_feat, E_max, eps):
    """Z_N_feat: (N, d) 학습 데이터 특징, cand_feat: (M, d) Φ_ff 후보 (둘 다 [0,1] 정규화)"""
    d2 = cKDTree(Z_N_feat).query(cand_feat)[0] ** 2       # 각 후보의 Z^N 까지 최소 거리²
    sel = []
    while len(sel) < E_max:
        j = int(np.argmax(d2))
        if d2[j] <= eps: break                              # 정지 조건: max-min 거리 ≤ ε
        sel.append(j)
        d2 = np.minimum(d2, ((cand_feat - cand_feat[j]) ** 2).sum(1))   # 증분 갱신 O(M)
    return np.array(sel)
```

- **후보 수**: M ≈ 10⁵ – 10⁶ 입니다. 라이브러리 궤적을 stride 로 서브샘플링하고, 학습 데이터 쪽은 KD-tree 를 씁니다.
- **ε 결정**: Z^N 내부의 최근접 이웃 거리 중앙값을 d_NN 이라 할 때 ε = (2·d_NN)² 로 둡니다. 그러면 Z^N ∪ Z^E 의 밀도가 Z^N 과 비슷해집니다 (논문 Fig. 7 의 모습).
- **E_max 결정**: 0.1 – 0.3 N 을 상한으로 두고, 대개 ε 조건이 먼저 걸리도록 합니다.

### 4.3 φ^E 와 물리 목표값

- **Model A**: 선택된 라이브러리 창 φ^E_i 를 그대로 씁니다. 목표값은 u^E_i = f_phy(θ*_phy, φ^E_i) 입니다.
- **Model B**: φ^E 에 과거 입력 φ_u 가 필요합니다. 라이브러리 기준 궤적을 **물리 FF (θ*) 로 순차 시뮬레이션**해서 u_ff 이력을 만들고 (`augment/phys_sim.py`), 그 이력으로 창을 구성합니다. 논문 Remark 1.1 (ii) 의 "simulated outputs of physics-based models" 에 해당합니다.
  - 물리 FF 가 불안정하면 시뮬레이션이 발산합니다. 그래서 **7.2절 NMP 처리를 먼저** 끝낸 뒤 이 단계를 진행합니다.
- NN 입력 정규화에는 **Z^N 통계를 그대로** 씁니다. Z^E 는 그 범위 밖에 있는 것이 목적이기 때문입니다.

### 4.4 정규화 항 (식 (36))

$$
V_\text{phy}(\theta,Z^E)=\frac1E\sum_{i=0}^{E-1}\big(f_\text{phy}(\theta^*_\text{phy},\phi^E_i)-\hat u(\theta,\phi^E_i)\big)^2
$$

- **PINN 과의 차이**: PINN (식 (14), (15)) 은 **학습 데이터 위에서** 물리 모델을 따르도록 합니다. 여기서는 **데이터가 없는 영역에서만** 물리 모델을 따르도록 합니다. 데이터가 있는 영역의 정확도는 잃지 않으면서 외삽을 물리 모델에 맡기는 구조입니다.

---

## 5. 비용 함수 구현 (`loss/costs.py`)

### 5.1 정의

| 이름 | 식 | 쓰는 곳 |
|---|---|---|
| V_MSE | (1/N) Σ (u_i − û(θ, φ_i))² — 식 (10) | 모든 모델 |
| V_reg | ‖ blkdiag(Λ_NN, Λ_phy) (θ − [0; θ*_phy]) ‖² — 식 (19) | PGNN, NN, PINN |
| V_phy (Z^E) | 식 (36) | PGNN (γ>0), PINN |
| V_phy (Z^N) | (1/N) Σ (f_phy(θ*, φ_i) − û_NN(φ_i))² — 식 (15) | PINN 베이스라인 |

| 모델 | 총비용 |
|---|---|
| **PGNN** | V_MSE + V_reg + γ·V_phy(Z^E) — 식 (35). γ = 0 이면 식 (18) |
| **NN 베이스라인** (식 (56)) | V_MSE + λ‖θ_NN‖². 입력은 원시 y 창 (논문 NN 과 같음) |
| **PINN 베이스라인** | V_MSE + c·V_phy(Z^N) + λ‖θ_NN‖² + γ·V_phy(Z^E). 논문 값 c = 0.5, γ = 0.1 |
| **물리 베이스라인** | V_MSE 만 씀 (닫힌해 LS) |

### 5.2 LM 용 잔차 벡터

V = ‖ρ‖² 가 되도록 잔차를 쌓습니다.

```python
def residuals(model, D, E, lam_vec, theta_bar, gamma):
    r_data = (D.u - model(D.Tphy, D.x)) / sqrt(D.N)                    # √(1/N)·(u − û)
    r_reg  = lam_vec * (model.flat_params() - theta_bar)                 # Λ 대각 → 원소곱
    r_phy  = sqrt(gamma / E.n) * (E.u_phy - model(E.Tphy, E.x))          # γ=0 이면 생략
    return torch.cat([r_data, r_reg, r_phy])
```

- Λ_NN = λI 이고 Λ_phy 는 대각이므로, 정규화 행렬이 블록대각입니다. 그래서 식 (27)의 교차항 Λ 가 0 이 되고, Prop. 3.2 의 (32) 보장(물리 모델보다 데이터 적합이 나쁘지 않음)이 그대로 성립합니다.
- **θ̄ (기준점)**: 물리 파라미터 위치에는 θ*_phy, NN 파라미터 위치에는 0 을 둡니다.

### 5.3 PGNN 모듈 스케치 (`model/pgnn.py`)

```python
class PGNN(nn.Module):           # torch.float64
    def __init__(self, n_phy, n_in, n_hidden, out_bias=False, eq_shift=False, x_zero=None):
        self.theta_phy = Parameter(zeros(n_phy))
        self.W1 = Parameter(glorot(n_hidden, n_in)); self.B1 = Parameter(zeros(n_hidden))
        self.W2 = Parameter(zeros(n_hidden))      # 식 (28)로 채움
        self.B2 = Parameter(zeros(1)) if out_bias else None
        self.eq_shift, self.x_zero = eq_shift, x_zero   # Model B: f_NN(T(0)) = 0 강제 (Assumption 4.1)
    def hidden(self, x):
        h = torch.tanh(x @ self.W1.T + self.B1)
        if self.eq_shift: h = h - torch.tanh(self.x_zero @ self.W1.T + self.B1)
        return h
    def forward(self, Tphy, x):
        out = Tphy @ self.theta_phy + self.hidden(x) @ self.W2
        return out + self.B2 if self.B2 is not None else out
```

---

## 6. 학습 절차

### 6.1 최적 초기화 (식 (26)–(29), Prop. 3.2, Remark 3.3)

은닉층 파라미터 θ_NL = (W₁, B₁) 가 주어지면, 출력층과 물리 파라미터 θ_L = [W₂ (, B₂), θ_phy] 는 선형이므로 정규화된 최소제곱 닫힌해로 구합니다. 아래 식은 γ>0 일 때의 Remark 3.3 확장까지 포함합니다.

$$
M=\tfrac1N\Phi_L^T\Phi_L+\tfrac{\gamma}{E}\Phi_L^{E\,T}\Phi^E_L+\Lambda_L^2,\qquad
\theta_L=M^{-1}\Big(\tfrac1N\Phi_L^Tu+\tfrac{\gamma}{E}\Phi_L^{E\,T}u^E_\text{phy}+\Lambda_L^2\bar\theta_L\Big)
$$

- Φ_L 의 i번째 행은 [hidden(x_i)ᵀ, (1), T_phy(φ_i)ᵀ] 이고, θ̄_L = [0, (0), θ*_phy] 입니다.
- Λ_L = diag(λI, (λ), Λ_phy) 입니다.
- 7장에서 θ_uff 를 고정하면, 그 부분은 θ_L 에서 빼고 우변으로 옮깁니다.
- **적용 시점**
  1. 무작위 θ_NL⁽⁰⁾ 마다 초기화할 때 적용합니다 (필수).
  2. 학습이 끝난 뒤 θ_L 을 한 번 더 갱신합니다 (필수, 손해가 없음).
  3. 매 epoch 마다 갱신하는 것은 선택입니다 (Variable-projection 방식).
- **진단**: cond(M) 이 매우 크면 지속 여기가 부족한 것입니다 (논문의 해석). 이때는 데이터 구성(자세, 방향 전환)을 다시 봅니다.

### 6.2 최적화기: Levenberg–Marquardt (논문은 MATLAB `lsqnonlin` LM 사용)

파라미터 수는 약 100–200 개로 작고, N 은 약 10⁵–10⁶ 로 큽니다. 그래서 **JᵀJ 를 청크 단위로 누적하는 LM** 을 직접 구현합니다 (`train/lm.py`).

```python
def lm_iteration(theta, mu):
    H, g, V = zeros(p, p), zeros(p), 0.0
    for chunk in data_chunks(50_000):                  # 데이터 행 (+ Z^E 행)
        J, r = jac_and_res(theta, chunk)               # torch.func.jacrev + vmap, float64
        H += J.T @ J;  g += J.T @ r;  V += r @ r
    H += diag(lam_vec**2); g += lam_vec**2 * (theta - theta_bar); V += reg_term(theta)
    while True:
        step = solve(H + mu * diag(diag(H)), -g)
        if cost(theta + step) < V: return project(theta + step), mu / 10   # project: 7장 ISS 사영
        mu *= 10
```

- 1 epoch 는 전체 배치에 대한 LM 반복 1회(받아들여진 스텝)로 정의합니다. 초기 μ 는 10⁻³ 입니다.
- 이 경로가 막히면 `scipy.optimize.least_squares(method='lm')` 를 대안으로 씁니다. 서브샘플한 데이터에 PyTorch 로 계산한 Jacobian 을 넘깁니다.

### 6.3 전체 루프 (`train/trainer.py`)

```
for restart in range(10):                                   # 논문: 10회 무작위 초기화
    θ_NL ← Glorot 무작위 (입력 정규화 후)
    θ_L  ← 식 (28)                                          # Prop. 3.2: 시작부터 물리 모델 이상
    [Model B·ISS] θ_uff ← θ*_uff 고정, NN 사영 (7장)
    for j in 1..J_max (예: 500):
        θ ← LM 반복
        기록 V_train(θ⁽ʲ⁾), V_val(θ⁽ʲ⁾)
        early stop: V_val 이 patience(예: 20) 동안 개선 없음
    θ̂_restart ← argmin_j V_val(θ⁽ʲ⁾)                       # 식 (25) (검증 기준으로 적용)
    θ_L ← 식 (28) 최종 갱신
θ̂ ← argmin_restart V_val
```

### 6.4 Prop. 3.1 해석과 실무 설정

- Λ_NN = 0 이고 Λ_phy 가 full rank 이며 Assumption 3.1–3.3 이 성립하면, θ̂_phy = θ*_phy 가 됩니다. 즉 NN 은 구조 오차 g 만 학습합니다.
- 실무에서는 논문처럼 Λ_NN 에 작은 λ 를 둡니다 (CLM 실험은 λ = 10⁻⁵). 그러면 NN 의 과적합을 억제하면서 거의 같은 성질을 유지합니다.
- **학습 후 보고 항목**
  - |θ̂_phy − θ*_phy| / |θ*_phy|
  - f_phy 와 f_NN 의 기여 분해 그림 (논문 Fig. 4)

---

## 7. ISS 보장 절차 (논문 4장)

### 7.1 Model A (n_b = 1)

- 과거 u_ff 를 쓰지 않으므로 상태가 없습니다. 기준 궤적이 유한하면 u_ff 도 유한하므로 ISS 는 자명합니다.
- 그래도 아래 두 가지는 계산해서 보고합니다.
  - **출력 bound**: |u_ff| ≤ Σ_j |θ_j|·sup_R |T_phy,j| + ‖W₂‖₁ (+|B₂|). tanh 의 절댓값이 1 보다 작기 때문입니다.
  - **Lipschitz 벡터** K (식 (44)): 기준 궤적에 잡음이 섞일 때 증폭되는 정도를 나타냅니다.
- 서보 필터 역 F⁻¹ 을 뒤에 붙인다면, F⁻¹ 의 극점이 단위원 안에 있는지 확인합니다.

### 7.2 Model B — 학습 전 (before)

1. **선형 부분 식별**: 식 (51) 구조로 θ*_phy 를 LS 로 구합니다. 처음에는 n_pw = 0, n_us = 0 으로 시작합니다.
2. **Schur 검사**: A(θ*_uff) 를 동반행렬(companion)로 만듭니다. 첫 행은 θ_uffᵀ, 그 아래는 [I, 0] 입니다. 고유값 중 |λ| ≥ 0.99 인 것의 개수를 n_us 로 셉니다. 0.99 는 여유를 두기 위한 기준입니다.
3. **n_us > 0 이면** 아래 세 방법 중 하나를 고릅니다 (4장 끝부분).
   - **(a) 완전 재학습 + 프리뷰 (기본)**: 과거 입력을 n_us 개 줄이고 n_pw ∈ {5, 10, 20, 40} 을 늘려 가며 θ*_phy 를 다시 LS 로 구합니다. Ã 가 Schur(ρ ≤ 0.98) 이면서 검증 MSE 가 더 이상 줄지 않는 가장 작은 n_pw 를 고릅니다. 논문 5.2절에서는 n_pw = 20 이었고, ZPETC 보다 MSE 가 약 4배 작았습니다.
   - **(b) 부분 재학습**: A 의 특성다항식을 안정 인수와 불안정 인수로 나누고, 안정 인수 계수를 θ_uff 로 고정합니다. 그 상태에서 θ_r 만 프리뷰 구조로 다시 LS 합니다. 이 방법은 n_pw 에 조건이 붙지 않습니다.
   - **(c) 안정 근사**: 선형 부분에 ZPETC (또는 ZMETC, NPZ-ignore) 를 적용합니다. 논문은 PGNN 에 어떻게 결합하는지 자세히 적지 않았으므로 **선택 과제**로 둡니다.
4. **Lyapunov 쌍**: Q = I 로 두고 P 를 이산 Lyapunov 방정식으로 구합니다 (`scipy.linalg.solve_discrete_lyapunov(Ã.T, Q)`, ÃᵀPÃ − P + Q = 0).
5. **β 와 bound**: 아래 식을 최대화하는 β 를 (0, 1) 범위의 1차원 탐색으로 구합니다. 식 (48)의 닫힌해와 교차검증합니다.

$$
c_\beta = B^TP\Big(I+\tfrac{1}{\beta\lambda_\min(Q)}\tilde A\tilde A^TP\Big)B,\qquad
b^\star=\max_{\beta\in(0,1)}\frac{(1-\beta)\lambda_\min(Q)}{c_\beta}
$$

### 7.3 Model B — 학습 중 (during), Lemma 4.1

- **θ_uff = θ*_uff 를 고정합니다 (필수).** A, P, c_β 가 모두 θ_uff 에만 의존하기 때문입니다.
  > 논문 Lemma 4.1 본문에는 θ_r = θ*_r 를 고정한다고 적혀 있습니다. 그러나 증명(식 (46), (47))과 5.2절 실험(θ*_uff 로 P 를 계산)을 보면 θ_uff 를 고정해야 성립합니다. 구현은 θ_uff 고정을 필수로 하고, θ_r 고정은 논문 문구를 따르는 보수적 선택지로 둡니다.
- **NN 에 φ_u 를 넣지 않는 기본 구성**이면 K_uff = 0 이므로 제약이 필요 없습니다.
- **φ_u 를 NN 에 넣는 확장 구성**이면 매 LM 스텝 뒤에 **사영(projection)** 을 적용합니다.
  - K 벡터는 정규화된 입력 기준이 아니라 **원래 단위**의 φ 기준으로 계산해야 합니다. 입력이 x = (φ − μ)/σ 로 정규화되어 있으므로 ∂/∂φ = ∂/∂x · diag(1/σ) 입니다.
  - 은닉층이 1개이면 K_uff 는 |W₁| 의 해당 열에 선형으로 비례합니다. 그래서 열을 배율 s 로 줄이면 ‖K_uff‖² 는 s² 배가 되고, **정확한 사영**이 됩니다.

```python
def K_vector(W1, W2, sigma):                     # 식 (44): Π|W_l| · diag(1/σ)
    return (np.abs(W2) @ np.abs(W1)) / sigma     # (n_in,)
def project_iss(W1, W2, sigma, idx_u, b_star, margin=0.95):
    K = K_vector(W1, W2, sigma); s2 = (K[idx_u] ** 2).sum()
    if s2 > margin * b_star:
        W1[:, idx_u] *= np.sqrt(margin * b_star / s2)
```

- **f_NN(0) = 0 강제** (Assumption 4.1): `eq_shift=True` 로 f̃(x) = f(x) − f(T(0)) 를 씁니다. 상수는 물리 항 θ₀ 가 흡수합니다. 상수를 더해도 Lipschitz 상수는 바뀌지 않습니다.
- **학습 비용**: 논문 5.2절처럼 식 (18)에 Λ_NN = 0, Λ_phy 는 식 (38)을 씁니다. 필요하면 γ·V_phy 를 더합니다.

### 7.4 Model B — 학습 후 (after): 인증과 출력 bound

1. **Theorem 4.1 인증서** (`stability/iss.py`): 최종 θ̂ 로 A(θ̂_uff) 의 Schur 여부, P, β*, c_β*, K_uffᵀK_uff < b* 를 다시 계산합니다. 결과는 JSON 으로 저장합니다.
2. **출력 bound** (부록 C 의 식 (C.5)에서 유도한 구현식). 상수항, sgn, 중력처럼 기준 궤적에만 의존하는 항은 φ_r 에 포함시켜 계산합니다.

$$
M_1=(1-\beta)\lambda_\min(Q)I-c_\beta(1+\beta_1)(1+\beta_2)K_{u}K_{u}^T,\quad
M_2=c_\beta\Big[(1+\beta_1)(1+\tfrac1{\beta_2})K_rK_r^T+(1+\tfrac1{\beta_1})\hat\theta_r\hat\theta_r^T\Big]
$$
$$
\limsup_k |u_\text{ff}(k)|\ \le\ \sup_k\|\phi_r(k)\|\cdot\sqrt{\frac{\lambda_\max(P)\,\lambda_\max(M_2)}{\lambda_\min(P)\,\lambda_\min(M_1)}}\qquad(\beta_1,\beta_2>0\ \text{를 격자 탐색으로 최소화})
$$

3. **시뮬레이션 검증**
   - 라이브러리 궤적, 무작위로 유한한 궤적, 방향이 최대 빈도로 바뀌는 최악 궤적에 대해 u_ff 가 발산하지 않는지 봅니다.
   - |u_ff| 가 bound 이하인지, DAC 리밋 안인지 확인합니다.
   - **반례 시험**: 제약 없이 학습한 확장 NN 이 발산할 수 있는지도 확인합니다. 제약이 실제로 효과가 있는지 보여 주는 대조군입니다.

---

## 8. 하이퍼파라미터 결정

**결정 순서**: 구조 (Ts, f_pf, n_k, n_a, n_b) → θ*_phy → n₁ → Λ_phy → λ (L-curve) → Z^E (ε) → γ → (Model B) n_pw 와 ISS 설정

| 하이퍼파라미터 | 결정 방법 | 초기값 / 탐색 범위 |
|---|---|---|
| Ts | 제어 주파수와 같게. 로그 시간축으로 검증 | 1/20 kHz |
| 사전 필터 f_pf | θ*_phy 가 평탄해지는 구간이면서 2차 모드보다 낮은 값 (3.5절) | {300, 500, 800, 1200} Hz |
| n_k, n_a, n_b | 물리 이산화(2.3절)와 지연 스캔. Model B 는 검증 MSE 가 평탄해질 때까지 | A: 5/2/1 (+d, +LPF) |
| sgn 형태 | 논문대로 sgn 을 기본으로. 정지 구간에서 떨림이 크면 tanh(v/v_s), v_s ≈ 3σ_v | sgn |
| 은닉층 L, 활성함수 | 논문대로. tanh 는 식 (44)의 max α′ = 1 을 만족 | L = 1, tanh |
| **n₁** | 논문 방법: **정규화 없이** (식 (10)) n₁ 을 늘리며 학습하고, 검증 비용 감소가 상대 5% 미만이 되면 멈춤. NN·PGNN 각각 적용 | {4, 8, 12, 16, 24, 32, 48} |
| **Λ_phy** | 식 (38): (V*_MSE / (ε·n_phy))^{1/2} · diag(θ*)⁻¹. ε 의 의미는 "모든 파라미터가 상대적으로 √ε 만큼 벗어나면 V_reg 가 물리 모델의 V_MSE 와 같아짐". **안전장치**: \|θ*_j\| 가 0 에 가까우면(예: θ₀) 분모를 max(\|θ*_j\|, 3·SE_j, 물리 스케일)로 바꿈 | ε = 1 |
| **Λ_NN = λI** | **L-curve**: λ 20개를 로그 간격으로 두고, **작은 λ 부터 warm start** 로 학습. x축 V_MSE(θ̂), y축 V_reg(θ̂)|_{Λ_NN=I} (로그). 곡률이 최대인 모서리를 고르고 그림으로 확인 | [10⁻¹⁸, 10⁸] (논문). 출력 스케일에 맞춰 범위 조정 |
| 입력·출력 스케일 | 입력은 z-score. 출력 u 는 DAC 리밋이나 std(u) 로 나눔. λ 범위가 단위에 의존하므로 고정 | – |
| **ε (Algorithm 1)** | (2·d_NN)² (4.2절) | – |
| **γ** | 논문 기본 0.1. **추가 절차 (제안)**: 의사 외삽 시험. 학습 영역을 좁힌 데이터로 학습하고 바깥 영역 오차가 가장 작은 γ 를 고르되, 안쪽 영역 MSE 악화가 5% 이내여야 함 | {0, 0.01, 0.03, 0.1, 0.3, 1} |
| 재시작 / early stop | 논문 값 | 10회 / patience 20 |
| (B) n_pw | 7.2절 (a) | {5, 10, 20, 40} |
| (B) Q, β, 사영 여유 | Q = I (논문), β 는 식 (48), 여유 0.95 | – |
| 베이스라인 NN·PINN 의 λ | 같은 L-curve 절차로 다시 정함. 논문의 3.2×10⁻¹² 은 단위에 의존하는 값이라 그대로 쓰지 않음 | PINN c = 0.5, γ = 0.1 |

---

## 9. 평가 계획

### 9.1 비교 대상

| 모델 | 내용 |
|---|---|
| ① 피드포워드 없음 | PID 단독 |
| ② 물리 FF | θ*_phy |
| ③ NN FF | 식 (56) 구조 |
| ④ PINN FF | – |
| ⑤ PGNN γ = 0 | – |
| ⑥ PGNN γ = 0.1 | – |
| Model B | 선형+PW, PGNN+PW (선택: 선형+ZPETC, PGNN+ZPETC). 논문 Table 2 형식 |

### 9.2 지표

- **논문 지표**: MAE = (1/N) Σ |e(k)| (식 (58)), MSE
- **AF 지표** (동운·npu_learn 기준)
  - Rising (10–90 %), 오버슈트, 정착 시간. 판정 폭은 ±2 %, ±20 code, ±10 code 세 가지 모두 보고합니다.
  - 최종 오차
  - 사인 추종의 위상 지연과 양 끝 오차
- **모델 수준 지표**
  - 시험 세트의 역모델 예측 오차
  - θ̂_phy 가 θ*_phy 에서 벗어난 정도
  - (시뮬레이터) 참 파라미터 대비 오차

### 9.3 시험 세트 (논문 Fig. 11–13 을 AF 에 맞게 확장)

| 시험 | 조건 |
|---|---|
| 기본 | 학습 영역 안의 대표 궤적 (Fig. 11) |
| 외삽: 위치 | 학습 범위 밖 위치까지 이동 (Fig. 12, 13a) |
| 변화: 속도·가속도 | 최대 속도와 최대 가속도를 바꿈 (Fig. 13b, c) |
| 변화: 자세 | 학습에 없던 자세 ±30°, ±60° 와 양 끝 ±90° |
| 동운 표준 항목 | Up 1000→2000 / 5000, Down 15000→13000 / 11000 (14 bit, 시뮬레이터 code 는 −8192 를 더함) |
| 스텝 크기 | 학습에 없던 크기 (예: 학습 1000·3000 → 시험 2000) |

### 9.4 논문 그림 재현 체크리스트

| 논문 그림 | 재현 내용 |
|---|---|
| Fig. 2 | 물리 FF 와 NN FF 의 u_ff 곡면 (위치 × 속도, 가속도 0, 자세 고정, 학습 범위 밖까지) |
| Fig. 4 | PGNN 을 MSE 만으로 학습한 경우와 정규화한 경우의 f_phy / f_NN 분해 |
| Fig. 5 | NN 과 PGNN 의 학습 곡선 (최적 초기화의 효과) |
| Fig. 6 | L-curve |
| Fig. 7 | Z^N 과 Z^E 산점도 |
| Fig. 8 | PGNN 곡면 (γ = 0 vs 0.1) |
| Fig. 11–13 | 9.3절 시험 |
| Table 2 | Model B 비교 |

### 9.5 시뮬레이터 폐루프 평가 방법

- FF 는 기준 궤적만의 함수입니다. 그래서 u_ff 배열을 **오프라인으로 미리 계산**한 뒤 3.7절의 `PIDInj` 로 주입합니다.
- 주입 위치는 Model A 와 Model B 에서 다릅니다.
  - Model A: F⁻¹ 을 적용한 값을 PID 합 위치에 더합니다.
  - Model B: 계산한 값을 그대로 PID 합 위치에 더합니다.
- 기준 궤적은 스텝 목표를 3.2절의 프로파일 생성기로 성형한 것입니다. FF 는 매끈한 r 과 미리보기 n_k+1 (+n_pw) 샘플이 필요합니다.

---

## 10. 코드 구조

```
pgnn/
├─ pyproject.toml            Python 3.10 (servo_core cp310), numpy, scipy, torch(CPU, float64), matplotlib, pyyaml
├─ configs/
│  ├─ ic_sim_default.yaml    f_c, code bit, DAC 리밋·풀스케일, 서보 필터 계수, 센서 LPF a, 지연 d, 단위 환산
│  ├─ dataset.yaml           D1–D4 조건, 자세, 반복, dither, 의도적 데이터 제한 영역
│  └─ train_A.yaml, train_B.yaml
├─ src/pgnn_af/
│  ├─ sim_bridge/servo_bridge.py   servo_core 래퍼: run(ref, posture, inject) → 로그 dict (키 매핑 포함)
│  ├─ reference/profiles.py        3차 S-curve, critically damped y_ref, 스윕, 사인, 실행 가능성 검사
│  ├─ reference/library.py         운전 조건 R 용 기준 궤적 라이브러리 (Φ_ff)
│  ├─ data/preprocess.py           시간축·단위 검증, 지연, 영위상 사전 필터, 제외 구간, 반복 평균
│  ├─ data/regressors.py           δ, Δ, L⁻¹, 창 φ, T_phy, NN 특징 (학습·FF 공용)
│  ├─ data/split.py                70/30 + 시험 실험 분리
│  ├─ physics/model_a.py, model_b.py   T_phy 정의 (LIP)
│  ├─ physics/identify.py          LS θ*, SE, 조건수, 일관성, 잔차 분석 그림
│  ├─ model/pgnn.py                PGNN / NN / PINN 공용 모듈 (eq_shift, out_bias 옵션)
│  ├─ model/init.py                식 (28), (29) 최적 초기화 (+Remark 3.3), cond(M) 진단
│  ├─ augment/region.py            특징 공간과 정규화
│  ├─ augment/algorithm1.py        Z^E 설계
│  ├─ augment/phys_sim.py          Model B 용 물리 FF 순차 시뮬레이션
│  ├─ loss/costs.py                V_MSE, V_reg, V_phy(Z^E), V_phy(Z^N, PINN), 잔차 벡터
│  ├─ train/lm.py                  청크 누적 LM
│  ├─ train/trainer.py             재시작, early stopping, 식 (25), 최종 θ_L 갱신
│  ├─ train/hparams.py             n₁ 스윕, Λ_phy (식 38), L-curve (warm start, 모서리 검출), γ 스캔
│  ├─ stability/iss.py             동반행렬, Lyapunov, β·c_β·b*, K 벡터, 사영, Thm 4.1 인증서, 출력 bound
│  ├─ stability/nmp.py             n_us, 프리뷰 재식별, 부분 재학습, (선택) ZPETC
│  ├─ ff/apply.py                  기준 궤적 → u_ff (Model A + F⁻¹ / Model B 순차 계산)
│  └─ eval/metrics.py, experiments.py, plots.py   MAE·AF 지표, Fig. 2–13 재현
├─ scripts/  00_make_dataset · 01_identify_physics · 02_select_n1 · 03_lcurve · 04_design_ZE · 05_train · 06_iss_check · 07_evaluate
├─ tests/    (12장)
└─ docs/PGNN_AF_implementation_plan.md
```

**핵심 규칙**: 학습용 φ_i 와 피드포워드용 φ_ff 는 반드시 `data/regressors.py` 의 **같은 함수**로 만듭니다. 학습과 배치 사이에 특징 계산이 어긋나는 것을 막기 위해서입니다.

---

## 11. 단계별 진행과 완료 기준

| 단계 | 작업 | 산출물 | 완료 기준 |
|---|---|---|---|
| **P0** 환경·브리지 | Python 3.10 환경, servo_core 래퍼, 주입 클래스, 로그 키 매핑, 기준 궤적 생성기 | `servo_bridge.py`, `profiles.py` | 0 을 주입하면 순수 PID 와 차이가 0 (label_gen selftest 와 같음). 필요한 신호가 모두 로깅됨 |
| **P1** 데이터·물리 | D1–D4 생성, 전처리, θ*_phy LS, 잔차 분석, 물리 FF 폐루프 평가 | 데이터셋 npz, 식별 리포트 | θ_g/θ_m 일관성이 참값의 ±10% 이내. 물리 FF 가 FF 없음보다 MAE 개선 |
| **P2** PGNN 핵심 | 모듈, 비용, 최적 초기화, LM, 재시작, n₁, Λ_phy, L-curve. NN 베이스라인 | 학습된 모델, Fig. 4–6 | PGNN 검증 MSE < 물리 모델 (Prop. 3.2 기대). θ̂_phy 편차가 작음. 첫 epoch 부터 물리 모델보다 좋음 |
| **P3** 외삽 | 라이브러리, R, Algorithm 1, V_phy, γ. PINN 베이스라인 | Z^E, Fig. 7, 8, 12, 13 | 학습 영역 밖에서 PGNN(γ=0.1) 이 물리 FF 수준을 유지하고, NN·PGNN(γ=0) 은 성능이 떨어짐 (논문 경향 재현) |
| **P4** Model B·ISS | ARX 구조, Schur/NMP, 프리뷰, P·Q·β, 제약 학습, 인증서, 출력 bound | `iss.py`, `nmp.py`, Table 2 | 인증 통과. 시뮬레이션에서 유한. 선형 FF 대비 MSE 개선 |
| **P5** AF 평가 | 9장 전체, 동운 표준 항목, 자세 시험 | 평가 리포트 | 목표: 대부분의 궤적에서 물리 FF 대비 MAE 2배 이상 개선 (논문 결과 기준. 보장되는 값은 아님) |
| **P6** 실기 (이후) | measured_io 형식 로그, 플랜트 피팅 결과로 시뮬레이터 갱신, 같은 파이프라인 적용 | – | – |

---

## 12. 구현 검증용 단위 테스트

| 테스트 | 확인 내용 |
|---|---|
| 연산자 정확성 | 2차 다항식 궤적에서 δ² 가 가속도를 정확히 복원하는지. 창 인덱스와 n_k 정렬이 맞는지. 학습 경로와 FF 경로의 출력이 같은지 |
| Prop. 3.2 | 임의의 θ_NL 에서 식 (28) 을 적용했을 때 V(θ⁽⁰⁾) ≤ V([θ_NL; θ̄_L]) 인지. Λ = 0 일 때 V_MSE ≤ V_MSE(θ*) 인지 |
| Prop. 3.1 | 교사 데이터 u = f_phy(θ_true) + NN_teacher 로 학습했을 때, Λ_NN = 0 이면 θ̂_phy → θ*_phy (LS 값) 인지 |
| Jacobian | LM 의 Jacobian 이 유한차분과 일치하는지 |
| Algorithm 1 | max-min 거리가 단조 감소하는지. ε 에서 멈추는지. 후보가 Z^N 과 같으면 아무것도 선택하지 않는지 |
| Λ_phy 안전장치 | θ*_j ≈ 0 일 때 유한한지 |
| ISS | 안정한 동반행렬에서 P > 0 인지. b* 가 식 (48)과 1차원 탐색에서 같게 나오는지. 사영 후 제약을 만족하는지. 제약 모델이 임의의 유한 입력에서 유한한지. 제약 없는 반례가 발산하는지 |
| NMP | 알려진 NMP 예제(논문 5.2절 회전-병진 질량, 표 1 값)에서 n_us = 1 로 검출되는지. 프리뷰로 Schur 가 회복되는지 |
| 재현성 | 시드를 고정하면 같은 결과가 나오는지 |

---

## 13. 리스크와 결정이 필요한 항목

| 항목 | 내용 | 대응 |
|---|---|---|
| 폐루프 잡음 편향 | 회귀자 y 에 들어 있는 잡음과 PID 반응이 u 와 상관을 만들어 θ 가 편향됨 (errors-in-variables) | 사전 필터, dither 로 SNR 확보, 주기 반복 평균 |
| 미분 잡음·양자화 | δ² 잡음이 큼 (3.5절) | f_pf 스캔. 필요하면 데이터를 decimate 하는 방안도 검토 |
| 코일 결합 | y 가 u 에 직접 의존함 | 보상 후 feedback 사용. Model B 가 선형 성분을 흡수 |
| 서보 필터 위치 | u 를 어디서 정의하느냐에 따라 n_b 가 바뀜 | Model A + F⁻¹ 또는 Model B (1.2절) |
| 자세 기준 불일치 | 시뮬레이터(sin, 0 = 수평)와 동운 슬라이드(0° = 위)가 다름 | s_θ 로 통일 |
| 스트로크 끝 | 데이터를 얻기 어렵고 동작도 특이함 (p.11) | Z^E 와 γ 로 물리 모델에 맡김. 안전하면 저속 스윕으로 데이터 확보 |
| 스텝 목표 | 역모델 FF 는 매끈한 r 과 미리보기가 필요함 | 기준 궤적 성형기를 구현 범위에 포함 |
| DAC 포화 | FF + PID 가 리밋을 넘을 수 있음 | 궤적 실행 가능성 검사, 출력 bound 확인 |
| 모듈 편차·온도 | 논문은 장비마다 따로 식별한다고 전제함 | 모듈별로 θ_phy 만 다시 식별하고 NN 은 공유하는 방안을 후속 과제로 |
| NPU 입력 | 동운 NPU 개념은 Error 와 PID Out 도 입력으로 씀 | PGNN FF 는 **기준 궤적만** 입력으로 씀. Error 를 입력에 넣으면 피드백이 되어 폐루프 안정성 분석이 따로 필요함 (범위 밖) |
| Lemma 4.1 문구 | 논문은 θ_r 고정, 증명은 θ_uff 고정이 필요 | θ_uff 고정 (7.3절) |
| 로그 시간축 | 툴 표시 주기와 실제 주기가 다를 수 있음 | 3.5절 1단계 |
| 고정소수점 | 펌웨어는 int16/int32 | 이후 단계에서 시뮬레이터 `fixed_point` 설정으로 PGNN 추론을 양자화해 검증 |

---

## 부록 A. 논문 식과 구현 모듈 대응

| 논문 | 내용 | 모듈 |
|---|---|---|
| (3)–(5), (7)–(11) | 역동역학, 데이터셋, 식별 기준, FF 적용 | `data/regressors.py`, `ff/apply.py` |
| (12), (53), (55) | 물리 모델과 이산화 | `physics/model_a.py` |
| (13), (56) | 블랙박스 NN | `model/pgnn.py` |
| (14), (15) | PINN | `loss/costs.py` |
| (17), (57) | PGNN | `model/pgnn.py` |
| (18), (19), (35), (36) | 비용 함수 | `loss/costs.py` |
| (20)–(24), Prop. 3.1 | 일관성 | `tests/`, 리포트 |
| (25)–(29), Prop. 3.2, Remark 3.3 | 최적 초기화와 epoch 선택 | `model/init.py`, `train/trainer.py` |
| (37), Algorithm 1 | Z^E | `augment/algorithm1.py` |
| (38), L-curve | Λ_phy, λ | `train/hparams.py` |
| (39)–(48), Thm 4.1 | ISS 인증 | `stability/iss.py` |
| (49), (50), Lemma 4.1 | 제약 학습 | `stability/iss.py` (사영) |
| (51), (52) | 프리뷰와 NMP | `stability/nmp.py`, `physics/model_b.py` |
| (58) | MAE | `eval/metrics.py` |

---

## 부록 B. 구현하면서 계획과 달라진 점 (2026-12-01)

계획서 본문은 그대로 두고, 실제 구현(`src/pgnn_af`)에서 바뀐 점과 근거만 정리합니다.
수치는 `uv run pgnn-af all` 결과(`results/report.md`)를 기준으로 합니다.

| # | 항목 | 계획 | 구현 | 근거 |
|---|---|---|---|---|
| 1 | 계산 프레임워크 | PyTorch (jacrev + vmap) | **numpy 해석적 Jacobian** | 은닉층이 1개(L=1)라 Jacobian 이 닫힌 형태로 나옵니다. 의존성이 줄고 float64 LM 이 더 빠릅니다. 유한차분과 일치하는지 테스트로 확인합니다 |
| 2 | 최적 초기화 (식 28) 풀이 | 정규방정식 M⁻¹(…) | **쌓은 행렬 [√w Φ; Λ_L] 에 lstsq(SVD)** | 회귀 열 크기가 수십 자릿수 차이 나면(예: m 단위 고차 차분) 정규방정식이 조건수를 제곱해 **Prop. 3.2 가 깨졌습니다** (V_init 77.7 > V_phys 20.5). 수식은 같은 해이고, 지금은 모든 재시작에서 V_init ≤ V_phys 를 로그로 확인합니다 |
| 3 | 지연 n_k 선택 | 물리 LS 의 V_MSE 최소 | **물리 일관성 θ_g/θ_m = g/ρ 에 가장 가까운 d** (`preprocess.delay_select`) | LuGre 같은 미모델 마찰 잔차가 V_MSE 를 지배해서 MSE 로는 정렬을 구분하지 못합니다. MSE 로 고른 d=2 는 θ_m 을 26% 과소추정했고, 폐루프 물리 FF MAE 가 10.7 이었습니다. 일관성 기준 d=0 에서는 θ_m 오차 0.3%, MAE 8.9 입니다. g 와 ρ(Hall 교정 스트로크)는 실기에서도 알려진 값입니다 |
| 4 | sgn | sgn 기본 | **tanh(v/v_s), v_s = 3σ_v 자동** | 정지 구간에서 잡음 속도의 부호가 무작위로 바뀌어 θ_c 를 편향시킵니다. FF(매끈한 r)에서는 두 방식이 사실상 같습니다 |
| 5 | AF Model B 식별 | 공통 사전필터 사용 | **사전필터 끔 + dither 구간만 + n_u = 2** (`model_b.*`) | 800 Hz 필터를 거친 u_pre 는 과거 u 만으로 거의 완벽히 예측됩니다(V_MSE≈0, 고유값≈1). 회귀가 역모델이 아니라 "u 예측기"로 퇴화합니다. 논문 5.2 가 백색잡음 입력으로 이를 피하는 것과 같은 원리입니다 |
| 6 | AF Model B 성능 | — | 안정하고 ISS 인증도 통과하지만 **폐루프 FF 는 Model A 보다 크게 나쁨** | ARX 역모델은 한 스텝 예측 오차를 최소화할 뿐, 순차 FF 성능을 보장하지 않습니다. 필터 앞 주입이 필요하면 **Model A + 알려진 서보 필터 역 F⁻¹** (1.2절 대안, `pgnn_Finv`) 를 권장합니다. 이 방식은 Model A 와 같은 성능을 냅니다. AF Model B 는 ISS 파이프라인 시연용입니다 |
| 7 | NMP 예제의 NN 입력 | φ_ff 전체 (식 39) | **입력 변환 T(φ) = 위치** (`nmp_demo.nn_cols`) | 원시 창 전체를 넣으면 NN 이 백색잡음이 만든 고주파 동특성을 학습합니다. 한 스텝 오차는 줄지만 FF 는 Lin+PW 보다 나빠졌습니다(1.3e-5 vs 6.8e-7). 미지 성분(코깅 g(y))의 인자인 위치만 넣으면 Lin+PW 대비 약 3.5배 개선됩니다(논문은 약 34배). 과거 u 를 NN 에 넣는 변형(Lemma 4.1 사영)도 함께 학습하고 인증합니다 |
| 8 | Lemma 4.1 고정 파라미터 | θ_uff 고정 (7.3절 해석) | 계획대로 | — |
| 9 | ZPETC (7.2 (c)) | 선택 과제 | **구현 안 함** | 프리뷰(a)와 부분 재학습(b)만 구현했습니다 |
| 10 | 출력 bound | (C.5) 유도식 | (C.5) + **ℓ1 이득 bound** (K_u = 0 일 때) | φ_r 에 위치 창(수천 code)이 들어가서 (C.5) 는 매우 보수적입니다(10⁸~10¹⁰). 선형 재귀의 ℓ1 bound 는 실제 최대값의 약 1.4배로 쓸 만합니다 |
| 11 | 평가 시 FF 주입 | — | 워밍업 구간에도 FF 첫 값을 유지 | k=0 에서 유지 전류를 갑자기 켜면 LuGre 의 미끄러지기 전 탄성 때문에 수십 code 의 인위적 오차가 생깁니다 |
| 12 | 시뮬레이터 "참" 플랜트 | 기본값 | 복원력 표 3차 항 50, 리플 12 DAC / 2500 code, LuGre, Hall 잡음 1, 지연 1, 위치별 코일 결합, 중력 1 (**가정값**) | 기본값에서는 NN 이 배울 위치 의존 성분이 너무 작습니다. 실물 플랜트 피팅의 복원력 표가 있으면 그 값으로 바꾸세요 |
| 13 | Model A 충분성 진단 (과거 u 필요성) | 잔차를 과거 DAC u(k−1), u(k−2) 에 시간영역 회귀 | **dither 차분 주파수 응답에서 중첩 모델 M0 (물리 구조) / M1 (y 창 FIR, 대조군) / M2 (M1/A(z)) 비교 + 폐루프 FF 확인** (`diagnose/past_u.py`, `pgnn-af diagnose`) | 시간영역 회귀는 20 kHz DAC 가 매끄러워 u(k) ≈ 2u(k−1) − u(k−2) 가 거의 항등식이라 플랜트와 무관하게 G_u ≈ 1 (거짓 양성)이 나왔습니다. 계기변수(IV)로도 해결되지 않았습니다. dither 차분은 기준 궤적 성분을 지우고 여기 신호에 대한 응답만 남기므로 폐루프에서도 일관됩니다. 주파수 응답은 소신호 선형화(BLA)라 마찰의 소신호 강성이 섞여서, 폐루프 확인에서는 계수를 직접 쓰지 않고 Model A 클래스 FF 에 극점 근처 대역의 증분 (Ĥ_M2 − Ĥ_M1)·r 만 더합니다. 시뮬레이터 6 시나리오 모두 기대 판정과 일치합니다 (README) |
