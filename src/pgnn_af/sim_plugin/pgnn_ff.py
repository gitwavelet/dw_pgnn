# -*- coding: utf-8 -*-
"""PGNN-FF : pgnn_af 저장소에서 학습한 피드포워드(Model A)를 피드백 컨트롤러에 더하는 컨트롤러.

  u_DAC(k) = 서보필터( 피드백(r(k), fb(k)) ) + FF(r, sin θ)        ← FF 는 서보 필터 뒤(DAC)에 더함 (u_post)

- PGNN-FF       : 피드백 = FFPID 그대로 (같은 파라미터, 같은 정수 연산).
- PGNN-FF (RPC) : 피드백 = RPC (위치 P → 속도 PI) 그대로. Kick 기본 꺼짐. "속도 지령 FF" (기본 켜짐) 는 목표를
                  r 의 속도만큼 앞당겨, 측정 속도로 감쇠를 거는 속도 루프가 FF 를 막지 않게 합니다.
- 기준 궤적 r : "S자 프로파일" 이면 목표가 바뀔 때 학습과 같은 3차(jerk 제한) 프로파일을 만들어 PID 와 FF 에 같이 줍니다.
  FF 는 r 의 미래 몇 샘플이 필요하므로 (중심 차분), 기준 궤적 전체가 그만큼 (보통 3 샘플 = 0.15 ms) 늦게 출발합니다.
- 모델 파일 : 이 파일 옆 pgnn_ff_models/*.json.  pgnn 저장소에서 `uv run pgnn-af plugin` 으로 만들고 복사합니다.
- 모니터 "FF 추정 외란" = θ_m·a(r) − FF : FF 가 가정한 (코일 힘 이외의) 외란. Disturbance 패널의 d_true 와 겹쳐
  보면 FF 의 마찰·복원력·중력 추정이 어디서 틀리는지 보입니다 (FF = m·a − d 이므로).
- 모델은 학습한 플랜트에서만 맞습니다. 설정 열기에서 settings/pgnn_af_plant.json 을 여세요 (설계값 탭에 다른 점 표시).
"""
import json
import math
import os
import sys
from collections import deque

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                       # 같은 폴더의 ff_pid(.pyd) 를 import 하려고
    sys.path.insert(0, _HERE)

import servo_core as core                       # noqa: E402
import ff_pid                                   # noqa: E402
try:
    import vel_kick                             # noqa: E402  (RPC. 없으면 PGNN-FF (RPC) 를 만들지 않음)
except ImportError:
    vel_kick = None

MODEL_DIR = os.path.join(_HERE, 'pgnn_ff_models')
SPEED_NAMES = ['slow', 'mid', 'fast', 'vfast']
DEFAULT_SPEEDS = {'slow': [200, 500, 5000], 'mid': [800, 2000, 20000], 'fast': [2000, 4000, 40000],
                  'vfast': [3000, 7000, 70000]}          # [v code/ms, a code/ms², j code/ms³]
REF_MODES = ['S자 프로파일 (스텝 목표용)', '목표 그대로 (사인 등 매끄러운 목표)']
POSTURE_MODES = ['시험 조건 따라 (자세 / 자세 변화)', '고정값']


def _scan_models():
    out = {}
    if os.path.isdir(MODEL_DIR):
        for fn in sorted(os.listdir(MODEL_DIR)):
            if fn.endswith('.json'):
                try:
                    with open(os.path.join(MODEL_DIR, fn), encoding='utf-8') as f:
                        out[fn[:-5]] = json.load(f)
                except Exception:                              # 깨진 파일은 목록에서 뺌
                    pass
    return out


_MODELS = _scan_models()
MODEL_NAMES = list(_MODELS) or ['(모델 없음)']
_DEF_MODEL = MODEL_NAMES.index('pgnn') if 'pgnn' in MODEL_NAMES else 0


# =============================================================================================
#  3차 (jerk 제한) 점대점 프로파일 : pgnn_af/reference/profiles.py 와 같은 계산
# =============================================================================================
def scurve_timing(D, vmax, amax, jmax):
    D = abs(float(D))
    if D <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    a = float(amax)
    if vmax * jmax < a * a:
        a = math.sqrt(vmax * jmax)
    Tj = a / jmax
    v = float(vmax)
    Tc = v / a - Tj
    d_acc = v * (2 * Tj + Tc) / 2
    if 2 * d_acc > D:
        v = a * (-Tj + math.sqrt(Tj * Tj + 4 * D / a)) / 2
        Tc = v / a - Tj
        if Tc < 0:
            Tj = (D / (2 * jmax)) ** (1.0 / 3.0)
            a = jmax * Tj
            v = jmax * Tj * Tj
            Tc = 0.0
        d_acc = v * (2 * Tj + Tc) / 2
    Tv = max((D - 2 * d_acc) / v, 0.0)
    return Tj, max(Tc, 0.0), Tv, a, v


def scurve_move(p0, p1, vmax, amax, jmax, Ts):
    """p0 → p1 을 Ts [ms] 간격으로 (양 끝 포함) 리스트로."""
    D = float(p1) - float(p0)
    if abs(D) < 1e-12:
        return [float(p0)]
    Tj, Tc, Tv, a, v = scurve_timing(abs(D), vmax, amax, jmax)
    J = a / Tj if Tj > 0 else 0.0
    durs = [Tj, Tc, Tj, Tv, Tj, Tc, Tj]
    jerks = [J, 0.0, -J, 0.0, -J, 0.0, J]
    n = int(math.ceil(sum(durs) / Ts))
    bounds, st = [], (0.0, 0.0, 0.0)                       # 구간마다 (시작 시각, x0, v0, a0, jerk, 길이)
    t0 = 0.0
    for d, jk in zip(durs, jerks):
        x0, v0, a0 = st
        bounds.append((t0, x0, v0, a0, jk, d))
        st = (x0 + v0 * d + a0 * d * d / 2 + jk * d ** 3 / 6, v0 + a0 * d + jk * d * d / 2, a0 + jk * d)
        t0 += d
    xe = st[0]
    out = []
    seg = 0
    for i in range(n + 1):
        t = i * Ts
        while seg < len(bounds) and t > bounds[seg][0] + bounds[seg][5]:
            seg += 1
        if seg >= len(bounds):
            s = xe
        else:
            tb, x0, v0, a0, jk, _ = bounds[seg]
            tau = t - tb
            s = x0 + v0 * tau + a0 * tau * tau / 2 + jk * tau ** 3 / 6
        out.append(s)
    if xe > 0:
        out = [s * abs(D) / xe for s in out]
    out[-1] = abs(D)
    sg = 1.0 if D > 0 else -1.0
    return [float(p0) + sg * s for s in out]


# =============================================================================================
#  FF 모델 (Model A) : 한 샘플씩 계산 (pgnn_af.physics.model_a.features_a 와 같은 특징)
# =============================================================================================
class FFNet:
    """û = T_phy·θ_phy + W₂ tanh(W₁ (x − μ)/σ + B₁) + B₂.   창 : r(k+lo) … r(k+hi)."""

    def __init__(self, m):
        self.m = m
        self.Ts = float(m['Ts_ms'])
        self.d = int(m.get('d', 0))
        self.lpf_a = float(m.get('lpf_a', 0.0))
        self.sign_mode = m.get('sign_mode', 'tanh')
        self.v_s = float(m.get('v_s', 1.0))
        self.extra = bool(m.get('extra_sgn_cos', False))
        self.window = m.get('nn_input') == 'window'
        self.th = [float(v) for v in m.get('theta_phy', [])]
        self.W1 = [[float(v) for v in row] for row in m.get('W1', [])]
        self.B1 = [float(v) for v in m.get('B1', [])]
        self.W2 = [float(v) for v in m.get('W2', [])]
        self.B2 = float(m['B2'][0]) if m.get('B2') else 0.0
        self.mu = [float(v) for v in m['mu']] if m.get('mu') else None
        self.sg = [float(v) for v in m['sigma']] if m.get('sigma') else None
        L = 1 if self.lpf_a else 0
        self.lo = -2 + self.d - L                       # 가장 과거 오프셋
        self.hi = 3 + self.d                            # 가장 미래 오프셋

    @property
    def preview(self):                                  # 미래 샘플 수
        return max(self.hi, 0)

    @property
    def history(self):                                  # 과거 샘플 수
        return max(-self.lo, 0)

    def _sgn(self, v):
        if self.sign_mode == 'sign':
            return (v > 0) - (v < 0)
        return math.tanh(v / self.v_s)

    def eval(self, rw, s):
        """rw : r(k − history) … r(k + preview),  s = sin θ  →  (물리 부분, NN 부분)."""
        o = self.history
        d, a = self.d, self.lpf_a
        if a:
            X = {j: (rw[o + j + d] - a * rw[o + j + d - 1]) / (1.0 - a) for j in range(-2, 4)}
        else:
            X = {j: rw[o + j + d] for j in range(-2, 4)}
        Ts = self.Ts
        v0 = (X[1] - X[-1]) / (2 * Ts)
        v1 = (X[2] - X[0]) / (2 * Ts)
        a0 = (X[2] - 2 * X[0] + X[-2]) / (4 * Ts * Ts)
        a1 = (X[3] - 2 * X[1] + X[-1]) / (4 * Ts * Ts)
        pos = 0.5 * (X[1] + X[0])
        vel = 0.5 * (v1 + v0)
        acc = 0.5 * (a1 + a0)
        self.acc = acc                                  # FF 추정 외란 모니터용
        sgn = 0.5 * (self._sgn(v1) + self._sgn(v0))
        fphy = 0.0
        if self.th:
            T = [acc, vel, sgn, pos, 1.0, s]
            if self.extra:
                T.append(sgn * math.sqrt(max(1.0 - s * s, 0.0)))
            fphy = sum(t * w for t, w in zip(T, self.th))
        fnn = 0.0
        if self.W2:
            if self.window:
                x = [0.5 * (X[j + 1] + X[j]) for j in (2, 1, 0, -1, -2)] + [s]
            else:
                x = [pos, vel, acc, s]
            if self.mu is not None:
                x = [(xi - m) / sg for xi, m, sg in zip(x, self.mu, self.sg)]
            for w1, b1, w2 in zip(self.W1, self.B1, self.W2):
                fnn += w2 * math.tanh(sum(wi * xi for wi, xi in zip(w1, x)) + b1)
        fnn += self.B2
        return fphy, fnn


PLANT_KEYS_LABEL = {'gravity_gain': '중력 배율', 'm_g': '질량', 'kf': 'Kf', 'fric_model': '마찰 모델',
                    'friction_en': '마찰', 'spring_map_en': '복원력 표', 'control_freq': '제어 주파수'}


def _common_of(ctx):
    if isinstance(ctx, dict):
        return ctx
    return getattr(ctx, 'common', {}) or {}


def plant_mismatch(m, common):
    """모델을 학습한 플랜트 설정과 지금 설정이 다른 항목 [(키, 지금, 학습)]."""
    out = []
    for k, v in (m.get('plant') or {}).items():
        if k not in common:
            continue
        cur = common[k]
        if isinstance(v, (int, float)) and isinstance(cur, (int, float)) and not isinstance(v, bool):
            same = abs(float(cur) - float(v)) <= 1e-6 * max(1.0, abs(float(v)))
        else:
            same = cur == v
        if not same:
            out.append((k, cur, v))
    return out


# =============================================================================================
#  컨트롤러 : FF 부분(_FFMixin) + 바탕 컨트롤러 (FFPID, RPC)
# =============================================================================================
FF_PARAMS = [
    ('ff_model', 'FF 모델', 'choice', _DEF_MODEL, MODEL_NAMES),
    ('ff_en', 'FF 사용', 'bool', True),
    ('ff_gain', 'FF 배율 (%)', 'int', 100, 0, 200, 5),
    ('ref_mode', '기준 궤적', 'choice', 0, REF_MODES),
    ('speed', '프로파일 속도 등급', 'choice', 1, SPEED_NAMES),
    ('posture', '자세 (FF 의 sin θ)', 'choice', 0, POSTURE_MODES),
    ('theta_fix', '고정 자세 [deg]', 'float', 0.0, -90.0, 90.0, 5.0, 1),
]
FF_HELP = {
    'ff_model': ('pgnn_ff_models 폴더의 모델 (pgnn_af 저장소에서 내보낸 것).',
                 'pgnn = PGNN, phys = 물리 모델만, nn / pinn = 블랙박스 비교용. 학습한 플랜트에서만 맞습니다.'),
    'ff_en': ('끄면 같은 기준 궤적(프로파일)과 피드백 컨트롤러만 씁니다. FF 효과를 비교할 때.', ''),
    'ff_gain': ('FF 출력 배율.', '100 % 가 학습한 값. 플랜트가 조금 다를 때 확인용.'),
    'ref_mode': ('S자 프로파일 : 목표가 바뀌면 3차 프로파일을 만들어 컨트롤러와 FF 에 줌 (스텝 시험).',
                 '목표 그대로 : 목표를 그대로 씀 (사인처럼 매끄러운 목표). 스텝 목표에 쓰면 FF 가 포화됩니다.'),
    'speed': ('프로파일의 최대 속도·가속도·jerk 등급 (학습 데이터와 같은 값).',
              'slow·mid·fast 가 학습 범위. vfast 는 학습 범위 밖.'),
    'posture': ('FF 의 중력 항에 쓰는 자세.', '시험 조건 따라 : 시험 조건의 자세와 자세 변화를 따름. '
                '실시간 스코프에서 자세를 바꾸면 따라가지 못하므로 고정값을 쓰세요.'),
    'theta_fix': ('자세 "고정값" 일 때의 자세.', '0 = 수평, +90 = +code 방향이 위.'),
}
FF_MONITORS = [
    ('ff_out', 'FF 출력 (DAC)', 'dac', True),
    ('ff_phy', 'FF 물리 부분', 'mon', False),
    ('ff_nn', 'FF NN 부분', 'mon', False),
    ('ref', '기준 궤적 r', 'pos', True),
    ('err_r', '오차 r − Feedback', 'err', True),            # 기준 r 에 대한 오차 (화면 기본 오차는 Target 기준)
    ('d_ff', 'FF 추정 외란 (θ_m·a − FF)', 'dist', True),     # d_true 와 비교 : FF = m·a − d
]


def _mass_of(m):
    """FF 추정 외란에 쓰는 질량 θ_m [DAC/(code/ms²)]. 물리 부분이 없는 모델(nn, pinn)은 phys/pgnn 모델 값."""
    for mm in (m, _MODELS.get('phys'), _MODELS.get('pgnn')):
        th = (mm or {}).get('theta_phy') or []
        if th:
            return float(th[0])
    return None


class _FFMixin:
    """기준 궤적 r 을 만들고, r 로 FF 를 계산해 서보 필터 뒤(u_post)에 더함. 피드백은 _BASE 컨트롤러."""
    _BASE = None

    # ------------------------------------------------------------------ 설정
    def _configure(self):
        p, ctx = self.p, self.ctx
        self.Ts_ms = float(ctx.Ts) * 1000.0
        self.fx = bool(ctx.fixed)
        self.lim = float(ctx.dac_limit)
        name = MODEL_NAMES[int(p.get('ff_model', 0))] if MODEL_NAMES else None
        m = _MODELS.get(name)
        net = FFNet(m) if m else None
        if net is not None and abs(net.Ts - self.Ts_ms) > 1e-9:
            net = None                                        # 제어 주파수가 다르면 FF 를 쓰지 않음
        self.net = net
        self.m_ff = _mass_of(m) if net is not None else None
        self.ff_on = bool(p.get('ff_en', True)) and net is not None
        self.gain = float(p.get('ff_gain', 100)) / 100.0
        sp = (m or {}).get('speed_classes', DEFAULT_SPEEDS)
        cls = SPEED_NAMES[int(p.get('speed', 1))]
        self.vaj = [float(x) for x in sp.get(cls, DEFAULT_SPEEDS[cls])]
        self.profile = int(p.get('ref_mode', 0)) == 0
        self.s_fix = math.sin(math.radians(float(p.get('theta_fix', 0.0))))
        self.s_seq = None
        if int(p.get('posture', 0)) == 0:
            c = _common_of(ctx)
            try:
                n = int(round(float(c.get('sim_time_ms', 100.0)) * 1e-3 * float(ctx.fs))) + 1
                _, th = core.make_target(c, n, float(ctx.Ts))
                self.s_seq = [math.sin(math.radians(float(t))) for t in th]
            except Exception:
                self.s_fix = math.sin(math.radians(float(c.get('theta_deg', 0.0))))
        self._configure_base()

    def _configure_base(self):                               # 바탕 컨트롤러별 추가 설정
        pass

    def reset(self):
        self._BASE.reset(self)
        self._configure()
        net = self.net
        self.P = net.preview if net else 3
        self.H = net.history if net else 2
        self.buf = deque(maxlen=self.P + self.H + 1)          # r(k − P − H) … r(k)  (만든 기준 궤적)
        self.plan = deque()
        self.goal = None
        self.gen = None

    def on_params(self, p):                                   # 실시간 스코프 : 상태는 두고 설정만 다시
        self.p = p
        P, H = getattr(self, 'P', None), getattr(self, 'H', None)
        self._configure()
        if self.net and (self.net.preview, self.net.history) != (P, H):
            self.reset()

    # ------------------------------------------------------------------ 기준 궤적
    def _next_ref(self, tgt):
        if not self.profile:
            return tgt
        if tgt != self.goal:                                  # 새 목표 : 지금 기준 위치에서 새 프로파일 (속도 0 에서 출발)
            self.goal = tgt
            v, a, j = self.vaj
            self.plan = deque(scurve_move(self.gen, tgt, v, a, j, self.Ts_ms)[1:])
        self.gen = self.plan.popleft() if self.plan else self.goal
        return self.gen

    def _s_theta(self, k):
        if self.s_seq:
            return self.s_seq[min(int(k), len(self.s_seq) - 1)]
        return self.s_fix

    def _base_target(self, r):                               # 바탕 컨트롤러에 줄 목표 (RPC 는 속도 FF 만큼 앞당김)
        return r

    # ------------------------------------------------------------------ 매 샘플
    def update(self, inp):
        tgt = float(inp.target)
        if not self.buf:                                      # 처음 : 지금 목표에 정지해 있던 것으로
            self.goal = self.gen = tgt
            self.buf.extend([tgt] * (self.P + self.H + 1))
        self.buf.append(self._next_ref(tgt))
        r = self.buf[self.H]                                  # 컨트롤러와 FF 가 쓰는 지금의 기준 (P 샘플 전에 만든 값)
        fphy = fnn = 0.0
        if self.net is not None:
            fphy, fnn = self.net.eval(self.buf, self._s_theta(inp.k))
        ff = 0.0
        if self.ff_on:
            ff = max(-self.lim, min(self.lim, self.gain * (fphy + fnn)))
            if self.fx:
                ff = float(int(round(ff)))
        q = core.Inputs()
        for a in ('aw', 'fb', 'k', 't', 'u_prev'):
            setattr(q, a, getattr(inp, a))
        rb = self._base_target(r)
        q.target = int(round(rb)) if self.fx else rb
        out = self._BASE.update(self, q)
        self.u_post = ff
        mon = self.mon
        mon['ff_out'] = ff
        mon['ff_phy'] = fphy
        mon['ff_nn'] = fnn
        mon['ref'] = r
        mon['err_r'] = (float(int(round(r))) if self.fx else r) - float(inp.fb)
        mon['d_ff'] = (self.m_ff * self.net.acc - self.gain * (fphy + fnn)   # FF 가 가정한 외란 (FF 를 꺼도 모델 값)
                       if self.m_ff is not None else 0.0)
        return out

    # ------------------------------------------------------------------ 설계값 탭
    @classmethod
    def info(cls, p, ctx):
        try:
            lines = list(cls._BASE.info(p, ctx))
        except Exception:
            lines = []
        name = MODEL_NAMES[int(p.get('ff_model', 0))]
        m = _MODELS.get(name)
        if m is None:
            return lines + [('FF 모델', '없음 : pgnn 저장소에서 uv run pgnn-af plugin', 'bad')]
        net = FFNet(m)
        fs = float(getattr(ctx, 'fs', 0) or _common_of(ctx).get('control_freq', 0) or 0)
        lines.append(('FF 모델', '%s (%s)' % (name, m.get('desc', '')), 'ok' if p.get('ff_en', True) else 'warn'))
        if fs and abs(1000.0 / fs - net.Ts) > 1e-9:
            lines.append(('FF 제어 주파수', '모델 %.0f Hz ≠ 지금 %.0f Hz → FF 끔' % (1000.0 / net.Ts, fs), 'bad'))
        if fs:
            lines.append(('FF 미리보기', '기준 궤적이 %d 샘플 (%.3f ms) 늦게 출발' % (net.preview, net.preview * 1000.0 / fs),
                          'ok'))
        mm = plant_mismatch(m, _common_of(ctx))
        if mm:
            txt = ', '.join('%s %s (학습 %s)' % (PLANT_KEYS_LABEL.get(k, k), c, v) for k, c, v in mm[:4])
            lines.append(('FF 플랜트', '학습과 다름 : ' + txt + (' 외 %d개' % (len(mm) - 4) if len(mm) > 4 else ''),
                          'warn'))
        else:
            lines.append(('FF 플랜트', '학습한 플랜트와 같음', 'ok'))
        tr = m.get('train_pos')
        if tr:
            lines.append(('FF 학습 위치', '%g ~ %g code (밖은 외삽)' % tuple(tr), 'ok'))
        return lines + cls._info_base(p, ctx, m, fs)

    @classmethod
    def _info_base(cls, p, ctx, m, fs):
        return []


# ---------------------------------------------------------------------------------------------
#  FFPID + FF
# ---------------------------------------------------------------------------------------------
class PGNNFF(_FFMixin, ff_pid.PID):
    NAME = 'PGNN-FF'
    _BASE = ff_pid.PID
    PARAMS = list(ff_pid.PID.PARAMS) + FF_PARAMS
    HELP = dict(getattr(ff_pid.PID, 'HELP', {}))
    HELP.update(FF_HELP)
    MONITORS = list(ff_pid.PID.MONITORS) + FF_MONITORS


# ---------------------------------------------------------------------------------------------
#  RPC (위치 P → 속도 PI, vel_kick) + FF
#
#  RPC 의 속도 루프는 측정 속도로만 감쇠를 걸고 속도 지령은 위치 오차로만 만듭니다. FF 가 렌즈를 r 대로 움직이면
#  위치 오차는 0 인데 속도 피드백이 남아 FF 를 거꾸로 막습니다. "속도 지령 FF" 는 목표를 r 의 속도만큼 앞당겨
#    vel_ref = Kp·(r + lead − fb) = Kp·(r − fb) + vel_fb_gain·Δr      (lead = vel_fb_gain/16 ÷ Kp × Δr)
#  가 되게 해서, r 을 따라가는 동안 속도 오차가 0 이 되게 합니다 (RPC 코드는 그대로, 목표만 바꿈).
#  Kick 은 FF 와 같이 쓰도록 기본 꺼짐 (kick_gain 0).
# ---------------------------------------------------------------------------------------------
if vel_kick is not None:
    def _rpc_params():
        out = []
        for prm in vel_kick.Vel_Kick.PARAMS:
            if prm[0] == 'kick_gain':                          # FF 와 같이 쓸 때 Kick 기본 꺼짐
                prm = prm[:3] + (0,) + tuple(prm[4:])
            out.append(prm)
        return out

    class PGNNFF_RPC(_FFMixin, vel_kick.Vel_Kick):
        NAME = 'PGNN-FF (RPC)'
        _BASE = vel_kick.Vel_Kick
        PARAMS = _rpc_params() + FF_PARAMS + [
            ('vff_en', '속도 지령 FF (목표 앞당김)', 'bool', True),
        ]
        HELP = dict(getattr(vel_kick.Vel_Kick, 'HELP', {}))
        HELP.update(FF_HELP)
        HELP.update({
            'kick_gain': ('Kick 크기 (Q4, 16 = 1 배, 0 = 끔). 이 컨트롤러는 FF 와 같이 쓰도록 기본 0.',
                          'Kick 은 목표 변화에 반응하므로, 프로파일 r 이 매 샘플 바뀌면 매 샘플 작은 Kick 이 나옵니다.'),
            'vff_en': ('속도 지령에 기준 궤적의 속도를 더함 (목표를 r 의 속도만큼 앞당겨 줌).',
                       '끄면 속도 루프가 측정 속도로 FF 를 막아 FF 효과가 줄어듭니다. FF 사용과 따로 켜고 끕니다.'),
        })
        MONITORS = list(vel_kick.Vel_Kick.MONITORS) + FF_MONITORS + [
            ('lead', '목표 앞당김 (속도 FF) [code]', 'mon', False),
        ]

        def _configure_base(self):
            p = self.p
            kp = float(p.get('loop_gain', 4096)) / 4096.0 * float(p.get('pos_pgain', 0)) / 2048.0
            g = float(p.get('vel_fb_gain', 16)) / 16.0
            self.lead_k = g / kp if (kp > 0 and bool(p.get('vff_en', True))) else 0.0

        def _base_target(self, r):
            lead = self.lead_k * (r - self.buf[self.H - 1]) if self.H >= 1 else 0.0
            self.mon['lead'] = lead
            return r + lead

        @classmethod
        def _info_base(cls, p, ctx, m, fs):
            kp = float(p.get('loop_gain', 4096)) / 4096.0 * float(p.get('pos_pgain', 0)) / 2048.0
            g = float(p.get('vel_fb_gain', 16)) / 16.0
            out = []
            if bool(p.get('vff_en', True)) and kp > 0:
                out.append(('속도 FF', '목표 앞당김 = %.2f × Δr (vel_fb_gain/16 ÷ 위치 게인)' % (g / kp), 'ok'))
            if fs and g > 0:
                scale = 2.0 if int(p.get('pos_domain', 0)) == 0 else 1.0       # 13bit 계산이면 14bit code 로 ×2
                vmax = float(p.get('vel_ref_lmt', 0)) / g * scale * fs / 1000.0
                sp = (m or {}).get('speed_classes', DEFAULT_SPEEDS)
                v = float(sp.get(SPEED_NAMES[int(p.get('speed', 1))], [0])[0])
                ok = not int(p.get('ref_mode', 0)) == 0 or v < vmax
                out.append(('속도 리밋', '속도 지령 리밋 → 최대 약 %.0f code/ms (프로파일 %.0f code/ms)%s'
                            % (vmax, v, '' if ok else ' : 프로파일이 더 빨라 따라가지 못함'), 'ok' if ok else 'warn'))
            if int(p.get('kick_gain', 0)):
                out.append(('Kick', '켜짐 : FF 효과만 보려면 kick_gain 0', 'warn'))
            return out
