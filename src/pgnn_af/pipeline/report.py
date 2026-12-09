"""결과 요약 report.md 생성."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import results_dir


def _j(path):
    from ..config import load_json
    return load_json(path) if Path(path).exists() else None


def _f(v, fmt="{:.4g}"):
    if v is None:
        return "-"
    try:
        return fmt.format(v)
    except (TypeError, ValueError):
        return str(v)


def _diagnose_section(dg: dict) -> list[str]:
    """Model A 충분성 진단 (step_diagnose) 요약."""
    mn = dg["main"]
    v, nv = mn["verdict"], mn.get("naive") or {}
    L = ["## 1A. Model A 충분성 진단 (과거 DAC 가 필요한가)", "",
         f"- 파이프라인 데이터 판정: **{v['code']}** — {v['message']}"]
    L += [f"  - {n}" for n in v.get("notes", [])]
    L += [f"- 주 검정 (dither 차분 주파수 응답, 2-fold 검증): G_y = {v['G_y']:+.2f}, G_u = {v['G_u']:+.2f} "
          f"(잡음 바닥의 {v['drop_u']:.1f} 배)",
          f"- 참고: 시간영역 단순 LS 는 G_u = {_f(nv.get('G_u'), '{:+.4f}')}, "
          f"c = {np.round(np.asarray(nv.get('c', [])), 4).tolist()} → DAC 가 매끄러워 생기는 거짓 양성 (판정에 쓰지 않음)", ""]
    rows = [mn] + list(dg.get("scenarios", []))
    if len(rows) > 1:
        L += ["| 시나리오 | 플랜트 | G_y | G_u | ρ(A) (극점) | 물리 FF | A 클래스 | +y 확장 | +과거 u | 판정 | 기대 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            f, m = r["freq"], (r.get("closed_loop") or {}).get("mean_MAE", {})
            M2 = f["models"]["M2"]
            hz = M2.get("roots_hz") or []
            pole = f"{M2['rho']:.4f}" + (f" ({hz[0]:.0f} Hz)" if hz and M2["rho"] > 0 else "")
            plant = ", ".join(f"{k}={x}" for k, x in (r.get("plant") or {}).items()) or ("-" if r is mn else "기본")
            exp = "/".join(r.get("expect") or ["-"])
            ok = "" if r.get("expect") is None else (" ✓" if r.get("ok") else " ✗")
            L.append(f"| {r['label']} | {plant} | {f['G_y']:+.2f} | {f['G_u']:+.2f} | {pole} | "
                     + " | ".join(_f(m.get(k), "{:.2f}") for k in ("phys", "base", "ext", "pastu"))
                     + f" | {r['verdict']['code']}{ok} | {exp} |")
        L += ["", "폐루프 칸은 평균 MAE [code] (시험 궤적: " + ", ".join(dg.get("tests", [])) + ").  "
              "'-' 는 구조 검정이 음성이라 그 증분을 시험하지 않았다는 뜻입니다.", "",
              "![](diagnose/fig_diagnose_summary.png)", ""]
    L += ["![](diagnose/fig_frf_main.png)", ""]
    return L


def run(cfg: dict, verbose: bool = True) -> Path:
    R = results_dir(cfg)
    L = ["# PGNN-AF 실행 결과", ""]
    if cfg.get("_quick"):
        L += ["> `--quick` 설정으로 실행한 결과입니다 (데이터·재시작·epoch 축소). 수치는 참고용입니다.", ""]
    ph = _j(R / "physics" / "physics_a.json")
    if ph:
        L += ["## 1. 물리 모델 θ*_phy (LS)", "",
              f"- 지연 d = {ph['d']}, v_s = {ph['v_s']:.3f} code/ms, 사전 필터 {ph['fc']:.0f} Hz, "
              f"V*_MSE = {ph['V_star']:.3f} DAC² (검증 {ph['V_star_val']:.3f}), cond = {ph['cond']:.3g}",
              f"- θ_g/θ_m = {ph['ratio_g_m']:.1f} (이론 g/ρ = {ph['ratio_g_m_truth']:.1f}, "
              f"상대오차 {ph['ratio_rel_err'] * 100:.1f} %)", "",
              "| 파라미터 | 추정 | SE | 참값 |", "|---|---|---|---|"]
        for n, c in ph["compare"].items():
            L.append(f"| {n} | {_f(c['estimate'])} | {_f(c['se'], '{:.2g}')} | {_f(c['truth'])} |")
        L += ["", "![](physics/fig_physics_residuals.png)", ""]
    dg = _j(R / "diagnose" / "diagnose.json")
    if dg:
        L += _diagnose_section(dg)
    hp = _j(R / "hparams" / "hparams.json")
    if hp:
        L += ["## 2. 하이퍼파라미터", "",
              f"- n₁: PGNN = {hp['n1_pgnn']}, NN = {hp['n1_nn']}",
              f"- λ (L-curve): PGNN = {hp['lam_pgnn']:.3g}, NN = {hp['lam_nn']:.3g}",
              f"- Λ_phy (식 38) = {np.array2string(np.asarray(hp['lam_phy']), precision=3)}", "",
              "![](hparams/fig06_lcurve_pgnn.png)", ""]
    ze = _j(R / "augment" / "ze.json")
    if ze:
        L += ["## 3. Z^E (Algorithm 1)", "",
              f"- 후보 {ze['n_pool']} 개 → Z^E {ze['n_ZE']} 개 (Z^N {ze['n_ZN']} 개), ε = {ze['eps']:.3g}",
              f"- 위치 범위: Z^N {ze['pos_range_ZN']}, Z^E {ze['pos_range_ZE']}", "",
              "![](augment/fig07_ZN_ZE.png)", ""]
    tr = _j(R / "models" / "train.json")
    if tr:
        L += ["## 4. 학습", "", f"- γ* = {tr['gamma']}  (물리 모델 검증 MSE = {tr['V_phys_val']:.3f} DAC²)", "",
              "| 모델 | 검증 MSE [DAC²] | 파라미터 수 |", "|---|---|---|"]
        for n, s in tr["models"].items():
            L.append(f"| {n} | {s['val_mse']:.3f} | {s['n_params']} |")
        if tr.get("gamma_scan"):
            L += ["", "| γ | 안쪽 검증 MSE | 바깥 링 MSE |", "|---|---|---|"]
            for g in tr["gamma_scan"]:
                L.append(f"| {g['gamma']} | {g['inner_val_mse']:.3f} | {g['outer_mse']:.3f} |")
        L += ["", "![](models/fig04_decomposition.png)", "![](models/fig05_training.png)", ""]
    ev = _j(R / "eval" / "eval.json")
    if ev:
        names = list(next(iter(ev["tests"].values())).keys())
        L += ["## 5. 폐루프 평가 (MAE [code], 논문 식 58)", "",
              "| 시험 | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for t, m in ev["tests"].items():
            L.append(f"| {t} | " + " | ".join(f"{m[n]['MAE']:.2f}" for n in names) + " |")
        L += ["", "MAE = 시험 전체(정지 구간 포함)의 평균 |목표 − Feedback(보상 후 홀)|.  PID 는 모든 열에서 같고, "
              "no_ff 는 PID 만, builtin / builtin_opt 는 시뮬레이터 내장 FF_SEL(2자유도 PID) + Kick 을 켠 것 "
              "(모델 FF 없음), 나머지 열은 PID + 모델 FF (서보 필터 뒤 DAC 주입) 입니다."]
        bi = ev.get("builtin") or {}
        if bi.get("builtin"):
            fm = lambda d: ", ".join(f"{k} {d[k]}" for k in ("Alpha", "Beta", "KICK_GAIN", "KICK_HPF_A1"))  # noqa: E731
            L.append(f"- builtin (기본값): {fm(bi['builtin'])}")
        if bi.get("builtin_opt"):
            t = bi["tune"]
            L += [f"- builtin_opt (튜닝): {fm(bi['builtin_opt'])}  — 시험에 쓰지 않은 D1 형 이동 {t['n_traj']} 개 "
                  f"({sum(t['traj_ms']):.0f} ms) 에서 평균 MAE 최소 (PID 단독 {t['tune_MAE_pid_only']:.2f} → 기본값 "
                  f"{t['tune_MAE_default']:.2f} → 튜닝 {t['tune_MAE']:.2f}, 평가 {t['n_eval']} 회)",
                  f"- 전체 시험 MAE 비 (builtin_opt / PGNN) 중앙값: {_f(ev.get('mae_ratio_builtin_median'), '{:.2f}')}"]
        L += ["", f"학습 영역 안 시험의 MAE 비 (물리 / PGNN) 중앙값: {_f(ev.get('mae_ratio_median'), '{:.2f}')}", "",
              "![](eval/fig02_surfaces.png)", "![](eval/fig08_surfaces.png)", "![](eval/fig11_base.png)",
              "![](eval/fig12_extrap.png)", "![](eval/fig13_mae.png)", ""]
    mb = _j(R / "model_b" / "model_b.json")
    if mb:
        L += ["## 6. Model B + ISS", "", f"- 최종 구조: n_pw = {mb['n_pw']}, n_u = {mb['n_u']}", ""]
        for s in mb["nmp_log"]:
            L.append(f"  - {s['stage']}: n_pw={s['n_pw']}, n_u={s['n_u']}, ρ={_f(s['rho'])}")
        L += ["", "| 모델 | Schur | ρ | K_uᵀK_u | b* | ISS | ℓ1 bound | (C.5) bound | 라이브러리 max|u| |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n, c in mb["certificates"].items():
            b = mb["bounds"].get(n, {})
            L.append(f"| {n} | {c.get('schur')} | {_f(c.get('rho'))} | {_f(c.get('KtK'))} | {_f(c.get('bound'))} | "
                     f"{c.get('iss')} | {_f(b.get('l1_bound'))} | {_f(b.get('c5_bound'))} | "
                     f"{_f(b.get('max_abs_u_library'))} |")
        names = list(next(iter(mb["closed_loop"].values())).keys())
        L += ["", "| 시험 (MAE [code]) | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for t, m in mb["closed_loop"].items():
            L.append(f"| {t} | " + " | ".join(f"{m[n]['MAE']:.2f}" for n in names) + " |")
        L += ["", "MAE 정의는 5절과 같습니다 (평균 |목표 − Feedback|, code).  lin_b·pgnn_b·pgnn_b_u (Model B) 와 "
              "pgnn_Finv (Model A + 서보 필터 역 F⁻¹) 는 서보 필터 앞(PID 합)에, pgnn (Model A) 은 DAC 에 주입합니다.  "
              "pgnn 열은 5절 표의 pgnn 과 같은 모델·같은 값입니다.", "",
              "| 시험 (RMS [code] = √MSE) | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for t, m in mb["closed_loop"].items():
            L.append(f"| {t} | " + " | ".join(f"{np.sqrt(m[n]['MSE']):.2f}" for n in names) + " |")
        L += ["", "![](model_b/fig_b_base.png)", ""]
    nd = _j(R / "nmp_demo" / "nmp_demo.json")
    if nd:
        cl, ce = nd["closed_loop"], nd["certificates"]
        L += ["## 7. 논문 5.2절 재현 (비최소위상 회전-병진 질량)", "",
              f"- 프리뷰 없는 역모델: |eig| = {np.round(np.asarray(nd['eig_initial']), 4).tolist()} → n_us = {nd['n_us']},"
              f" FF max|u| = {nd['unstable_ff_max']:.3g} (발산)",
              f"- 프리뷰 n_pw = {nd['n_pw']}, n_u = {nd['n_u']}: ρ(Ã) = {_f(ce['lin_b'].get('rho'))}, "
              f"b* = {_f(ce['lin_b'].get('bound'))}",
              f"- PGNN-B (NN 입력 = 위치): ISS = {ce['pgnn_b'].get('iss')};  PGNN-B (NN 에 과거 u 포함, Lemma 4.1 사영): "
              f"ISS = {ce['pgnn_b_u'].get('iss')}, K_uᵀK_u = {_f(ce['pgnn_b_u'].get('KtK'))} < b*", "",
              "| | No FF | Lin+PW | PGNN+PW | PGNN+PW (NN 에 u 포함) |", "|---|---|---|---|---|",
              f"| 이 구현 MSE [m²] | {cl['no_ff']['MSE']:.3g} | {cl['lin_b']['MSE']:.3g} | {cl['pgnn_b']['MSE']:.3g} |"
              f" {cl['pgnn_b_u']['MSE']:.3g} |",
              f"| 논문 Table 2 | {nd['paper_table2']['no_ff']:.3g} | {nd['paper_table2']['lin_pw']:.3g} |"
              f" {nd['paper_table2']['pgnn_pw']:.3g} | |", "", "![](nmp_demo/fig15_nmp.png)", ""]
    p = R / "report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"[report] {p}")
    return p
