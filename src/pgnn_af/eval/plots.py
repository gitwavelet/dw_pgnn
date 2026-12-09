"""그림 (논문 Fig. 2, 4~8, 11~13, 15 대응)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

_names = {f.name for f in font_manager.fontManager.ttflist}
for _f in ("Malgun Gothic", "NanumGothic", "AppleGothic"):       # 한글은 대체 글꼴로 (DejaVu 를 앞에 두어야
    if _f in _names:                                              # 로그 축 눈금의 수식 − 기호가 깨지지 않음)
        plt.rcParams["font.family"] = ["DejaVu Sans", _f]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["mathtext.default"] = "regular"

COLORS = {"no_ff": "#7f7f7f", "phys": "#1f77b4", "nn": "#d62728", "pinn": "#ff7f0e", "pgnn_mse": "#8c564b",
          "pgnn_g0": "#bcbd22", "pgnn": "#2ca02c", "lin_b": "#9467bd", "pgnn_b": "#17becf",
          "pgnn_b_u": "#e377c2", "builtin": "#c7c7c7", "builtin_opt": "#000000"}
LABELS = {"no_ff": "No FF", "phys": "Physics", "nn": "NN", "pinn": "PINN", "pgnn_mse": "PGNN (MSE only)",
          "pgnn_g0": "PGNN γ=0", "pgnn": "PGNN γ*", "lin_b": "Lin (B)", "pgnn_b": "PGNN-B",
          "pgnn_b_u": "PGNN-B (NN with u)", "builtin": "PID+FF_SEL+Kick (default)",
          "builtin_opt": "PID+FF_SEL+Kick (tuned)"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def lab(name):
    return LABELS.get(name, name)


def physics_residuals(path, X, resid, names, theta):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    pos, vel, s = X[:, 0], X[:, 1], X[:, 3]
    n = min(len(pos), 15000)
    i = np.random.default_rng(0).choice(len(pos), n, replace=False)
    for sgn, c in ((1, "C0"), (-1, "C3")):
        m = (np.sign(vel[i]) == sgn) & (np.abs(vel[i]) > 1)
        ax[0].plot(pos[i][m], resid[i][m], ".", ms=1.5, color=c, alpha=0.4, label=f"vel {'+' if sgn > 0 else '-'}")
    ax[0].set(xlabel="position [code]", ylabel="u - f_phy [DAC]", title="잔차 vs 위치")
    ax[0].legend(markerscale=6)
    ax[1].plot(vel[i], resid[i], ".", ms=1.5, alpha=0.3)
    ax[1].set(xlabel="velocity [code/ms]", title="잔차 vs 속도")
    ax[2].plot(s[i] + np.random.default_rng(1).normal(0, 0.01, n), resid[i], ".", ms=1.5, alpha=0.3)
    ax[2].set(xlabel="s_θ", title="잔차 vs 자세")
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, path)


def training_curves(path, hists: dict, V_phys: float, n_ep=50):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.axhline(V_phys, color=COLORS["phys"], lw=2.5, label="Physics")
    for name, hs in hists.items():
        for j, h in enumerate(hs):
            e = [x["epoch"] for x in h][: n_ep + 1]
            v = [x["V"] for x in h][: n_ep + 1]
            ax.plot(e, v, "--", color=COLORS.get(name, None), label=lab(name) if j == 0 else None)
    ax.set(xlabel="epoch", ylabel="V(θ, Z^N) [DAC²]", title="학습 과정 (논문 Fig. 5)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def lcurve(path, rows, best_lam, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    x = [r["V_MSE"] for r in rows]
    y = [r["V_reg_unit"] for r in rows]
    ax.plot(x, y, "o-")
    for r in rows:
        ax.annotate(f"{r['lam']:.0e}", (r["V_MSE"], r["V_reg_unit"]), fontsize=6)
    b = [r for r in rows if r["lam"] == best_lam][0]
    ax.plot(b["V_MSE"], b["V_reg_unit"], "o", ms=14, mfc="none", mec="r", mew=2)
    ax.set(xlabel="V_MSE(θ̂) [DAC²]", ylabel="V_reg(θ̂) (Λ_NN = I)", title=title)
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    _save(fig, path)


def ze_scatter(path, FN, FE, Fpool=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, (i, j, xl, yl) in enumerate(((0, 1, "position [code]", "velocity [code/ms]"),
                                        (0, 3, "position [code]", "s_θ"))):
        if Fpool is not None:
            ax[k].plot(Fpool[:, i], Fpool[:, j], ".", ms=1, color="0.85", label="Φ_ff 후보")
        ax[k].plot(FN[:, i], FN[:, j], "x", ms=2, color="C0", alpha=0.5, label="Z^N")
        ax[k].plot(FE[:, i], FE[:, j], "x", ms=2.5, color="C1", alpha=0.7, label="Z^E")
        ax[k].set(xlabel=xl, ylabel=yl)
        ax[k].grid(alpha=0.3)
    ax[0].set_title("Z^N 과 Z^E (논문 Fig. 7)")
    ax[0].legend(markerscale=5)
    _save(fig, path)


def surfaces(path, P, V, U: dict, train_pos, train_vmax, title):
    names = list(U)
    fig = plt.figure(figsize=(4.4 * len(names), 4))
    for k, n in enumerate(names):
        ax = fig.add_subplot(1, len(names), k + 1, projection="3d")
        ax.plot_surface(P, V, U[n], cmap="viridis", linewidth=0, antialiased=True)
        ax.set(xlabel="position", ylabel="velocity", zlabel="u_ff [DAC]", title=lab(n))
        ax.view_init(25, -60)
    fig.suptitle(title + f"   (학습 영역 |p| ≤ {train_pos:.0f}, |v| ≤ {train_vmax:.0f})")
    _save(fig, path)


def decomposition(path, t, r, parts: dict):
    fig, ax = plt.subplots(len(parts) + 1, 1, figsize=(8, 2.4 * (len(parts) + 1)), sharex=True)
    ax[0].plot(t, r)
    ax[0].set(ylabel="r [code]", title="f_phy / f_NN 분해 (논문 Fig. 4)")
    for a, (name, (fp, fn)) in zip(ax[1:], parts.items()):
        a.plot(t, fp + fn, lw=2, label="u_ff")
        a.plot(t, fp, lw=1, label="f_phy")
        a.plot(t, fn, lw=1, label="f_NN")
        a.set(ylabel="[DAC]", title=lab(name))
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    ax[-1].set_xlabel("time [ms]")
    _save(fig, path)


def tracking(path, t, r, res: dict, title, marks=None):
    fig, ax = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True)
    ax[0].plot(t, r, color="k")
    ax[0].set(ylabel="r [code]", title=title)
    for name, (uff, e) in res.items():
        if name != "no_ff" and uff is not None:                 # 내장 기능(FF_SEL·Kick) 은 주입 FF 가 없음
            ax[1].plot(t, uff, color=COLORS.get(name), label=lab(name), lw=1.2)
        ax[2].plot(t, e, color=COLORS.get(name), label=lab(name), lw=1.0)
    ax[1].set(ylabel="u_ff [DAC]")
    ax[2].set(ylabel="tracking error [code]", xlabel="time [ms]")
    lim = np.nanmax([np.nanpercentile(np.abs(e), 99.5) for n, (u, e) in res.items() if n != "no_ff"] + [1.0])
    ax[2].set_ylim(-1.3 * lim, 1.3 * lim)
    for a in ax:
        a.grid(alpha=0.3)
        if marks:
            for m in marks:
                a.axvline(m, ls="--", color="k", lw=0.8)
    ax[1].legend(fontsize=8, ncol=3)
    ax[2].legend(fontsize=7, ncol=4)
    _save(fig, path)


def mae_groups(path, groups: dict):
    fig, ax = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 3.8))
    ax = np.atleast_1d(ax)
    for a, (gname, (xs, xlabel, vals)) in zip(ax, groups.items()):
        for name, ys in vals.items():
            a.plot(xs, ys, "x--", color=COLORS.get(name), label=lab(name))
        a.set(xlabel=xlabel, ylabel="MAE [code]", title=gname)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    _save(fig, path)


DIAG_COLORS = {"M0": "#1f77b4", "M1": "#ff7f0e", "M2": "#2ca02c"}
DIAG_LABELS = {"M0": "M0 Model A 물리 구조", "M1": "M1 y 창 FIR", "M2": "M2 FIR / A (과거 u)"}
FF_DIAG = {"no_ff": ("No FF", "#7f7f7f"), "phys": ("물리 FF", "#9ecae1"), "base": ("Model A 클래스 (물리+정적 기저)", "#1f77b4"),
           "ext": ("+ y 창 확장 증분 (M1−M0)", "#ff7f0e"), "pastu": ("+ 과거 u 증분 (M2−M1)", "#2ca02c")}


def diagnose_frf(path, ft: dict, label: str, code: str):
    """dither 차분 역모델 주파수 응답 H = ΔU/ΔY 와 M0/M1/M2 맞춤, 상대 오차."""
    f, H = ft["freqs"], ft["H"]
    fig, ax = plt.subplots(4, 1, figsize=(7.5, 10.5), sharex=True)
    ax[0].loglog(f, np.abs(H), "k.", ms=3, label="측정 H = ΔU/ΔY")
    ax[1].semilogx(f, np.unwrap(np.angle(H)) * 180 / np.pi, "k.", ms=3)
    for m, d in ft["models"].items():
        Hh = d["Hhat"]
        ax[0].loglog(f, np.abs(Hh), color=DIAG_COLORS[m], lw=1.4, label=f"{DIAG_LABELS[m]} (검증 {d['V_val']:.4f})")
        ax[1].semilogx(f, np.unwrap(np.angle(Hh)) * 180 / np.pi, color=DIAG_COLORS[m], lw=1.4)
        ax[2].semilogx(f, np.abs(1 - Hh / H), color=DIAG_COLORS[m], lw=1.2)
    ax[0].set(ylabel="|H| [DAC/code]", title=f"{label}: 역모델 주파수 응답  (판정 {code})")
    ax[1].set(ylabel="∠H [deg]")
    ax[2].set(ylabel="|1 - Ĥ/H|")
    ax[2].set_ylim(0, 0.5)
    ax[3].semilogx(f, ft["w"] / ft["w"].max(), color="k", lw=1.2, label="w (역분산 가중, 맞춤용)")
    ax[3].axvspan(*ft["rel_band_hz"], color="C1", alpha=0.07, label="y 확장 증분 대역")
    ax[3].axvspan(*ft["inc_band_hz"], color="C2", alpha=0.12, label="과거 u 증분 대역 (극점 ½–2배)")
    ax[3].set(ylabel="가중치 (정규화)", xlabel="frequency [Hz]")
    ax[3].legend(fontsize=8)
    ax[0].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3, which="both")
    _save(fig, path)


def diagnose_tracking(path, t, r, traces: dict, title):
    fig, ax = plt.subplots(3, 1, figsize=(8.5, 7.5), sharex=True)
    ax[0].plot(t, r, color="k")
    ax[0].set(ylabel="r [code]", title=title)
    for k, (u, e) in traces.items():
        lab_, c = FF_DIAG[k]
        if k != "no_ff":
            ax[1].plot(t, u, color=c, lw=1.1, label=lab_)
        ax[2].plot(t, e, color=c, lw=1.0, label=lab_)
    lim = np.nanmax([np.nanpercentile(np.abs(e), 99.5) for k, (u, e) in traces.items() if k != "no_ff"] + [1.0])
    ax[2].set_ylim(-1.3 * lim, 1.3 * lim)
    ax[1].set(ylabel="u_ff [DAC]")
    ax[2].set(ylabel="tracking error [code]", xlabel="time [ms]")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, path)


def diagnose_summary(path, results: list):
    names = [r["label"] for r in results]
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    Gy = [r["freq"]["G_y"] for r in results]
    Gu = [r["freq"]["G_u"] for r in results]
    ax[0].bar(x - 0.18, Gy, 0.36, label="G_y (M0→M1, y 창 확장)", color=DIAG_COLORS["M1"])
    ax[0].bar(x + 0.18, Gu, 0.36, label="G_u (M1→M2, 과거 u)", color=DIAG_COLORS["M2"])
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set(xticks=x, xticklabels=names, ylabel="검증 상대오차 감소율", title="주파수 응답 검정")
    ax[0].set_ylim(max(-1.0, min(Gy + Gu + [0]) - 0.1), 1.05)
    ax[0].legend(fontsize=8)
    for k, off in (("phys", -0.3), ("base", -0.1), ("ext", 0.1), ("pastu", 0.3)):
        v = [(r["closed_loop"] or {}).get("mean_MAE", {}).get(k) for r in results]
        v = [np.nan if x is None else x for x in v]
        lab_, c = FF_DIAG[k]
        ax[1].bar(x + off, v, 0.2, label=lab_, color=c)
    ax[1].set(xticks=x, xticklabels=names, ylabel="평균 MAE [code]", title="폐루프 확인 (DAC 주입)")
    ax[1].legend(fontsize=8)
    for i, r in enumerate(results):
        ax[1].annotate(r["verdict"]["code"], (i, 0), xytext=(0, -28), textcoords="offset points", ha="center",
                       fontsize=10, fontweight="bold")
    for a in ax:
        a.grid(alpha=0.3, axis="y")
    _save(fig, path)


def errors_only(path, t, r, errs: dict, title):
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    ax[0].plot(t, r, color="k")
    ax[0].set(ylabel="r", title=title)
    for name, e in errs.items():
        ax[1].plot(t, e, label=lab(name), color=COLORS.get(name))
    lim = np.nanmax([np.nanpercentile(np.abs(e), 99.5) for n, e in errs.items() if n != "no_ff"] + [1e-12])
    ax[1].set_ylim(-1.5 * lim, 1.5 * lim)
    ax[1].set(ylabel="tracking error", xlabel="time")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    _save(fig, path)
