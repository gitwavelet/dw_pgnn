"""파이프라인 공용 도우미: 회귀 행렬 읽기, 정규화, 문제(Objective) 구성."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import load_json, results_dir
from ..loss.costs import Block, Objective, data_block
from ..model.pgnn import PGNN
from ..physics.model_a import tphy_names


def norm_stats(X: np.ndarray):
    mu = X.mean(0)
    sg = X.std(0)
    sg[sg < 1e-9] = 1.0
    return mu, sg


def load_rows_a(cfg):
    d = results_dir(cfg, "physics")
    z = np.load(d / "rows_a.npz")
    rows = {k: z[k] for k in z.files}
    phys = load_json(d / "physics_a.json")
    return rows, phys


def meta_a(cfg, phys, nn_input="feat") -> dict:
    return dict(Ts_ms=phys["Ts_ms"], d=phys["d"], lpf_a=cfg["physics"]["lpf_a"], sign_mode=cfg["physics"]["sign_mode"],
                v_s=phys["v_s"], extra_sgn_cos=cfg["physics"]["extra_sgn_cos"], nn_input=nn_input)


def train_val(rows):
    tr = ~rows["is_val"]
    return tr, rows["is_val"]


@dataclass
class Problem:
    model: PGNN
    obj: Objective
    val: Block
    theta_phy0: np.ndarray | None
    mu: np.ndarray
    sigma: np.ndarray
    nn_input: str


def make_problem(kind: str, rows: dict, phys: dict, n1: int, lam_nn: float = 0.0, lam_phy=None,
                 gamma: float = 0.0, ZE: dict | None = None, c_pinn: float = 0.0, nn_input: str | None = None,
                 mask_train=None, mask_val=None) -> Problem:
    """kind: 'pgnn' (식 17), 'nn' (식 13, 블랙박스), 'pinn' (식 14 + 정규화 + γV_phy)."""
    tr, va = train_val(rows)
    if mask_train is not None:
        tr = mask_train
    if mask_val is not None:
        va = mask_val
    th_star = np.asarray(phys["theta_star"], float)
    if nn_input is None:
        nn_input = "feat" if kind == "pgnn" else "window"
    Xall = rows["X"] if nn_input == "feat" else rows["W"]
    mu, sg = norm_stats(Xall[tr])
    Xtr, Xva = (Xall[tr] - mu) / sg, (Xall[va] - mu) / sg
    Ttr, Tva = rows["T"][tr], rows["T"][va]
    if kind == "pgnn":
        model = PGNN(len(th_star), Xtr.shape[1], n1, out_bias=False, phy_names=phys["names"])
        blocks = [data_block("data", Ttr, Xtr, rows["u"][tr])]
        val = data_block("val", Tva, Xva, rows["u"][va])
        theta_bar = np.zeros(model.p)
        theta_bar[model.sl_phy] = th_star
        lam = np.full(model.p, float(lam_nn))
        lam[model.sl_phy] = 0.0 if lam_phy is None else lam_phy
        th0 = th_star
    else:
        model = PGNN(0, Xtr.shape[1], n1, out_bias=True)
        blocks = [data_block("data", None, Xtr, rows["u"][tr])]
        val = data_block("val", None, Xva, rows["u"][va])
        theta_bar = np.zeros(model.p)
        lam = np.full(model.p, float(lam_nn))
        th0 = None
        if kind == "pinn" and c_pinn > 0:
            blocks.append(Block("pinn_N", None, Xtr, Ttr @ th_star, c_pinn / len(Xtr)))
    if ZE is not None and gamma > 0 and len(ZE["target"]):
        XE = ZE["X"] if nn_input == "feat" else ZE["W"]
        XE = (XE - mu) / sg
        TE = ZE["T"] if kind == "pgnn" else None
        blocks.append(Block("phy_E", TE, XE, ZE["target"], gamma / len(ZE["target"])))
    obj = Objective(model, blocks, lam, theta_bar)
    return Problem(model, obj, val, th0, mu, sg, nn_input)


def phys_names(cfg):
    return tphy_names(cfg["physics"]["extra_sgn_cos"])
