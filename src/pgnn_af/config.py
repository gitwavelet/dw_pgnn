"""설정 읽기와 결과 폴더."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_config(path: str | Path | None = None, quick: bool = False) -> dict:
    p = Path(path) if path else CONFIG_DIR / "default.yaml"
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    q = cfg.pop("quick", None)
    if quick and q:
        deep_update(cfg, q)
    cfg["_quick"] = bool(quick)
    return cfg


def results_dir(cfg: dict, *sub: str) -> Path:
    root = Path(cfg["paths"]["results"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    d = root.joinpath(*sub)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _to_jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_json(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, ensure_ascii=False, indent=2)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
