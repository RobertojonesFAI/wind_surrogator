"""wind_surrogator v2: dry thermally stratified Boussinesq CFD prototype (Phases F0–F1).

Isolated from v1 so neutral-model code and tests remain completely untouched.
Reuses shared low-level utilities from v1 (`config`, `foamio`, `foamcase.foam_env/run`).
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from ..config import Config, _deep_update, _parse_override

V2_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "v2_default.yaml"


def load_v2_config(path=None, overrides: list[str] | None = None) -> Config:
    """Load config/v2_default.yaml, merge optional YAML path(s), and apply --set overrides."""
    with open(V2_DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    paths = path if isinstance(path, (list, tuple)) else ([] if path is None else [path])
    for p in paths:
        if Path(p).resolve() == V2_DEFAULT_CONFIG:
            continue
        with open(p) as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
    for item in overrides or []:
        keys, val = _parse_override(item)
        d = cfg
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = val
    return Config(copy.deepcopy(cfg))
