import os

import yaml


def _deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str) -> dict:
    """Load a YAML config. A config may set `inherit: other.yaml` to start from another file."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _deep_update(load_config(os.path.join(os.path.dirname(path), parent)), cfg)
    return cfg


def run_path(cfg: dict, *parts: str) -> str:
    """Path inside the run directory; its parent folder is created if needed."""
    path = os.path.join(cfg["run_dir"], *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
