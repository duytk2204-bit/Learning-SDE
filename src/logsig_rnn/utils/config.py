"""Minimal YAML configuration handling (inheritance + command-line overrides)."""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, Iterable, Optional

import yaml


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``new`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Load a YAML file.

    * ``_base_: other.yaml`` (path relative to the file) is loaded first and overridden by
      the current file, so experiment variants only list what changes.
    * ``overrides`` are ``dotted.key=value`` strings (values parsed as YAML), e.g.
      ``train.epochs=5 model.n_segments=8``.
    """
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        cfg = deep_update(load_config(os.path.join(os.path.dirname(path), base)), cfg)
    for item in overrides or ():
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override {item!r} is not of the form key=value")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def save_config(cfg: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
