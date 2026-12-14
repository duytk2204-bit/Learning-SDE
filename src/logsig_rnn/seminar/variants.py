"""A data variant = what is done to the clean paths before the features are computed.

A variant is a small JSON-serialisable dict::

    {"name": "mcar20_linear",                       # unique within an experiment
     "missing": {"mech": "mcar", "rate": 0.2, "keep_end": True},   # or None
     "fill": "linear",                               # imputation method (see impute.METHODS)
     "noise": {"type": "fill" | "white", "s": 0.3, "endpoint_repeats": 1},   # or None
     "process": None | "relinear" | "kalman" | "hampel" | "movavg5"}

Order of the operations: (white measurement noise) -> mask -> imputation, or noisy imputed
values ``W + s eps`` at the missing points for ``noise.type == "fill"`` -> denoising.  The
mask, the noise and every random choice depend only on the variant (seeds derived from its
description), so all models and seeds of an experiment see exactly the same data.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .data import GridData
from .impute import impute
from .missing import make_mask, stable_seed, trailing_gap
from .noise import add_white_noise, process

CLEAN: Dict[str, Any] = {"name": "clean", "missing": None, "fill": None, "noise": None, "process": None}


def variant(name: str, missing: Optional[dict] = None, fill: Optional[str] = None, noise: Optional[dict] = None,
            process: Optional[str] = None) -> Dict[str, Any]:
    return {"name": name, "missing": missing, "fill": fill, "noise": noise, "process": process}


def description(spec: Dict[str, Any]) -> str:
    """Canonical text of everything that determines the data (the name excluded)."""
    body = {k: spec.get(k) for k in ("missing", "fill", "noise", "process")}
    return json.dumps(body, sort_keys=True)


def _build_multichannel(data: GridData, spec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """``build`` for paths with several noise channels ``(S, n + 1, d)`` (extension experiments).

    An observation is the whole vector ``W_k``: one mask for all channels (value-based mechanisms
    look at the first channel), and every channel is imputed with the same method.  Noise and
    denoising variants are not defined for this case.
    """
    if spec.get("noise") or spec.get("process") not in (None, "none"):
        raise ValueError("noise / processing variants need a one-channel path")
    times, paths = data.times, data.paths
    info: Dict[str, Any] = {}
    missing = spec.get("missing")
    if not missing:
        return np.broadcast_to(times, paths.shape[:2]).copy(), paths.copy(), info
    observed = make_mask(missing, paths[..., 0], times)
    info["missing_fraction"] = float((~observed)[:, 1:].mean())
    info["end_lost_fraction"] = float((~observed)[:, -1].mean())
    info["mean_trailing_gap"] = float(trailing_gap(observed).mean())
    method = spec.get("fill") or "linear"
    t_hat, channels = None, []
    for c in range(paths.shape[2]):
        t_c, w_c = impute(method, times, paths[..., c], observed)
        t_hat = t_c if t_hat is None else t_hat
        channels.append(w_c)
    return t_hat, np.stack(channels, axis=-1), info


def build(data: GridData, spec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Completed paths ``(t_hat, w_hat)`` of a variant and some facts about it."""
    if data.paths.ndim == 3:
        return _build_multichannel(data, spec)
    times, paths = data.times, data.paths
    info: Dict[str, Any] = {}
    noise = spec.get("noise") or None
    current = paths
    if noise and noise["type"] == "white":
        rng = np.random.default_rng(stable_seed("white", noise["s"], description({"noise": noise})))
        current = add_white_noise(paths, noise["s"], rng)
        repeats = int(noise.get("endpoint_repeats", 1))
        if repeats > 1:   # the end point is measured `repeats` times independently and averaged
            extra = rng.standard_normal((paths.shape[0], repeats - 1))
            first = (current[:, -1] - paths[:, -1]) / max(noise["s"], 1e-300)
            current = current.copy()
            current[:, -1] = paths[:, -1] + noise["s"] * (first + extra.sum(axis=1)) / repeats
    missing = spec.get("missing")
    t_hat = np.broadcast_to(times, paths.shape).copy()
    filled = None
    if missing:
        observed = make_mask(missing, paths, times)
        filled = ~observed
        info["missing_fraction"] = float(filled[:, 1:].mean())
        info["end_lost_fraction"] = float(filled[:, -1].mean())
        info["mean_trailing_gap"] = float(trailing_gap(observed).mean())
        if noise and noise["type"] == "fill":
            rng = np.random.default_rng(stable_seed("fill", description({"missing": missing})))
            eps = rng.standard_normal(paths.shape)        # the same direction for every s
            w_hat = np.where(observed, current, current + noise["s"] * eps)
        else:
            t_hat, w_hat = impute(spec.get("fill") or "linear", times, current, observed)
    else:
        w_hat = current.copy()
    proc = spec.get("process")
    if proc not in (None, "none"):
        noise_type = noise["type"] if noise else "none"
        w_hat = process(proc, times, w_hat, filled, noise_type,
                        int(noise.get("endpoint_repeats", 1)) if noise else 1, info)
    return t_hat, w_hat, info
