"""Two follow-up questions on the paper's equation (extension).

``tail``     How much of the end of the path can be missing before the prediction collapses?  The
             information floor ``R(h) = E Var(Y_1 | path up to 1 - h)`` for missing tails of length
             ``h`` (nested Monte Carlo, ``analytic tail_floor``), and the models retrained on paths
             whose last ``g`` grid points are lost (experiment ``ext_tail``).
``horizon``  From which horizon ``T`` does the paper's configuration ``(N, m) = (4, 4)`` fail?  The
             paper's equation at ``T`` in {1, 1.5, ..., 10}: Logsig-RNN with ``N = 4`` against ``N``
             scaled with ``T`` (``N = ceil(pi T / 2)``), and Sig-OLR (experiment ``ext_horizon``).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .equations import Equation
from .experiments_ext import _risk
from .experiments_train import SEEDS, job
from .missing import stable_seed
from .variants import CLEAN, variant

TAIL_STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 250, 300, 500, 750, 1000]
HORIZONS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]


def tail_variant(g: int) -> Dict[str, Any]:
    """The last ``g`` points of every path are lost (filled with the last observed value)."""
    return variant(f"tail{g}", {"mech": "tail", "rate": 0.0, "keep_end": False, "length": g}, "linear")


def jobs_tail(seeds=SEEDS) -> List[Dict[str, Any]]:
    out = []
    for g in TAIL_STEPS[:-1]:
        out.append(job("ext_tail", tail_variant(g), "sig_olr", [0]))
        out.append(job("ext_tail", tail_variant(g), "logsig_rnn", [s for s in seeds if s in (0, 1)]))
    return out


def horizon_variant(horizon: float) -> Dict[str, Any]:
    return dict(CLEAN, name=f"clean_T{horizon:g}")


def scaled_segments(horizon: float) -> int:
    return max(4, int(math.ceil(math.pi * horizon / 2)))


def jobs_horizon(seeds=SEEDS) -> List[Dict[str, Any]]:
    two = [s for s in seeds if s in (0, 1)]
    out = []
    for horizon in HORIZONS:
        var = horizon_variant(horizon)
        out.append(job("ext_horizon", var, "sig_olr", [0], horizon))
        out.append(job("ext_horizon", var, "logsig_rnn", two, horizon, {"depth": 4, "n_segments": 4}))
        n = scaled_segments(horizon)
        if n != 4:
            out.append(job("ext_horizon", var, "logsig_rnn", two, horizon, {"depth": 4, "n_segments": n}))
    return out


JOBS = {"ext_tail": jobs_tail, "ext_horizon": jobs_horizon}


def run_tail_floor(out_dir: str, device: Optional[torch.device] = None, n_outer: int = 1000, n_inner: int = 16,
                   sub_steps: int = 10) -> Dict[str, Any]:
    """``R(h)`` of the paper's equation (``T = 1``) when the last ``g`` grid steps are unobserved."""
    eq = Equation("paper_pi", "paper", rate=np.pi, scale=1.0)
    n_coarse, n_fine = 1000, 1000 * sub_steps
    fine_t = np.linspace(0.0, 1.0, n_fine + 1)
    rng = np.random.default_rng(stable_seed("tail-floor"))
    w = np.concatenate([np.zeros((n_outer, 1)), np.cumsum(rng.standard_normal((n_outer, n_fine)) * np.sqrt(1.0 / n_fine), axis=1)], axis=1)
    from .equations import solve_paths
    y = solve_paths(eq, fine_t, w)
    out: Dict[str, Any] = {"var_y": float(np.var(y)), "mean_y2": float(np.mean(y ** 2)), "tail": {}}
    coarse = np.arange(0, n_fine + 1, sub_steps)
    start = time.perf_counter()
    for g in TAIL_STEPS:
        mask = np.zeros((n_outer, n_fine + 1), dtype=bool)
        mask[:, coarse[: n_coarse + 1 - g]] = True
        res = _risk(eq, fine_t, w, mask, n_inner, rng, 50)
        res["first_order"] = float(out["mean_y2"] * g / n_coarse * 1e6)
        out["tail"][str(g)] = res
        print(f"  tail g={g}: R = {res['risk']:.1f}e-6 ({time.perf_counter() - start:.0f}s)", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tail_floor.json"), "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1)
    return out


def write_followup_summary(root: str) -> Dict[str, Any]:
    """``summary/followup.json``: retrained models on missing tails and on longer horizons."""
    from .experiments_train import _cell
    from .runner import index_runs, load_runs, model_key
    out: Dict[str, Any] = {}
    if os.path.isdir(os.path.join(root, "runs", "ext_tail")):
        index = index_runs(load_runs("ext_tail", root))
        out["tail"] = {str(g): {m: _cell(index, f"tail{g}", m) for m in ("sig_olr", "logsig_rnn")} for g in TAIL_STEPS[:-1]}
    if os.path.isdir(os.path.join(root, "runs", "ext_horizon")):
        index = index_runs(load_runs("ext_horizon", root))
        rows = {}
        for horizon in HORIZONS:
            var = horizon_variant(horizon)["name"]
            n = scaled_segments(horizon)
            rows[f"{horizon:g}"] = {
                "n_scaled": n,
                "sig_olr": _cell(index, var, "sig_olr"),
                "logsig_n4": _cell(index, var, model_key({"model": "logsig_rnn", "overrides": {"depth": 4, "n_segments": 4}})),
                "logsig_scaled": _cell(index, var, model_key({"model": "logsig_rnn", "overrides": {"depth": 4, "n_segments": n}})),
            }
        out["horizon"] = rows
    if out:
        os.makedirs(os.path.join(root, "summary"), exist_ok=True)
        with open(os.path.join(root, "summary", "followup.json"), "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1)
    return out
