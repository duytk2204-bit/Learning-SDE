"""Extra analyses that need no network training (cheap, run on the CPU).

``geometry``   geometry of the dose-response data (distortion as a function of ``s``) and of
               the four missingness mechanisms: gap lengths, Levy-area error predicted by the
               Brownian-bridge formula ``delta^3 / 12 sum n_g (n_g^2 - 1)`` against the measured
               one, bias of the interpolated values under MNAR saturation       (6.4, 7.3, 13.5)
``bayes``      information floors: the Bayes risk ``E Var(Y_T | observations)`` -- the least
               MSE that *any* predictor seeing those observations can reach -- for K + 1
               equally spaced points, for MCAR-missing points (end point kept) and for paths
               whose last g grid points are lost.  Nested Monte Carlo: outer Brownian paths on
               a fine grid, inner Brownian bridges between the observed points, labels from
               the closed-form solution (Stratonovich, ``Y_0 = 0``)      (5.2, 7.2, 12.6, 13.4)

    python scripts/seminar.py analytic geometry bayes
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .data import main_dataset
from .experiments_train import DOSE_LEVELS, dose_variant, mechanism_variants
from .features import distortion, levy_areas
from .missing import make_mask, stable_seed
from .variants import build


def _save(obj: Dict[str, Any], out_dir: str, name: str) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1)
    return obj


def gap_lengths(observed: np.ndarray) -> List[np.ndarray]:
    """Per path, the lengths ``n_g`` (grid steps) between consecutive observed points with ``n_g > 1``."""
    out = []
    for row in observed:
        d = np.diff(np.flatnonzero(row))
        out.append(d[d > 1])
    return out


# --------------------------------------------------------------------------------------
# geometry of the dose-response data and of the missingness mechanisms
# --------------------------------------------------------------------------------------
def run_geometry(out_dir: str, device: Optional[torch.device] = None) -> Dict[str, Any]:
    data = main_dataset(1.0)
    times, paths, delta = data.times, data.paths, data.dt
    a_true = levy_areas(times, paths, 1)[:, 0]
    out: Dict[str, Any] = {"dose": {}, "mechanism": {}, "levy_rms": float(np.sqrt(np.mean(a_true ** 2)))}
    for s in DOSE_LEVELS:
        if s == 0:
            continue
        spec = dose_variant(s)
        observed = make_mask(spec["missing"], paths, times)
        t_hat, w_hat, info = build(data, spec)
        d = distortion(times, paths, t_hat, w_hat, observed, 4)
        n_miss = float((~observed[:, 1:]).sum(axis=1).mean())
        # isolated noisy points: QV grows by 2 s^2 per point, the Levy area moves by delta * s * eps
        d.update({"n_missing": n_miss, "qv_theory": 1.0 + 2.0 * n_miss * s * s / float(np.mean(np.sum(np.diff(paths, axis=1) ** 2, axis=1))),
                  "rho_theory": float(np.sqrt(n_miss) * delta * s / out["levy_rms"])})
        out["dose"][f"{s:g}"] = d
    for spec in mechanism_variants():
        observed = make_mask(spec["missing"], paths, times)
        t_hat, w_hat, info = build(data, spec)
        gaps = gap_lengths(observed)
        var_pred = np.array([delta ** 3 / 12.0 * float(np.sum(g * (g * g - 1.0))) for g in gaps])
        a_hat = levy_areas(t_hat, w_hat, 1)[:, 0]
        err = a_hat - a_true
        miss = ~observed
        all_gaps = np.concatenate(gaps) if gaps else np.array([])
        d = distortion(times, paths, t_hat, w_hat, observed, 4)
        d.update({
            "missing_fraction": float(miss[:, 1:].mean()),
            "gaps_per_path": float(np.mean([len(g) for g in gaps])),
            "missing_per_gap": float(np.mean(all_gaps - 1)) if all_gaps.size else 0.0,
            "max_gap": int(all_gaps.max()) if all_gaps.size else 0,
            "levy_rms_pred": float(np.sqrt(var_pred.mean())),
            "levy_rms_meas": float(np.sqrt(np.mean(err ** 2))),
            "levy_bias": float(err.mean()),
            "abs_bias": float(np.mean(np.abs(w_hat[miss]) - np.abs(paths[miss]))) if miss.any() else 0.0,
            "mean_time_missing": float(np.mean(np.broadcast_to(times, paths.shape)[miss])) if miss.any() else 0.0,
        })
        out["mechanism"][spec["name"]] = d
    return _save(out, out_dir, "geometry")


# --------------------------------------------------------------------------------------
# Bayes risk (information floor) by nested Monte Carlo
# --------------------------------------------------------------------------------------
def _labels(fine_t: np.ndarray, w: np.ndarray, a: float = np.pi) -> np.ndarray:
    """Closed-form ``Y_T = int_0^T exp(-a (T - s) + W_T - W_s) sin(pi s) ds`` (trapezoid), last axis = time."""
    horizon = fine_t[-1]
    integrand = np.exp(-a * (horizon - fine_t) + w[..., -1:] - w) * np.sin(np.pi * fine_t)
    h = np.diff(fine_t)
    return np.sum(0.5 * (integrand[..., 1:] + integrand[..., :-1]) * h, axis=-1)


def _conditional_variance(fine_t: np.ndarray, w: np.ndarray, obs_idx: List[np.ndarray], n_inner: int,
                          rng: np.random.Generator) -> np.ndarray:
    """``Var(Y_T | W at obs_idx)`` for each outer path, from ``n_inner`` conditional resamplings.

    Between two observed fine-grid indices the path is a Brownian bridge; after the last observed
    index (if it is not the end) the path is a free Brownian motion.
    """
    n_out, n_fine = w.shape
    h = fine_t[1] - fine_t[0]
    out = np.empty(n_out)
    grid = np.arange(n_fine)
    for i in range(n_out):
        idx = obs_idx[i]
        z = np.concatenate([np.zeros((n_inner, 1)), np.cumsum(rng.standard_normal((n_inner, n_fine - 1)) * np.sqrt(h), axis=1)], axis=1)
        last = idx[-1]
        # linear interpolation of the observed values and of the free walk through the observed indices
        w_obs = np.interp(grid[: last + 1], idx, w[i, idx])
        z_lin = np.stack([np.interp(grid[: last + 1], idx, row[idx]) for row in z])
        sample = np.empty((n_inner, n_fine))
        sample[:, : last + 1] = w_obs[None, :] + z[:, : last + 1] - z_lin
        if last < n_fine - 1:
            sample[:, last + 1:] = w[i, last] + (z[:, last + 1:] - z[:, last : last + 1])
        y = _labels(fine_t, sample)
        out[i] = y.var(ddof=1)
    return out


def run_bayes_floor(out_dir: str, device: Optional[torch.device] = None, n_outer: int = 1000, n_inner: int = 16,
                    sub_steps: int = 10) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_outer": n_outer, "n_inner": n_inner, "sub_steps": sub_steps}
    start = time.perf_counter()
    for horizon in (1.0, 10.0):
        n_coarse = 1000
        n_fine = n_coarse * sub_steps
        fine_t = np.linspace(0.0, horizon, n_fine + 1)
        rng = np.random.default_rng(stable_seed("bayes", horizon))
        w = np.concatenate([np.zeros((n_outer, 1)),
                            np.cumsum(rng.standard_normal((n_outer, n_fine)) * np.sqrt(horizon / n_fine), axis=1)], axis=1)
        y = _labels(fine_t, w)
        res: Dict[str, Any] = {"mean_y2": float(np.mean(y ** 2)), "var_y": float(np.var(y)), "K": {}, "missing": {}, "end": {}}

        def floor(idx_list):
            v = _conditional_variance(fine_t, w, idx_list, n_inner, rng)
            return {"risk": float(v.mean() * 1e6), "se": float(v.std(ddof=1) / np.sqrt(len(v)) * 1e6)}

        k_list = (10, 20, 25, 30, 40, 50, 75, 100, 200, 500, 1000) if horizon == 1.0 else (50, 1000)
        for k in k_list:
            idx = np.unique(np.round(np.linspace(0, n_fine, k + 1)).astype(int))
            res["K"][str(k)] = floor([idx] * n_outer)
        coarse_idx = np.arange(0, n_fine + 1, sub_steps)
        if horizon == 1.0:
            for r in (0.05, 0.2, 0.5, 0.7, 0.9):
                mrng = np.random.default_rng(stable_seed("bayes-miss", r))
                keep = mrng.random((n_outer, n_coarse + 1)) >= r
                keep[:, 0] = keep[:, -1] = True
                res["missing"][f"{r:g}"] = floor([coarse_idx[row] for row in keep])
            for g in (1, 2, 5, 10):
                res["end"][str(g)] = floor([coarse_idx[: n_coarse + 1 - g]] * n_outer)
                res["end"][str(g)]["formula"] = float(res["mean_y2"] * g * horizon / n_coarse * 1e6)
        out[f"T{horizon:g}"] = res
        print(f"  bayes floor T={horizon:g} done ({time.perf_counter() - start:.0f}s)", flush=True)
    return _save(out, out_dir, "bayes")
