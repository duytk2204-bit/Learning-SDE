"""Generality tests: the experiments where the shared assumptions of the extension break.

The eight equations of ``experiments_ext.py`` share four assumptions (Brownian driver, label
``Y_T``, one time scale, smooth coefficients) and each new structure had one representative.
Three tests:

==============  =====================================================================  ===================
test            equations                                                              experiments
==============  =====================================================================  ===================
commuting       ``matc``: the two-noise system with ``B`` replaced by the identity       floor only
                (``[A, I] = 0``), control for the ``K^-1`` law of ``mat``
path labels     ``paper_mean`` (``int_0^1 Y dt``), ``paper_max`` (``max_t Y_t``) on the      reduced suite
                Brownian paths of ``D_main``                                           without fills
fractional      ``fbm_03`` / ``fbm_07``: the paper's equation driven by a fractional     reduced suite with
                Brownian motion, ``H = 0.3`` / ``0.7``                                  kriging fill
==============  =====================================================================  ===================

Reduced suite (as ``experiments_ext.FULL``): five models clean with frozen tests, MCAR
``r in {20, 50}%`` end kept / may be lost, MAR / blocks of 20 / MNAR saturation at ``r = 20%``,
raw models with ``K in {10, 25, 50, 100}``, Logsig-RNN on the ``(N, m)`` grid; for the fractional
equations also the six fills of ``FILLS6`` and the conditional-mean (kriging) fill at ``r = 20%``.

    python scripts/seminar.py train ext_paper_mean ext_paper_max ext_fbm_03 ext_fbm_07
    python scripts/seminar.py analytic gen_floor gen_kriging
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .equations import EQUATIONS, ext_dataset, sensitivity2, solve_paths
from .experiments_ext import (EXT_GRID_M, EXT_GRID_N, EXT_K, EXT_RATES, conditional_samples, ejob, frozen_tests,
                              grid_override)
from .experiments_train import (FILLS6, FIVE, RAW, SEEDS, _cell, _paired, aux_seeds, endonly_variant, mechanism_variants,
                                missing_variant, steps_override)
from .missing import make_mask, stable_seed
from .runner import ROOT, index_runs, load_runs, model_key
from .stats import holm
from .variants import CLEAN

PATH_LABELS = ["paper_mean", "paper_max"]
FRACTIONAL = ["fbm_03", "fbm_07"]
TRAINED = PATH_LABELS + FRACTIONAL
KRIG = {"fbm_03": "krig30", "fbm_07": "krig70"}
FLOOR_K = [10, 25, 50, 100, 250, 1000]
FLOOR_TAIL = [1, 5, 20, 50, 100, 250]


def fills_of(eq: str) -> List[str]:
    return FILLS6 + [KRIG[eq]] if eq in KRIG else []


def jobs_general(eq: str, seeds=SEEDS) -> List[Dict[str, Any]]:
    out = [ejob(eq, dict(CLEAN), m, aux_seeds(m, seeds), extra=frozen_tests()) for m in FIVE]
    out += [ejob(eq, missing_variant("mcar", 0.2, True, f), m, aux_seeds(m, seeds)) for f in fills_of(eq) for m in FIVE]
    out += [ejob(eq, v, m, aux_seeds(m, seeds)) for v in mechanism_variants()[1:] for m in FIVE]
    out += [ejob(eq, missing_variant("mcar", r, keep, "linear"), m, aux_seeds(m, seeds))
            for r in EXT_RATES for keep in (True, False) for m in FIVE]
    out += [ejob(eq, dict(CLEAN), m, aux_seeds(m, seeds), overrides=steps_override(k)) for k in EXT_K if k != 50 for m in RAW]
    out += [ejob(eq, dict(CLEAN), "logsig_rnn", [s for s in seeds if s in (0, 1)], overrides=grid_override(n, m))
            for n in EXT_GRID_N for m in EXT_GRID_M]
    return out


JOBS = {f"ext_{eq}": (lambda seeds=SEEDS, _eq=eq: jobs_general(_eq, seeds)) for eq in TRAINED}


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------
def summarize_general(eq: str, root: str = ROOT, data_dir: str = os.path.join("data", "seminar_ext")) -> Dict[str, Any]:
    index = index_runs(load_runs(f"ext_{eq}", root))
    meta = dict(ext_dataset(eq, cache_dir=data_dir).meta)
    out: Dict[str, Any] = {"meta": meta, "clean": {m: _cell(index, "clean", m) for m in FIVE}}
    fills = fills_of(eq)
    if fills:
        table: Dict[str, Any] = {}
        for m in FIVE:
            cells, tests = {}, []
            for f in fills:
                v = missing_variant("mcar", 0.2, True, f)["name"]
                c = _cell(index, v, m)
                c.update(_paired(index, v, m))
                cells[f] = c
                tests.append(c.get("p", float("nan")))
            for f, p_adj in zip(fills, holm(tests)):
                cells[f]["p_holm"] = p_adj
            table[m] = cells
        out["fills"] = table
    out["mechanism"] = {v["name"]: {m: dict(_cell(index, v["name"], m), **_paired(index, v["name"], m)) for m in FIVE}
                        for v in mechanism_variants()}
    rate: Dict[str, Any] = {}
    for r in EXT_RATES:
        a, b = missing_variant("mcar", r, True, "linear")["name"], missing_variant("mcar", r, False, "linear")["name"]
        c = endonly_variant(r)["name"]
        rate[f"{r:g}"] = {
            "a": {m: _cell(index, a, m) for m in FIVE}, "b": {m: _cell(index, b, m) for m in FIVE},
            "frozen_a": {m: _cell(index, "clean", m, extra=a) for m in FIVE},
            "frozen_b": {m: _cell(index, "clean", m, extra=b) for m in FIVE},
            "c": {m: _cell(index, "clean", m, extra=c) for m in FIVE},
            "info_b": next(iter(index.get((b, "sig_olr"), {}).values()), {}).get("info", {}),
        }
    out["rate"] = rate
    out["steps"] = {"K": EXT_K, **{m: [_cell(index, "clean", model_key({"model": m, "overrides": steps_override(k)}))
                                     for k in EXT_K] for m in RAW}}
    out["grid"] = {f"N{n}|m{m}": _cell(index, "clean", model_key({"model": "logsig_rnn", "overrides": grid_override(n, m)}))
                   for n in EXT_GRID_N for m in EXT_GRID_M}
    return out


def write_general_summary(root: str = ROOT, data_dir: str = os.path.join("data", "seminar_ext")) -> Dict[str, Any]:
    result = {eq: summarize_general(eq, root, data_dir) for eq in TRAINED
              if os.path.isdir(os.path.join(root, "runs", f"ext_{eq}"))}
    if result:
        folder = os.path.join(root, "summary")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "general.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)
    return result


# --------------------------------------------------------------------------------------
# information floors (nested Monte Carlo) with a Brownian or a fractional driver
# --------------------------------------------------------------------------------------
class _Driver:
    """Outer paths and conditional samples on the fine grid; observed sets are coarse-grid indices."""

    def __init__(self, eq, n_outer: int, n_coarse: int, sub_steps: int, rng: np.random.Generator):
        self.eq, self.sub, self.n_coarse = eq, sub_steps, n_coarse
        self.n_fine = n_coarse * sub_steps
        self.fine_t = np.linspace(0.0, 1.0, self.n_fine + 1)
        self.h = 1.0 / self.n_fine
        self.fractional = abs(eq.hurst - 0.5) > 1e-12
        if self.fractional:
            from .fbm import Conditioner, fbm_paths
            self.cond = Conditioner(self.fine_t, sub_steps, eq.hurst)
            self.w = fbm_paths(n_outer, self.n_fine, eq.hurst, rng)
        else:
            shape = (n_outer, self.n_fine) + ((eq.noise_dim,) if eq.noise_dim > 1 else ())
            inc = rng.standard_normal(shape) * np.sqrt(self.h)
            self.w = np.concatenate([np.zeros((n_outer, 1) + shape[2:]), np.cumsum(inc, axis=1)], axis=1)

    def _fine_mask(self, observed_coarse: np.ndarray) -> np.ndarray:
        mask = np.zeros((observed_coarse.shape[0], self.n_fine + 1), dtype=bool)
        mask[:, ::self.sub] = observed_coarse
        return mask

    def risk(self, observed, n_inner: int, rng: np.random.Generator, batch: int = 50, n_use: Optional[int] = None) -> Dict[str, float]:
        """``E Var(label | observed)``; ``observed`` is a coarse index array (same for all paths) or a bool mask."""
        w = self.w if n_use is None else self.w[:n_use]
        fixed = not (isinstance(observed, np.ndarray) and observed.dtype == bool)
        weights = self.cond.weights(observed) if (self.fractional and fixed) else None
        variances = []
        for i in range(0, w.shape[0], batch):
            wb = w[i:i + batch]
            if self.fractional:
                sample = (self.cond.sample(wb, observed, n_inner, rng, weights) if fixed
                          else self.cond.sample_masks(wb, observed[i:i + batch], n_inner, rng))
            else:
                if fixed:
                    obs_c = np.zeros((wb.shape[0], self.n_coarse + 1), dtype=bool)
                    obs_c[:, observed] = True
                else:
                    obs_c = observed[i:i + batch]
                sample = conditional_samples(wb, self._fine_mask(obs_c), n_inner, self.h, rng)
            y = solve_paths(self.eq, self.fine_t, sample)
            y = y[..., 0] if (self.eq.state_dim > 1 and y.ndim == 3) else y
            variances.append(y.var(axis=1, ddof=1))
        v = np.concatenate(variances)
        return {"risk": float(v.mean() * 1e6), "se": float(v.std(ddof=1) / np.sqrt(len(v)) * 1e6), "n_outer": int(len(v))}


def _fbm_end_variance(hurst: float, n_coarse: int, gs) -> Dict[str, float]:
    """``Var(B_1 | B at the coarse points 1 .. n - g)`` (exact Gaussian conditioning)."""
    from .fbm import fbm_cov
    t = np.linspace(0.0, 1.0, n_coarse + 1)
    out = {}
    for g in gs:
        o = t[1:n_coarse + 1 - g]
        s_oo = fbm_cov(o[:, None], o[None, :], hurst)
        s_to = fbm_cov(np.ones_like(o), o, hurst)
        out[str(g)] = float(1.0 - s_to @ np.linalg.solve(s_oo, s_to))
    return out


def floor_equation(key: str, n_outer: int = 1000, n_inner: int = 16, sub_steps: int = 10, n_outer_random: int = 300,
                   ks=FLOOR_K, gs=FLOOR_TAIL) -> Dict[str, Any]:
    eq = EQUATIONS[key]
    n_coarse = 1000
    rng = np.random.default_rng(stable_seed("gen-floor", key))
    drv = _Driver(eq, n_outer, n_coarse, sub_steps, rng)
    y_full = solve_paths(eq, drv.fine_t, drv.w)
    y = y_full[:, 0] if y_full.ndim == 2 else y_full
    res: Dict[str, Any] = {"label": eq.label, "hurst": eq.hurst, "var_y": float(np.var(y)), "mean_y2": float(np.mean(y ** 2)),
                           "K": {}, "missing": {}, "tail": {}}
    if eq.label == "end":
        res["sigma_T2"] = float(np.mean(sensitivity2(EQUATIONS[key], y_full)))
    if eq.label == "end" and eq.state_dim == 1:
        # Y_T at the end of the path: E[Y_T^2] for the first-order end-point law
        res["mean_yT2"] = res["mean_y2"]
    else:
        y_end = solve_paths(replace(eq, label="end"), drv.fine_t, drv.w)
        y_end = y_end[:, 0] if y_end.ndim == 2 else y_end
        res["mean_yT2"] = float(np.mean(y_end ** 2))
    start = time.perf_counter()
    for k in ks:
        idx = np.unique(np.round(np.linspace(0, n_coarse, k + 1)).astype(int))
        res["K"][str(k)] = drv.risk(idx, n_inner, rng)
        print(f"  {key} K={k}: {res['K'][str(k)]['risk']:.4g}e-6 ({time.perf_counter() - start:.0f}s)", flush=True)
    for r in EXT_RATES:
        keep = np.random.default_rng(stable_seed("gen-floor-miss", key, r)).random((n_outer, n_coarse + 1)) >= r
        keep[:, 0] = keep[:, -1] = True
        n_use = n_outer_random if drv.fractional else None
        res["missing"][f"{r:g}"] = drv.risk(keep[: (n_use or n_outer)], n_inner, rng, n_use=n_use)
        print(f"  {key} MCAR {r:g}: {res['missing'][f'{r:g}']['risk']:.4g}e-6 ({time.perf_counter() - start:.0f}s)", flush=True)
    if drv.fractional:
        res["end_variance"] = _fbm_end_variance(eq.hurst, n_coarse, gs)
    for g in gs:
        idx = np.arange(0, n_coarse + 1 - g)
        cell = drv.risk(idx, n_inner, rng)
        h = g / n_coarse
        if eq.label == "end" and not drv.fractional:
            cell["formula"] = float(res["sigma_T2"] * h * 1e6)
        elif eq.label == "end" and drv.fractional:
            cell["formula"] = float(res["mean_yT2"] * res["end_variance"][str(g)] * 1e6)
        elif eq.label == "mean":
            cell["formula"] = float(res["mean_yT2"] * h ** 3 / 3.0 * 1e6)
        res["tail"][str(g)] = cell
        print(f"  {key} tail g={g}: {cell['risk']:.4g}e-6 ({time.perf_counter() - start:.0f}s)", flush=True)
    return res


def run_gen_floor(out_dir: str, device: Optional[torch.device] = None, n_outer: int = 1000, n_inner: int = 16,
                  sub_steps: int = 10, keys=None) -> Dict[str, Any]:
    path = os.path.join(out_dir, "gen_floor.json")
    out: Dict[str, Any] = {"n_outer": n_outer, "n_inner": n_inner, "sub_steps": sub_steps, "equations": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            out = json.load(handle)
    for key in keys or (["matc"] + TRAINED):
        if key in out["equations"]:
            continue
        out["equations"][key] = floor_equation(key, n_outer, n_inner, sub_steps)
        os.makedirs(out_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1)
    return out


# --------------------------------------------------------------------------------------
# fractional noise: how good is linear interpolation, and do far points carry information?
# --------------------------------------------------------------------------------------
def run_gen_kriging(out_dir: str, device: Optional[torch.device] = None,
                    data_dir: str = os.path.join("data", "seminar_ext")) -> Dict[str, Any]:
    """Reconstruction error of the missing grid values (mean square, ``x 1e-6``) on the data sets.

    ``linear``: linear interpolation between the two observed neighbours; ``neighbours``: the
    conditional mean given those two neighbours and ``B_0 = 0``; ``kriging``: the conditional
    mean given every observed value.  For a Brownian motion the three coincide (Markov
    property); the Brownian paths of ``D_main`` (data set ``paper_mean``) are the control.
    """
    from .fbm import kriging_fill, neighbour_kriging
    from .impute import linear
    out: Dict[str, Any] = {}
    variants = {"mcar20": {"mech": "mcar", "rate": 0.2, "keep_end": True},
                "block20": {"mech": "block", "rate": 0.2, "keep_end": True, "block_len": 20}}
    for key, hurst in (("paper_mean", 0.5), ("fbm_03", 0.3), ("fbm_07", 0.7)):
        data = ext_dataset(key, cache_dir=data_dir)
        paths = data.paths[:500]
        times = data.times
        res: Dict[str, Any] = {}
        for name, spec in variants.items():
            observed = make_mask(spec, paths, times)
            miss = ~observed
            fills = {"linear": linear(times, paths, observed)[1],
                     "neighbours": neighbour_kriging(times, paths, observed, hurst),
                     "kriging": kriging_fill(times, paths, observed, hurst)}
            res[name] = {f: float(np.mean((v - paths)[miss] ** 2) * 1e6) for f, v in fills.items()}
            res[name]["n_missing"] = int(miss.sum())
        out[key] = res
        print(f"  kriging {key}: {res}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "gen_kriging.json"), "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1)
    return out
