"""Extension: the seminar experiments on other stochastic differential equations.

Equations (``equations.py``): Ornstein--Uhlenbeck with three rates, a double well, a
two-noise linear system whose vector fields do not commute, and the paper's equation with
three other rates.  The ``full`` equations get the whole reduced suite, the ``rate`` family
only the parts that depend on the time constant:

=============  ======================================================  ==========================
part           content                                                 equations
=============  ======================================================  ==========================
clean          five models, frozen evaluation on missing-data tests    all
fills          six imputation methods at r = 20 % (MCAR, end kept)     ``ou_pi``, ``dw``, ``mat``
rate           MCAR + linear, r in {20, 50} %, end kept / may be lost  all
mechanism      MAR, blocks of 20, MNAR saturation at r = 20 %          ``ou_pi``, ``dw``, ``mat``
steps          raw models reading K in {10, 25, 50, 100}               all
long steps     K in {200, 500}  (experiment ``ext_long``)              ``ou_10``, ``paper_10/30``
grid           Logsig-RNN, N in {1, 4, 16, 32}, m in {2, 3, 4}          all
bayes          information floor by nested Monte Carlo                 all (+ ``paper_pi``)
=============  ======================================================  ==========================

Raw-sequence models get 3 seeds, the signature networks 5, Sig-OLR is deterministic.

    python scripts/seminar.py train ext_ou_pi ext_dw ext_mat ... [--workers 8 --split-seeds]
    python scripts/seminar.py analytic ext_bayes
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .equations import EQUATIONS, Equation, ext_dataset, sensitivity2, solve_paths
from .experiments_train import (AUX_RAW_SEEDS, FILLS6, FIVE, RAW, SEEDS, _cell, _paired, aux_seeds, endonly_variant, job,
                                mechanism_variants, missing_variant, steps_override)
from .missing import stable_seed
from .runner import ROOT, index_runs, load_runs, model_key
from .stats import holm
from .variants import CLEAN

FULL = ["ou_pi", "dw", "mat"]
RATE_FAMILY = ["ou_1", "ou_10", "paper_1", "paper_10", "paper_30"]
ALL = FULL + RATE_FAMILY
LONG = ["ou_10", "paper_10", "paper_30"]
EXT_RATES = [0.2, 0.5]
EXT_K = [10, 25, 50, 100]
EXT_LONG_K = [200, 500]
EXT_GRID_N = [1, 4, 16, 32]
EXT_GRID_M = [2, 3, 4]


def ejob(eq: str, var: Dict[str, Any], model: str, seeds, overrides=None, extra=None) -> Dict[str, Any]:
    out = job(f"ext_{eq}", var, model, seeds, overrides=overrides, extra=extra)
    out["equation"] = eq
    return out


def frozen_tests() -> List[Dict[str, Any]]:
    return ([missing_variant("mcar", r, keep, "linear") for r in EXT_RATES for keep in (True, False)]
            + [endonly_variant(r) for r in EXT_RATES])


def grid_override(n: int, m: int) -> Dict[str, Any]:
    return {} if (n, m) == (4, 4) else {"depth": m, "n_segments": n}


def jobs_equation(eq: str, seeds=SEEDS) -> List[Dict[str, Any]]:
    out = [ejob(eq, dict(CLEAN), m, aux_seeds(m, seeds), extra=frozen_tests()) for m in FIVE]
    if eq in FULL:
        out += [ejob(eq, missing_variant("mcar", 0.2, True, f), m, aux_seeds(m, seeds)) for f in FILLS6 for m in FIVE]
        out += [ejob(eq, v, m, aux_seeds(m, seeds)) for v in mechanism_variants()[1:] for m in FIVE]
    out += [ejob(eq, missing_variant("mcar", r, keep, "linear"), m, aux_seeds(m, seeds))
            for r in EXT_RATES for keep in (True, False) for m in FIVE]
    out += [ejob(eq, dict(CLEAN), m, aux_seeds(m, seeds), overrides=steps_override(k)) for k in EXT_K if k != 50 for m in RAW]
    out += [ejob(eq, dict(CLEAN), "logsig_rnn", [s for s in seeds if s in (0, 1)], overrides=grid_override(n, m))
            for n in EXT_GRID_N for m in EXT_GRID_M]
    return out


def jobs_long(seeds=SEEDS) -> List[Dict[str, Any]]:
    return [ejob(eq, dict(CLEAN), m, aux_seeds(m, seeds), overrides={"steps": k}) for eq in LONG for k in EXT_LONG_K for m in RAW]


JOBS = {f"ext_{eq}": (lambda seeds=SEEDS, _eq=eq: jobs_equation(_eq, seeds)) for eq in ALL}
JOBS["ext_long"] = jobs_long


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------
def summarize_equation(eq: str, root: str = ROOT, data_dir: str = os.path.join("data", "seminar_ext")) -> Dict[str, Any]:
    index = index_runs(load_runs(f"ext_{eq}", root))
    meta = dict(ext_dataset(eq, cache_dir=data_dir).meta)
    out: Dict[str, Any] = {"meta": meta, "clean": {m: _cell(index, "clean", m) for m in FIVE}}
    if eq in FULL:
        fills: Dict[str, Any] = {}
        for m in FIVE:
            cells, tests = {}, []
            for f in FILLS6:
                v = missing_variant("mcar", 0.2, True, f)["name"]
                c = _cell(index, v, m)
                c.update(_paired(index, v, m))
                cells[f] = c
                tests.append(c.get("p", float("nan")))
            for f, p_adj in zip(FILLS6, holm(tests)):
                cells[f]["p_holm"] = p_adj
            fills[m] = cells
        out["fills"] = fills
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
    ks = EXT_K + (EXT_LONG_K if eq in LONG else [])
    out["steps"] = {"K": ks, **{m: [_cell(index, "clean", model_key({"model": m, "overrides": steps_override(k)})) for k in ks]
                                for m in RAW}}
    out["grid"] = {f"N{n}|m{m}": _cell(index, "clean", model_key({"model": "logsig_rnn", "overrides": grid_override(n, m)}))
                   for n in EXT_GRID_N for m in EXT_GRID_M}
    return out


def write_ext_summary(root: str = ROOT, data_dir: str = os.path.join("data", "seminar_ext")) -> Dict[str, Any]:
    result = {eq: summarize_equation(eq, root, data_dir) for eq in ALL if os.path.isdir(os.path.join(root, "runs", f"ext_{eq}"))}
    folder = os.path.join(root, "summary")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "ext.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    return result


# --------------------------------------------------------------------------------------
# information floor (Bayes risk) for any equation, by nested Monte Carlo
# --------------------------------------------------------------------------------------
def _neighbours(observed: np.ndarray):
    """For a fine-grid mask ``(B, n)``: previous / next observed index of every point and the last observed one."""
    n = observed.shape[1]
    ar = np.arange(n)
    prev = np.maximum.accumulate(np.where(observed, ar, 0), axis=1)
    nxt = np.where(observed, ar, n)
    nxt = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]
    last = n - 1 - np.argmax(observed[:, ::-1], axis=1)
    return prev, nxt, last


def conditional_samples(w: np.ndarray, observed: np.ndarray, n_inner: int, h: float, rng: np.random.Generator) -> np.ndarray:
    """Paths drawn from the law of the Brownian path given its values at the observed fine-grid points.

    ``w``: ``(B, n)`` or ``(B, n, d)``; returns ``(B, n_inner, n[, d])``: Brownian bridges between
    observed points (every channel), a free Brownian motion after the last observed point.
    """
    b, n = observed.shape
    extra = w.shape[2:]
    z = np.concatenate([np.zeros((b, n_inner, 1) + extra),
                        np.cumsum(rng.standard_normal((b, n_inner, n - 1) + extra) * np.sqrt(h), axis=2)], axis=2)
    prev, nxt, last = _neighbours(observed)
    ar = np.arange(n)[None, :]
    after = ar > last[:, None]
    q = np.where(after, prev, np.minimum(nxt, n - 1))       # after the last observation: q = prev = last
    lam = np.where(after, 0.0, (ar - prev) / np.maximum(q - prev, 1))
    tail = (1,) * len(extra)
    rows = np.arange(b)[:, None]
    lam_w = lam.reshape(lam.shape + tail)
    w_lin = w[rows, prev] * (1 - lam_w) + w[rows, q] * lam_w                      # (B, n[, d])
    r3, i3 = np.arange(b)[:, None, None], np.arange(n_inner)[None, :, None]
    lam_z = lam[:, None, :].reshape((b, 1, n) + tail)
    z_lin = z[r3, i3, prev[:, None, :]] * (1 - lam_z) + z[r3, i3, q[:, None, :]] * lam_z
    return w_lin[:, None] + z - z_lin       # observed points keep their values; bridges in between


def _risk(eq: Equation, fine_t: np.ndarray, w: np.ndarray, observed: np.ndarray, n_inner: int,
          rng: np.random.Generator, batch: int) -> Dict[str, float]:
    h = float(fine_t[1] - fine_t[0])
    variances = []
    for i in range(0, w.shape[0], batch):
        sample = conditional_samples(w[i:i + batch], observed[i:i + batch], n_inner, h, rng)
        y = solve_paths(eq, fine_t, sample)
        y = y[..., 0] if eq.state_dim > 1 else y
        variances.append(y.var(axis=1, ddof=1))
    v = np.concatenate(variances)
    return {"risk": float(v.mean() * 1e6), "se": float(v.std(ddof=1) / np.sqrt(len(v)) * 1e6)}


def bayes_equation(key: str, n_outer: int = 1000, n_inner: int = 16, sub_steps: int = 10, batch: int = 50) -> Dict[str, Any]:
    eq = EQUATIONS[key] if key in EQUATIONS else Equation("paper_pi", "paper", rate=np.pi, scale=1.0)
    n_coarse = 1000
    n_fine = n_coarse * sub_steps
    fine_t = np.linspace(0.0, 1.0, n_fine + 1)
    rng = np.random.default_rng(stable_seed("ext-bayes", key))
    shape = (n_outer, n_fine) + ((eq.noise_dim,) if eq.noise_dim > 1 else ())
    w = np.concatenate([np.zeros((n_outer, 1) + shape[2:]), np.cumsum(rng.standard_normal(shape) * np.sqrt(1.0 / n_fine), axis=1)], axis=1)
    y_full = solve_paths(eq, fine_t, w)
    y = y_full[:, 0] if eq.state_dim > 1 else y_full
    res: Dict[str, Any] = {"mean_y2": float(np.mean(y ** 2)), "var_y": float(np.var(y)),
                           "sigma_T2": float(np.mean(sensitivity2(eq, y_full))), "K": {}, "missing": {}, "end": {}}
    for k in (10, 25, 50, 100, 1000):
        mask = np.zeros((n_outer, n_fine + 1), dtype=bool)
        mask[:, np.unique(np.round(np.linspace(0, n_fine, k + 1)).astype(int))] = True
        res["K"][str(k)] = _risk(eq, fine_t, w, mask, n_inner, rng, batch)
    coarse = np.arange(0, n_fine + 1, sub_steps)
    for r in EXT_RATES:
        keep = np.random.default_rng(stable_seed("ext-bayes-miss", r)).random((n_outer, n_coarse + 1)) >= r
        keep[:, 0] = keep[:, -1] = True
        mask = np.zeros((n_outer, n_fine + 1), dtype=bool)
        mask[:, coarse] = keep
        res["missing"][f"{r:g}"] = _risk(eq, fine_t, w, mask, n_inner, rng, batch)
    for g in (1, 5):
        mask = np.zeros((n_outer, n_fine + 1), dtype=bool)
        mask[:, coarse[: n_coarse + 1 - g]] = True
        res["end"][str(g)] = _risk(eq, fine_t, w, mask, n_inner, rng, batch)
        res["end"][str(g)]["formula"] = float(res["sigma_T2"] * g / n_coarse * 1e6)
    return res


def run_ext_bayes(out_dir: str, device: Optional[torch.device] = None, n_outer: int = 1000, n_inner: int = 16,
                  sub_steps: int = 10, keys=None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_outer": n_outer, "n_inner": n_inner, "sub_steps": sub_steps, "equations": {}}
    start = time.perf_counter()
    for key in keys or (["paper_pi"] + ALL):
        out["equations"][key] = bayes_equation(key, n_outer, n_inner, sub_steps)
        print(f"  ext bayes {key} done ({time.perf_counter() - start:.0f}s)", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "ext_bayes.json"), "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1)
    return out
