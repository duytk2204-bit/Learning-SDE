"""Experiments that train networks: job lists and summaries.

All runs of the ``main`` namespace share one store, so an identical (variant, model, seed)
appearing in several experiments is trained once (for instance the MCAR 20% / linear
variant of the imputation, missing-rate and mechanism experiments).

=====================  =======================================================  ==============
experiment             content                                                  questions
=====================  =======================================================  ==============
``clean``              five models on clean ``D_main`` (+ raw models on 1000     4.1, 12.x
                       steps); frozen evaluation on modified test sets
``imputation6``        6 imputation methods x r in {5, 20}%                      6.3
``imputation9``        9 imputation methods x r in {5, 20, 50}%                  11.4
``dose``               noisy imputed values W + s eps at r = 5%, 12 levels s     6.4, 12.7, 13.3
``rate``               MCAR + linear, r = 5..90%, end point kept / may be lost   7.1, 7.2, 13.4
``mechanism``          MCAR, MAR, blocks, MNAR saturation at r = 20%             7.3, 13.5
``grid``               (N, m) grid of Logsig-RNN / Sig-RNN at T = 1 and T = 10    9.2
``steps``              raw models reading K = 10 .. 1000 steps                   12.1, 12.5, 12.6
``denoise``            blind noise estimation + Kalman-RTS / other filters       13.2
=====================  =======================================================  ==============
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from .missing import stable_seed  # noqa: F401  (documentation: masks depend on the variant only)
from .runner import ROOT, index_runs, load_runs, model_key
from .stats import holm, paired_test, summary, threshold_onset
from .variants import CLEAN, variant

SEEDS = [0, 1, 2, 3, 4]
# The raw-sequence models almost never reach the loss threshold, so each of their runs costs the full
# 25k steps (~100 s on a T4 against ~15-40 s for the signature models).  To stay within the compute
# budget they get 3 seeds in the auxiliary experiments (dose, rate, mechanism, imputation9); clean,
# imputation6 and steps keep 5 seeds for every model.
RAW = ("rnn0", "lstm0")
AUX_RAW_SEEDS = [0, 1, 2]
FIVE = ["rnn0", "lstm0", "sig_olr", "sig_rnn", "logsig_rnn"]
SIG3 = ["sig_olr", "sig_rnn", "logsig_rnn"]
FILLS6 = ["zero_tw", "zero_w", "mean", "median", "locf", "linear"]
FILLS9 = ["zero_w", "mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"]
DOSE_LEVELS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.4, 2.0]
RATES = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
K_LIST = [10, 20, 25, 30, 40, 50, 75, 100, 200, 500, 1000]
GRID_N = [1, 2, 4, 8, 16, 32, 40]
GRID_M = [1, 2, 3, 4, 5]


# --------------------------------------------------------------------------------------
# variant names
# --------------------------------------------------------------------------------------
def miss(mech: str, rate: float, keep_end: bool = True, block_len: Optional[int] = None) -> Dict[str, Any]:
    spec = {"mech": mech, "rate": rate, "keep_end": keep_end}
    if block_len is not None:
        spec["block_len"] = block_len
    return spec


def vname(mech: str, rate: float, keep_end: bool, fill: str) -> str:
    return f"{mech}{int(round(rate * 100)):02d}_{'keep' if keep_end else 'lose'}_{fill}"


def missing_variant(mech: str, rate: float, keep_end: bool, fill: str, block_len: Optional[int] = None) -> Dict[str, Any]:
    return variant(vname(mech, rate, keep_end, fill), miss(mech, rate, keep_end, block_len), fill)


def dose_variant(s: float) -> Dict[str, Any]:
    if s == 0:
        return dict(CLEAN)
    return variant(f"dose_s{s:g}", miss("mcar", 0.05, True), None, {"type": "fill", "s": s})


def endonly_variant(rate: float) -> Dict[str, Any]:
    return variant(f"endonly{int(round(rate * 100)):02d}", miss("mcar", rate, False), "endpoint_only")


def frozen_tests() -> List[Dict[str, Any]]:
    tests = [dose_variant(s) for s in DOSE_LEVELS if s > 0]
    tests += [endonly_variant(r) for r in RATES]
    tests += [missing_variant("mcar", r, keep, "linear") for r in RATES for keep in (True, False)]
    return tests


def job(exp_store: str, var: Dict[str, Any], model: str, seeds=SEEDS, horizon: float = 1.0,
        overrides: Optional[Dict[str, Any]] = None, extra=None, labels: str = "strat") -> Dict[str, Any]:
    return {"exp": exp_store, "horizon": horizon, "labels": labels, "variant": var, "model": model,
            "overrides": overrides or {}, "seeds": list(seeds), "extra": extra or []}


def steps_override(k: int) -> Dict[str, Any]:
    return {} if k == 50 else {"steps": k}


def aux_seeds(model: str, seeds) -> List[int]:
    """Seeds of a model in an auxiliary experiment (fewer for the raw-sequence models)."""
    return [s for s in seeds if s in AUX_RAW_SEEDS] if model in RAW else list(seeds)


# --------------------------------------------------------------------------------------
# job lists
# --------------------------------------------------------------------------------------
def jobs_clean(seeds=SEEDS) -> List[Dict[str, Any]]:
    out = [job("main", dict(CLEAN), m, seeds, extra=frozen_tests()) for m in FIVE]
    out += [job("main", dict(CLEAN), m, seeds, overrides={"steps": 1000}) for m in ("rnn0", "lstm0")]
    return out


def jobs_imputation6(seeds=SEEDS) -> List[Dict[str, Any]]:
    return [job("main", missing_variant("mcar", r, True, f), m, seeds)
            for r in (0.05, 0.20) for f in FILLS6 for m in FIVE]


def jobs_imputation9(seeds=SEEDS) -> List[Dict[str, Any]]:
    return [job("main", missing_variant("mcar", r, True, f), m, aux_seeds(m, seeds))
            for r in (0.05, 0.20, 0.50) for f in FILLS9 for m in FIVE]


def jobs_dose(seeds=SEEDS) -> List[Dict[str, Any]]:
    return [job("main", dose_variant(s), m, aux_seeds(m, seeds)) for s in DOSE_LEVELS if s > 0 for m in FIVE]


def jobs_rate(seeds=SEEDS) -> List[Dict[str, Any]]:
    return [job("main", missing_variant("mcar", r, keep, "linear"), m, aux_seeds(m, seeds))
            for r in RATES for keep in (True, False) for m in FIVE]


def mechanism_variants() -> List[Dict[str, Any]]:
    return [missing_variant("mcar", 0.20, True, "linear"),
            missing_variant("mar", 0.20, True, "linear"),
            missing_variant("block", 0.20, True, "linear", block_len=20),
            missing_variant("mnar", 0.20, True, "linear")]


def jobs_mechanism(seeds=SEEDS) -> List[Dict[str, Any]]:
    return [job("main", v, m, aux_seeds(m, seeds)) for v in mechanism_variants() for m in FIVE]


def grid_variant(horizon: float) -> Dict[str, Any]:
    return dict(CLEAN, name=f"clean_T{horizon:g}")


def jobs_grid(seeds=(0, 1), sig_seeds=(0,)) -> List[Dict[str, Any]]:
    out = []
    for horizon in (1.0, 10.0):
        for n in GRID_N:
            for m in GRID_M:
                over = {"depth": m, "n_segments": n}
                out.append(job("grid", grid_variant(horizon), "logsig_rnn", seeds, horizon, over))
                if m >= 2:
                    out.append(job("grid", grid_variant(horizon), "sig_rnn", sig_seeds, horizon, over))
    return out


def jobs_steps(seeds=SEEDS) -> List[Dict[str, Any]]:
    out = [job("main", dict(CLEAN), m, seeds, overrides=steps_override(k)) for k in K_LIST for m in ("rnn0", "lstm0")]
    for k in (50, 1000):
        for r in (0.05, 0.20):
            for f in ("zero_tw", "linear"):
                for m in ("rnn0", "lstm0"):
                    out.append(job("main", missing_variant("mcar", r, True, f), m, seeds, overrides=steps_override(k)))
    return out


DENOISE_A_LEVELS = [0.03, 0.1, 0.3, 1.0]
DENOISE_A_PROC = ["none", "relinear", "kalman", "hampel", "movavg5"]
DENOISE_B_LEVELS = [0.01, 0.03, 0.1]


def denoise_variants() -> List[Dict[str, Any]]:
    out = []
    for s in DENOISE_A_LEVELS:
        for p in DENOISE_A_PROC:
            out.append(variant(f"denA_s{s:g}_{p}", miss("mcar", 0.20, True), None, {"type": "fill", "s": s}, p))
    for s in DENOISE_B_LEVELS:
        out.append(variant(f"denB_s{s:g}_none", None, None, {"type": "white", "s": s}, "none"))
        out.append(variant(f"denB_s{s:g}_kalman", None, None, {"type": "white", "s": s}, "kalman"))
        out.append(variant(f"denB_s{s:g}_kalman_end10", None, None,
                           {"type": "white", "s": s, "endpoint_repeats": 10}, "kalman"))
    return out


def jobs_denoise(seeds=SEEDS) -> List[Dict[str, Any]]:
    return [job("main", v, m, seeds) for v in denoise_variants() for m in SIG3]


JOBS = {
    "clean": jobs_clean, "imputation6": jobs_imputation6, "imputation9": jobs_imputation9, "dose": jobs_dose,
    "rate": jobs_rate, "mechanism": jobs_mechanism, "grid": jobs_grid, "steps": jobs_steps, "denoise": jobs_denoise,
}


# --------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------
def _cell(index, var: str, mkey: str, field: str = "test_mse", extra: Optional[str] = None) -> Dict[str, Any]:
    runs = index.get((var, mkey), {})
    if not runs:
        return {"n": 0}
    if extra is None:
        vals = [runs[s][field] for s in sorted(runs)]
    else:
        vals = [runs[s]["extra"][extra] for s in sorted(runs)]
    out = summary(vals)
    out["seeds"] = sorted(runs)
    r0 = runs[sorted(runs)[0]]
    out["steps_mean"] = float(np.mean([runs[s]["steps"] for s in runs]))
    out["train_time_mean"] = float(np.mean([runs[s]["train_time_s"] for s in runs]))
    out["train_mse_mean"] = float(np.mean([runs[s]["train_mse"] for s in runs]) * 1e6)
    out["reached"] = int(sum(bool(runs[s]["reached_tolerance"]) for s in runs))
    out["info"] = r0.get("info", {})
    return out


def _paired(index, var: str, mkey: str, base_var: str = "clean", base_mkey: Optional[str] = None) -> Dict[str, float]:
    a = index.get((var, mkey), {})
    b = index.get((base_var, base_mkey or mkey), {})
    common = sorted(set(a) & set(b))
    if not common:
        return {"ratio": float("nan"), "p": float("nan")}
    return paired_test([a[s]["test_mse"] for s in common], [b[s]["test_mse"] for s in common])


def summarize_main(root: str = ROOT) -> Dict[str, Any]:
    """Every summary table of the ``main`` namespace (written to ``<root>/summary``)."""
    index = index_runs(load_runs("main", root))
    out: Dict[str, Any] = {}

    # clean baselines and raw models on 1000 steps
    out["clean"] = {m: _cell(index, "clean", m) for m in FIVE}
    out["clean"].update({f"{m}_steps1000": _cell(index, "clean", f"{m}_steps1000") for m in ("rnn0", "lstm0")})

    # imputation (6 and 9 methods): absolute errors and paired ratios with Holm per model
    for name, fills, rates in (("imputation6", FILLS6, (0.05, 0.20)), ("imputation9", FILLS9, (0.05, 0.20, 0.50))):
        table: Dict[str, Any] = {}
        for m in FIVE:
            cells, tests = {}, []
            for r in rates:
                for f in fills:
                    v = vname("mcar", r, True, f)
                    c = _cell(index, v, m)
                    c.update(_paired(index, v, m))
                    cells[v] = c
                    tests.append((v, c.get("p", float("nan"))))
            adjusted = holm([p for _, p in tests])
            for (v, _), p_adj in zip(tests, adjusted):
                cells[v]["p_holm"] = p_adj
            table[m] = cells
        out[name] = table

    # dose-response: retrained and frozen (clean model, noisy test set)
    dose: Dict[str, Any] = {"levels": DOSE_LEVELS, "retrain": {}, "frozen": {}, "threshold": {}}
    for m in FIVE:
        retrain, frozen = [], []
        for s in DOSE_LEVELS:
            v = dose_variant(s)["name"]
            retrain.append(_cell(index, v, m))
            frozen.append(_cell(index, "clean", m) if s == 0 else _cell(index, "clean", m, extra=v))
        dose["retrain"][m], dose["frozen"][m] = retrain, frozen
        for mode, cells in (("retrain", retrain), ("frozen", frozen)):
            if cells[0].get("n", 0) and all(c.get("n", 0) for c in cells):
                dose["threshold"].setdefault(m, {})[mode] = threshold_onset(
                    DOSE_LEVELS, [c["mean"] for c in cells], [c["se"] for c in cells], cells[0]["mean"], cells[0]["se"])
    out["dose"] = dose

    # missing rate, end point kept (a) / may be lost (b) / only W_T replaced on clean paths (c)
    rate: Dict[str, Any] = {"rates": RATES, "a": {}, "b": {}, "c": {}, "frozen_a": {}, "frozen_b": {}, "info": {}}
    for m in FIVE:
        rate["a"][m] = [_cell(index, vname("mcar", r, True, "linear"), m) for r in RATES]
        rate["b"][m] = [_cell(index, vname("mcar", r, False, "linear"), m) for r in RATES]
        rate["c"][m] = [_cell(index, "clean", m, extra=endonly_variant(r)["name"]) for r in RATES]
        rate["frozen_a"][m] = [_cell(index, "clean", m, extra=vname("mcar", r, True, "linear")) for r in RATES]
        rate["frozen_b"][m] = [_cell(index, "clean", m, extra=vname("mcar", r, False, "linear")) for r in RATES]
    for r in RATES:
        rec = index.get((vname("mcar", r, False, "linear"), "sig_olr"), {})
        if rec:
            rate["info"][f"{r:g}"] = next(iter(rec.values()))["info"]
    out["rate"] = rate

    # missingness mechanisms
    mech: Dict[str, Any] = {}
    for v in mechanism_variants():
        mech[v["name"]] = {m: dict(_cell(index, v["name"], m), **_paired(index, v["name"], m)) for m in FIVE}
    out["mechanism"] = mech

    # raw models: number of steps K, and 50 vs 1000 steps under missing data
    steps: Dict[str, Any] = {"K": K_LIST, "clean": {}, "missing": {}}
    for m in ("rnn0", "lstm0"):
        steps["clean"][m] = [_cell(index, "clean", model_key({"model": m, "overrides": steps_override(k)})) for k in K_LIST]
        for k in (50, 1000):
            mk = model_key({"model": m, "overrides": steps_override(k)})
            for r in (0.05, 0.20):
                for f in ("zero_tw", "linear"):
                    steps["missing"].setdefault(m, {})[f"K{k}_{vname('mcar', r, True, f)}"] = _cell(index, vname("mcar", r, True, f), mk)
    out["steps"] = steps

    # denoising
    den: Dict[str, Any] = {}
    for v in denoise_variants():
        den[v["name"]] = {m: _cell(index, v["name"], m) for m in SIG3}
    out["denoise"] = den
    return out


def summarize_grid(root: str = ROOT) -> Dict[str, Any]:
    index = index_runs(load_runs("grid", root))
    out: Dict[str, Any] = {"N": GRID_N, "M": GRID_M, "cells": {}}
    for horizon in (1.0, 10.0):
        var = grid_variant(horizon)["name"]
        for model in ("logsig_rnn", "sig_rnn"):
            for n in GRID_N:
                for m in GRID_M:
                    mk = model_key({"model": model, "overrides": {"depth": m, "n_segments": n}})
                    c = _cell(index, var, mk)
                    if c.get("n", 0):
                        out["cells"][f"T{horizon:g}|{model}|N{n}|m{m}"] = c
    return out


def write_summaries(root: str = ROOT) -> Dict[str, Any]:
    folder = os.path.join(root, "summary")
    os.makedirs(folder, exist_ok=True)
    result = {"main": summarize_main(root), "grid": summarize_grid(root)}
    for name, obj in result.items():
        with open(os.path.join(folder, f"{name}.json"), "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=1)
    return result
