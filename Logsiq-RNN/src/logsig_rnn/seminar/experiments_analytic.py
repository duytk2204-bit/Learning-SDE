"""Experiments without network training (closed-form regressions, geometry, interpolation).

=====================  ==================================================================  =========
experiment             content                                                             questions
=====================  ==================================================================  =========
``baselines``          label statistics, simulator check, constant / ``W_T`` predictors     2.2, 4.1
``properties``         Table 1 of the paper (invariance, uniqueness, universality,          2.3, 4.1,
                       redundancy), drop = linear interpolation, distortion of the          6.1, 6.2,
                       imputation methods, polynomial structure in the noise level          13.3
``olr_floor``          Sig-OLR on large samples and over 400 independent data sets          3.1, 8.x
``truncation``         Sig-OLR as a function of the degree m and of the sample size n       9.1
``counterexample``     ramps with equal end points, closed excursions, Lie bracket          10.x
``interpolation``      imputation error on five signal classes, optimal weights,            11.x
                       self-validation rule, cost of the methods, input data check
=====================  ==================================================================  =========
"""
from __future__ import annotations

import json
import os
import time
from math import comb
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import stats as sps

from ..data.sde import closed_form_solution
from ..models import SigOLR
from ..signature import logsig_dim, lyndon_words, sig_dim, sig_labels, signature
from .data import GridData, label_moments, large_sample, main_dataset, simulate_dual
from .features import distortion, global_signature, levy_areas, sig_sequence
from .impute import NEIGHBOURS, impute
from .missing import make_mask, stable_seed
from .ode import bump, heun, ramp, solve_closed_form
from .stats import r2_score
from .variants import description


def _save(obj: Dict[str, Any], out_dir: str, name: str) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=1, default=float)
    return obj


def _olr_mse(x_train, y_train, x_test, y_test) -> Dict[str, float]:
    model = SigOLR().fit(torch.as_tensor(x_train), torch.as_tensor(y_train))
    tr = model.predict(torch.as_tensor(x_train)).numpy().ravel()
    te = model.predict(torch.as_tensor(x_test)).numpy().ravel()
    return {"train_mse": float(np.mean((tr - y_train) ** 2) * 1e6), "test_mse": float(np.mean((te - y_test) ** 2) * 1e6),
            "test_pred": te}


def _w_count_sig(depth: int) -> np.ndarray:
    """Number of W letters (channel 2) of every signature coordinate up to ``depth``."""
    return np.array([lab.count("2") for lab in sig_labels(2, depth)])


def _w_count_logsig(depth: int) -> np.ndarray:
    return np.array([sum(1 for c in word if c == 1) for level in lyndon_words(2, depth) for word in level])


# --------------------------------------------------------------------------------------
# baselines and labels
# --------------------------------------------------------------------------------------
def run_baselines(out_dir: str, device: torch.device) -> Dict[str, Any]:
    data = main_dataset(1.0)
    tr, te = data.split()
    y = data.y["strat"]
    out: Dict[str, Any] = {"n_train": data.n_train, "n_test": data.n_samples - data.n_train}
    out["labels"] = {conv: {"mean": float(data.y[conv].mean()), "var": float(data.y[conv].var() * 1e6),
                            "var_test": float(data.y[conv][te].var() * 1e6), "mean_y2": float(np.mean(data.y[conv] ** 2))}
                     for conv in ("strat", "ito")}
    out["labels"]["theory"] = {conv: label_moments(1.0, conv) for conv in ("strat", "ito")}
    out["constant"] = float(np.mean((y[te] - y[tr].mean()) ** 2) * 1e6)
    wt = data.paths[:, -1]
    out["poly_wt"] = {}
    for deg in (1, 2, 3, 5):
        coef = np.polyfit(wt[tr], y[tr], deg)
        out["poly_wt"][deg] = float(np.mean((np.polyval(coef, wt[te]) - y[te]) ** 2) * 1e6)
    # simulator check on the fine grid: Milstein labels vs quadrature of the closed form
    times, paths, y_s, y_i = simulate_dual(200, 1.0, 77, full_path=True)
    cf_s = closed_form_solution(times, paths, "stratonovich")
    cf_i = closed_form_solution(times, paths, "ito")
    out["simulator_check"] = {
        "mse_strat_vs_closed_form": float(np.mean((y_s - cf_s) ** 2)),
        "mse_ito_vs_closed_form": float(np.mean((y_i - cf_i) ** 2)),
        "mse_strat_vs_ito": float(np.mean((y_s - y_i) ** 2)),
    }
    # five model counts of parameters
    from ..models import SequenceRNN, count_parameters
    out["parameters"] = {
        "rnn0": count_parameters(SequenceRNN(2, 1, 64, "rnn")), "lstm0": count_parameters(SequenceRNN(2, 1, 64, "lstm")),
        "sig_rnn": count_parameters(SequenceRNN(14, 1, 64, "lstm")), "logsig_rnn": count_parameters(SequenceRNN(8, 1, 64, "lstm")),
        "sig_olr": sig_dim(2, 5) + 1,
    }
    return _save(out, out_dir, "baselines")


# --------------------------------------------------------------------------------------
# properties of the signature (Table 1), drop vs linear, distortion, polynomial structure
# --------------------------------------------------------------------------------------
def _polygon(rng, n=20):
    return np.cumsum(rng.standard_normal((n, 2)), axis=0)


def _refine(path, rng, max_sub=5):
    pts = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        cuts = np.sort(rng.random(rng.integers(0, max_sub)))
        pts.extend(a + c * (b - a) for c in cuts)
        pts.append(b)
    return np.array(pts)


def run_properties(out_dir: str, device: torch.device) -> Dict[str, Any]:
    rng = np.random.default_rng(stable_seed("properties"))
    out: Dict[str, Any] = {}
    out["dims"] = {d: {m: {"sig": sig_dim(d, m), "logsig": logsig_dim(d, m)} for m in range(1, 11 if d == 2 else 7)}
                   for d in (2, 3, 5, 31)}
    sig = lambda p, m=5: signature(torch.as_tensor(p[None], dtype=torch.float64), m)[0].numpy()

    # invariance under reparametrisation: the same polygon with extra points on its edges
    diffs = []
    for _ in range(20):
        p = _polygon(rng)
        diffs.append(np.max(np.abs(sig(p) - sig(_refine(p, rng)))))
    out["invariance_max_abs_diff"] = float(max(diffs))
    # uniqueness up to tree-like equivalence: an out-and-back excursion leaves the signature unchanged
    p = _polygon(rng)
    k = 7
    excursion = np.vstack([p[: k + 1], p[k] + np.array([[0.8, -0.5], [1.3, 0.4]]), np.array([[p[k][0] + 0.8, p[k][1] - 0.5]]), p[k:]])
    out["tree_like_max_abs_diff"] = float(np.max(np.abs(sig(p) - sig(excursion))))
    bad = excursion.copy()
    bad[k + 3] += np.array([0.05, 0.0])
    out["perturbed_excursion_diff"] = float(np.max(np.abs(sig(p) - sig(bad))))

    # redundancy (shuffle relations) and universality (linear model on sig vs log-sig) on D_main
    data = main_dataset(1.0)
    tr, te = data.split()
    t_grid = np.broadcast_to(data.times, data.paths.shape)
    s3 = global_signature(t_grid, data.paths, 3, device).numpy()
    lab = sig_labels(2, 3)
    i1, i2, i12, i21, i22 = (lab.index(x) for x in ("(1)", "(2)", "(1,2)", "(2,1)", "(2,2)"))
    out["shuffle_12"] = float(np.max(np.abs(s3[:, i1] * s3[:, i2] - s3[:, i12] - s3[:, i21])))
    out["shuffle_22"] = float(np.max(np.abs(s3[:, i2] ** 2 - 2 * s3[:, i22])))
    y = data.y["strat"]
    univ = {}
    for m in (3, 4, 5):
        xs = global_signature(t_grid, data.paths, m, device, kind="sig").numpy()
        xl = global_signature(t_grid, data.paths, m, device, kind="logsig").numpy()
        univ[m] = {"sig_olr": _olr_mse(xs[tr], y[tr], xs[te], y[te])["test_mse"],
                   "logsig_olr": _olr_mse(xl[tr], y[tr], xl[te], y[te])["test_mse"],
                   "sig_dim": xs.shape[1], "logsig_dim": xl.shape[1]}
    out["universality"] = univ

    # drop points = linear interpolation (signature of the observed points only)
    equiv = {}
    for rate in (0.05, 0.20, 0.50):
        observed = make_mask({"mech": "mcar", "rate": rate, "keep_end": True}, data.paths, data.times)
        t_lin, w_lin = impute("linear", data.times, data.paths, observed)
        s_lin = global_signature(t_lin, w_lin, 5, device).numpy()
        # irregular paths: pad with repeated last points (zero increments do not change a signature)
        length = observed.sum(axis=1).max()
        pts = np.empty((data.n_samples, length, 2))
        for i in range(data.n_samples):
            idx = np.flatnonzero(observed[i])
            pts[i, : len(idx), 0], pts[i, : len(idx), 1] = data.times[idx], data.paths[i, idx]
            pts[i, len(idx):] = pts[i, len(idx) - 1]
        s_drop = signature(torch.as_tensor(pts, dtype=torch.float64), 5).numpy()
        scale = np.maximum(np.abs(s_lin).max(axis=0), 1e-300)
        equiv[f"{rate:g}"] = {"max_abs": float(np.max(np.abs(s_lin - s_drop))),
                              "max_rel": float(np.max(np.abs(s_lin - s_drop) / scale))}
    out["drop_vs_linear"] = equiv

    # distortion of the completed path for every imputation method
    dist = {}
    for rate in (0.05, 0.20, 0.50):
        observed = make_mask({"mech": "mcar", "rate": rate, "keep_end": True}, data.paths, data.times)
        for method in ("zero_tw", "zero_w", "mean", "median", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"):
            t_hat, w_hat = impute(method, data.times, data.paths, observed)
            dist[f"{rate:g}|{method}"] = distortion(data.times, data.paths, t_hat, w_hat, observed, 4)
    out["distortion"] = dist

    # polynomial structure of the features in the noise level s (direction of the dose experiment)
    missing = {"mech": "mcar", "rate": 0.05, "keep_end": True}
    observed = make_mask(missing, data.paths, data.times)
    eps = np.random.default_rng(stable_seed("fill", description({"missing": missing}))).standard_normal(data.paths.shape)
    sub = slice(data.n_train, data.n_samples)
    paths, obs_s, eps_s = data.paths[sub], observed[sub], eps[sub]
    tg = np.broadcast_to(data.times, paths.shape)

    def feats(s, kind):
        w = np.where(obs_s, paths, paths + s * eps_s)
        if kind == "sig_global":
            return global_signature(tg, w, 5, device).numpy()
        if kind == "logsig_global":
            return global_signature(tg, w, 5, device, kind="logsig").numpy()
        if kind == "sig_seg":
            return sig_sequence(tg, w, "sig", 4, 4, device).numpy().reshape(len(w), 4, -1)
        return sig_sequence(tg, w, "logsig", 4, 4, device).numpy().reshape(len(w), 4, -1)

    poly: Dict[str, Any] = {}
    for kind, counts in (("sig_global", _w_count_sig(5)), ("logsig_global", _w_count_logsig(5)),
                         ("sig_seg", _w_count_sig(4)), ("logsig_seg", _w_count_logsig(4))):
        h = 0.5
        grid = [feats(j * h, kind) for j in range(7)]
        base = grid[0]
        entry = {}
        for k in range(1, int(counts.max()) + 1):
            cols = counts == k
            if not cols.any():
                continue
            # (k+1)-th finite difference of a degree-k polynomial vanishes
            fd = sum((-1) ** (k + 1 - j) * comb(k + 1, j) * grid[j][..., cols] for j in range(k + 2))
            scale = max(np.max(np.abs(g[..., cols])) for g in grid[: k + 2])
            small = [0.005, 0.01, 0.02, 0.05]
            large = [1.0, 1.4, 2.0, 3.0]
            ref = np.sqrt(np.mean(base[..., cols] ** 2))

            def rel_dev(s):
                d = feats(s, kind)[..., cols] - base[..., cols]
                return float(np.sqrt(np.mean(d ** 2)) / ref)

            dev_small = [rel_dev(s) for s in small]
            dev_large = [rel_dev(s) for s in large]
            entry[k] = {
                "n_coords": int(cols.sum()),
                "finite_difference_rel": float(np.max(np.abs(fd)) / scale),
                "slope_small": float(np.polyfit(np.log(small), np.log(dev_small), 1)[0]),
                "slope_large": float(np.polyfit(np.log(large), np.log(dev_large), 1)[0]),
                "rel_dev_s0.1": rel_dev(0.1), "rel_dev_s2": rel_dev(2.0),
            }
        poly[kind] = entry
    poly["counts_depth4"] = {"sig": np.bincount(_w_count_sig(4), minlength=5).tolist(),
                             "logsig": np.bincount(_w_count_logsig(4), minlength=5).tolist()}
    out["polynomial"] = poly
    return _save(out, out_dir, "properties")


# --------------------------------------------------------------------------------------
# Sig-OLR: error floor on large samples and the spread of one run (400 data sets)
# --------------------------------------------------------------------------------------
def run_olr_floor(out_dir: str, device: torch.device, n_datasets: int = 400, fine_grid: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {"labels": {}, "floor": {}, "convergence": {}}
    for horizon, n in ((1.0, 20000), (10.0, 10000)):
        data = large_sample(n, horizon, seed=int(1000 + horizon), batch=2000)
        ys, yi = data.y["strat"], data.y["ito"]
        out["labels"][f"{horizon:g}"] = {
            "n": n,
            "strat": {"mean": float(ys.mean()), "std": float(ys.std()), "var": float(ys.var() * 1e6),
                      "theory": label_moments(horizon, "strat")},
            "ito": {"mean": float(yi.mean()), "std": float(yi.std()), "var": float(yi.var() * 1e6),
                    "theory": label_moments(horizon, "ito")},
            "corr": float(np.corrcoef(ys, yi)[0, 1]), "mean_sq_diff": float(np.mean((ys - yi) ** 2) * 1e6),
        }
        x = global_signature(np.broadcast_to(data.times, data.paths.shape), data.paths, 5, device).numpy()
        n_test = n // 5
        tr, te = slice(0, n - n_test), slice(n - n_test, n)
        for conv in ("strat", "ito"):
            res = _olr_mse(x[tr], data.y[conv][tr], x[te], data.y[conv][te])
            err2 = (res.pop("test_pred") - data.y[conv][te]) ** 2
            top = np.sort(err2)[::-1]
            res.update({"n_train": n - n_test, "n_test": n_test, "kurtosis_sq_err": float(sps.kurtosis(err2, fisher=False)),
                        "share_top1pct": float(top[: max(1, len(top) // 100)].sum() / top.sum())})
            out["floor"][f"{horizon:g}|{conv}"] = res
            conv_curve = {}
            for n_tr in (400, 1600, 4000, 8000, 16000):
                if n_tr <= n - n_test:
                    conv_curve[n_tr] = _olr_mse(x[:n_tr], data.y[conv][:n_tr], x[te], data.y[conv][te])["test_mse"]
            out["convergence"][f"{horizon:g}|{conv}"] = conv_curve

    # one run of the authors' protocol (2200 paths, 2000 / 200) or of the paper's text (2000, 1600 / 400)
    records: List[Dict[str, float]] = []
    start = time.perf_counter()
    for k in range(n_datasets):
        times, paths, y_s, y_i = simulate_dual(2200, 1.0, 5000 + k, full_path=fine_grid)
        stride = (paths.shape[1] - 1) // 1000
        coarse_t, coarse = times[::stride], paths[:, ::stride]
        x1k = global_signature(np.broadcast_to(coarse_t, coarse.shape), coarse, 5, device).numpy()
        rec: Dict[str, float] = {}
        for conv, y in (("strat", y_s), ("ito", y_i)):
            rec[f"{conv}|1k|2000/200"] = _olr_mse(x1k[:2000], y[:2000], x1k[2000:], y[2000:])["test_mse"]
            rec[f"{conv}|1k|1600/400"] = _olr_mse(x1k[:1600], y[:1600], x1k[1600:2000], y[1600:2000])["test_mse"]
        if fine_grid:
            x50k = global_signature(np.broadcast_to(times, paths.shape), paths, 5, device, batch=275).numpy()
            for conv, y in (("strat", y_s), ("ito", y_i)):
                rec[f"{conv}|50k|2000/200"] = _olr_mse(x50k[:2000], y[:2000], x50k[2000:], y[2000:])["test_mse"]
        records.append(rec)
        if (k + 1) % 50 == 0:
            print(f"  olr_floor: {k + 1}/{n_datasets} data sets ({time.perf_counter() - start:.0f}s)", flush=True)
    dist = {}
    for key in records[0]:
        v = np.array([r[key] for r in records])
        dist[key] = {"median": float(np.median(v)), "q025": float(np.quantile(v, 0.025)), "q975": float(np.quantile(v, 0.975)),
                     "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                     "p_le_3.69": float(np.mean(v <= 3.69)), "p_le_3.75": float(np.mean(v <= 3.75)),
                     "p_le_2.25": float(np.mean(v <= 2.25)), "values": v.tolist()}
    out["distribution"] = dist
    out["n_datasets"] = n_datasets
    return _save(out, out_dir, "olr_floor")


# --------------------------------------------------------------------------------------
# truncation degree m and sample size n of Sig-OLR
# --------------------------------------------------------------------------------------
def run_truncation(out_dir: str, device: torch.device, max_depth: int = 10) -> Dict[str, Any]:
    data = large_sample(10000, 1.0, seed=2026, batch=2000, n_train=8000)
    y = data.y["strat"]
    x = global_signature(np.broadcast_to(data.times, data.paths.shape), data.paths, max_depth, device, batch=250).numpy()
    te = slice(8000, 10000)
    out: Dict[str, Any] = {"cells": {}, "rank": {}, "ridge": {}}
    for m in range(1, max_depth + 1):
        p = sig_dim(2, m)
        xm = x[:, :p]
        for n in (100, 200, 400, 800, 1600, 8000):
            out["cells"][f"m{m}|n{n}"] = {k: v for k, v in _olr_mse(xm[:n], y[:n], xm[te], y[te]).items() if k != "test_pred"}
        for n in (1600, 8000):
            z = (xm[:n] - xm[:n].mean(0)) / np.where(xm[:n].std(0) > 0, xm[:n].std(0), 1.0)
            sv = np.linalg.svd(np.hstack([np.ones((n, 1)), z]), compute_uv=False)
            out["rank"][f"m{m}|n{n}"] = {"columns": p + 1, "rank": int(np.sum(sv > sv[0] * 1e-10))}
    # ridge with the penalty chosen by 5-fold cross-validation on the training part
    for m, n in ((7, 200), (8, 400), (9, 400), (9, 800), (10, 1600)):
        if m > max_depth:
            continue
        p = sig_dim(2, m)
        xm = x[:n, :p]
        mu, sd = xm.mean(0), np.where(xm.std(0) > 0, xm.std(0), 1.0)
        z, zt = (xm - mu) / sd, (x[te, :p] - mu) / sd
        best = None
        folds = np.array_split(np.random.default_rng(m * 100 + n).permutation(n), 5)
        for lam in 10.0 ** np.arange(-8, 3):
            err = 0.0
            for f in folds:
                trn = np.setdiff1d(np.arange(n), f)
                a = np.hstack([np.ones((len(trn), 1)), z[trn]])
                coef = np.linalg.solve(a.T @ a + lam * np.diag([0] + [1] * p), a.T @ y[trn])
                err += np.mean((np.hstack([np.ones((len(f), 1)), z[f]]) @ coef - y[f]) ** 2)
            if best is None or err < best[1]:
                best = (lam, err)
        a = np.hstack([np.ones((n, 1)), z])
        coef = np.linalg.solve(a.T @ a + best[0] * np.diag([0] + [1] * p), a.T @ y[:n])
        out["ridge"][f"m{m}|n{n}"] = {"lambda": float(best[0]),
                                      "test_mse": float(np.mean((np.hstack([np.ones((len(zt), 1)), zt]) @ coef - y[te]) ** 2) * 1e6)}
    return _save(out, out_dir, "truncation")


# --------------------------------------------------------------------------------------
# counterexamples: equal end points, ramps, closed excursions
# --------------------------------------------------------------------------------------
def run_counterexample(out_dir: str, device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    T = 10.0
    fine = np.linspace(0.0, T, 200001)
    w_late, w_early = ramp(fine, 9.9, 0.1, 1.0), ramp(fine, 0.0, 0.1, 1.0)
    variants = {
        "full": dict(),
        "no_noise": dict(noise=False),
        "no_forcing_y0_1": dict(forcing=lambda t: 0 * t, y0=1.0),
        "no_mean_reversion": dict(a=0.0),
        "no_forcing_no_reversion_y0_1": dict(forcing=lambda t: 0 * t, y0=1.0, a=0.0),
        "constant_forcing": dict(forcing=lambda t: 1.0 + 0 * t),
    }
    table = {}
    for name, kw in variants.items():
        kw = dict(kw)
        noise = kw.pop("noise", True)
        ya = solve_closed_form(fine, w_late if noise else 0 * fine, **kw)
        yb = solve_closed_form(fine, w_early if noise else 0 * fine, **kw)
        table[name] = {"late": ya, "early": yb, "diff": ya - yb}
    out["ablation"] = table
    coarse = np.linspace(0.0, T, 20001)
    out["heun_check"] = {"late": heun(coarse, ramp(coarse, 9.9, 0.1, 1.0)), "early": heun(coarse, ramp(coarse, 0.0, 0.1, 1.0))}
    out["levy_area"] = {"late": float(levy_areas(fine, w_late[None])[0, 0]), "early": float(levy_areas(fine, w_early[None])[0, 0])}

    # family of ramps: Y_T(tau) and regressions on global / segmented signatures
    grid = np.linspace(0.0, T, 10001)       # kinks of every ramp fall on grid points
    taus = np.round(np.linspace(0.05, 9.85, 197), 2)
    taus = np.unique(np.concatenate([[0.0], taus, [9.9]]))
    w = np.stack([ramp(grid, tau, 0.1, 1.0) for tau in taus])
    y = np.array([solve_closed_form(fine, ramp(fine, tau, 0.1, 1.0)) for tau in taus])
    tg = np.broadcast_to(grid, w.shape)
    reg = {}

    def fit_r2(feat):
        feat = feat.reshape(len(feat), -1)
        varying = feat.std(axis=0) > 1e-10 * np.maximum(np.abs(feat).max(axis=0), 1e-300)
        xf = feat[:, varying]
        a = np.hstack([np.ones((len(xf), 1)), xf])
        coef = np.linalg.lstsq(a, y, rcond=None)[0]
        in_sample = r2_score(y, a @ coef)
        pred = np.empty_like(y)
        for f in np.array_split(np.random.default_rng(1).permutation(len(y)), 5):
            trn = np.setdiff1d(np.arange(len(y)), f)
            c = np.linalg.lstsq(a[trn], y[trn], rcond=None)[0]
            pred[f] = a[f] @ c
        return {"n_coords": int(feat.shape[1]), "n_varying": int(varying.sum()), "r2": float(in_sample),
                "r2_cv": float(r2_score(y, pred))}

    for m in range(1, 6):
        reg[f"global|m{m}"] = fit_r2(global_signature(tg, w, m, device).numpy())
    for m in (1, 2, 3):
        reg[f"N10|m{m}"] = fit_r2(sig_sequence(tg, w, "sig", m, 10, device).numpy())
    out["ramp_family"] = {"taus": taus.tolist(), "y": y.tolist(), "regression": reg}

    # boundary conditions and closed excursions
    def pair(T_, dur, height, closed=False):
        f_ = np.linspace(0.0, T_, 200001)
        shape = bump if closed else ramp
        we, wl = shape(f_, 0.0, dur, height), shape(f_, T_ - dur, dur, height)
        ye, yl = solve_closed_form(f_, we), solve_closed_form(f_, wl)
        g_ = np.linspace(0.0, T_, 20001)
        se = global_signature(g_[None], shape(g_, 0.0, dur, height)[None], 4, device).numpy()[0]
        sl = global_signature(g_[None], shape(g_, T_ - dur, dur, height)[None], 4, device).numpy()[0]
        levels = [sig_dim(2, k) for k in range(1, 5)]
        min_deg = next((k + 1 for k, n_ in enumerate(levels) if np.max(np.abs(se[:n_] - sl[:n_])) > 1e-9), None)
        return {"y_early": ye, "y_late": yl, "diff": yl - ye,
                "a12_early": float(levy_areas(f_, we[None])[0, 0]), "a12_late": float(levy_areas(f_, wl[None])[0, 0]),
                "min_degree": min_deg}

    out["boundary"] = {
        "c=1,dur=0.1,T=10": pair(10.0, 0.1, 1.0), "c=-1": pair(10.0, 0.1, -1.0), "c=2": pair(10.0, 0.1, 2.0),
        "dur=2.5": pair(10.0, 2.5, 1.0), "T=1": pair(1.0, 0.01, 1.0),
        "closed,T=10": pair(10.0, 0.1, 1.0, closed=True), "closed,T=1": pair(1.0, 0.01, 1.0, closed=True),
    }

    # closed excursions at varying positions: levels 1-2 are blind, level 3 is not; N = 2 segments suffice at level 2
    taus_b = np.round(np.linspace(0.5, 9.0, 18), 2)
    wb = np.stack([bump(grid, tau, 1.0, 1.0) for tau in taus_b])
    tgb = np.broadcast_to(grid, wb.shape)
    s4 = global_signature(tgb, wb, 4, device).numpy()
    lab = sig_labels(2, 4)
    lv = [sig_dim(2, k) for k in range(1, 5)]
    spread = {f"level{k}": float(np.max(s4[:, (lv[k - 2] if k > 1 else 0): lv[k - 1]].std(axis=0))) for k in range(1, 5)}
    j112 = lab.index("(1,1,2)")
    slope = np.polyfit(taus_b, s4[:, j112], 1)
    seg2 = sig_sequence(tgb, wb, "sig", 2, 2, device).numpy().reshape(len(wb), -1)
    out["closed_excursions"] = {"taus": taus_b.tolist(), "spread_by_level": spread,
                                "S112": s4[:, j112].tolist(), "S112_slope": float(slope[0]), "S112_intercept": float(slope[1]),
                                "levy_area": levy_areas(grid, wb)[:, 0].tolist(),
                                "segmented_N2_m2_spread": float(np.max(seg2.std(axis=0)))}
    return _save(out, out_dir, "counterexample")


# --------------------------------------------------------------------------------------
# interpolation of five signal classes
# --------------------------------------------------------------------------------------
def _fgn_paths(n_paths: int, n_steps: int, hurst: float, rng) -> np.ndarray:
    """Fractional Brownian motion on ``[0, 1]`` (Davies-Harte), ``Var B_1 = 1``."""
    k = np.arange(n_steps + 1)
    gamma = 0.5 * (np.abs(k + 1) ** (2 * hurst) - 2 * np.abs(k) ** (2 * hurst) + np.abs(k - 1) ** (2 * hurst))
    row = np.concatenate([gamma, gamma[-2:0:-1]])
    lam = np.fft.fft(row).real
    lam = np.maximum(lam, 0.0)
    m = len(row)
    z = rng.standard_normal((n_paths, m)) + 1j * rng.standard_normal((n_paths, m))
    fgn = np.fft.fft(np.sqrt(lam / m)[None, :] * z, axis=1).real[:, :n_steps]
    fgn *= (1.0 / n_steps) ** hurst
    return np.hstack([np.zeros((n_paths, 1)), np.cumsum(fgn, axis=1)])


def signal_classes(data: GridData) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(stable_seed("signals"))
    n, steps = data.n_samples, data.n_steps
    dt = 1.0 / steps
    theta = np.pi
    a = np.exp(-theta * dt)
    sd = np.sqrt((1 - a * a) / (2 * theta))
    ou = np.empty((n, steps + 1))
    ou[:, 0] = rng.standard_normal(n) * np.sqrt(1 / (2 * theta))
    for k in range(steps):
        ou[:, k + 1] = a * ou[:, k] + sd * rng.standard_normal(n)
    t = np.linspace(0, 1, steps + 1)
    freq = rng.uniform(0.5, 4.0, (n, 6, 1))
    phase = rng.uniform(0, 2 * np.pi, (n, 6, 1))
    amp = rng.standard_normal((n, 6, 1)) / np.sqrt(6)
    smooth = np.sum(amp * np.sin(2 * np.pi * freq * t[None, None, :] + phase), axis=1)
    return {"brownian": data.paths, "fbm_h025": _fgn_paths(n, steps, 0.25, rng), "fbm_h075": _fgn_paths(n, steps, 0.75, rng),
            "ou": ou, "smooth": smooth}


def run_interpolation(out_dir: str, device: torch.device) -> Dict[str, Any]:
    data = main_dataset(1.0)
    times = data.times
    signals = signal_classes(data)
    methods = ["mean", "locf", "nearest", "linear", "poly2", "poly3", "pchip", "spline"]
    out: Dict[str, Any] = {"rms": {}, "time_ms": {}, "theory": {}, "weights": {}, "self_validation": {}, "inputs": {}}
    for rate in (0.05, 0.20, 0.50):
        observed = make_mask({"mech": "mcar", "rate": rate, "keep_end": True, "seed": stable_seed("interp", rate)},
                             data.paths, times)
        miss = ~observed
        for sname, x in signals.items():
            step = np.sqrt(np.mean(np.diff(x, axis=1) ** 2))
            for meth in methods:
                start = time.perf_counter()
                _, xh = impute(meth, times, x, observed)
                elapsed = (time.perf_counter() - start) * 1e3
                out["rms"][f"{rate:g}|{sname}|{meth}"] = float(np.sqrt(np.mean((xh - x)[miss] ** 2)) / step)
                out["rms"][f"{rate:g}|{sname}|{meth}|raw"] = float(np.sqrt(np.mean((xh - x)[miss] ** 2)))
                if rate == 0.20:
                    out["time_ms"][f"{sname}|{meth}"] = elapsed
        # Brownian bridge theory on this mask
        n_pts = observed.shape[1]
        prev = np.maximum.accumulate(np.where(observed, np.arange(n_pts)[None, :], 0), axis=1)
        nxt = np.minimum.accumulate(np.where(observed, np.arange(n_pts)[None, :], n_pts)[:, ::-1], axis=1)[:, ::-1]
        k = np.arange(n_pts)[None, :]
        a_, b_ = (k - prev)[miss].astype(float), (nxt - k)[miss].astype(float)
        dt = data.dt
        out["theory"][f"{rate:g}"] = {"linear": float(np.sqrt(np.mean(dt * a_ * b_ / (a_ + b_)))),
                                      "locf": float(np.sqrt(np.mean(dt * a_))),
                                      "nearest": float(np.sqrt(np.mean(dt * np.minimum(a_, b_))))}
        # self-validation: hide 5% more of the observed points and pick the method with the least error there
        rng = np.random.default_rng(stable_seed("selfval", rate))
        extra = observed & (rng.random(observed.shape) < 0.05)
        extra[:, 0] = extra[:, -1] = False
        reduced = observed & ~extra
        for sname, x in signals.items():
            true_err = {m_: out["rms"][f"{rate:g}|{sname}|{m_}"] for m_ in methods}
            val_err = {m_: float(np.sqrt(np.mean((impute(m_, times, x, reduced)[1] - x)[extra] ** 2))) for m_ in methods}
            out["self_validation"][f"{rate:g}|{sname}"] = {"chosen": min(val_err, key=val_err.get),
                                                           "best": min(true_err, key=true_err.get)}
    # optimal linear predictor of a missing point from 2, 4, 6 neighbours (every 10th point hidden)
    for sname, x in signals.items():
        step = np.sqrt(np.mean(np.diff(x, axis=1) ** 2))
        centres = np.arange(10, x.shape[1] - 10, 10)
        n_tr = int(0.8 * len(x))
        res = {}
        for q in (1, 2, 3):
            offsets = [o for j in range(q, 0, -1) for o in (-j,)] + [j for j in range(1, q + 1)]
            feat = np.stack([x[:, centres + o] for o in offsets], axis=-1)
            target = x[:, centres]
            ftr, ttr = feat[:n_tr].reshape(-1, 2 * q), target[:n_tr].ravel()
            coef = np.linalg.lstsq(ftr, ttr, rcond=None)[0]
            pred = feat[n_tr:].reshape(-1, 2 * q) @ coef
            res[2 * q] = {"rms": float(np.sqrt(np.mean((pred - target[n_tr:].ravel()) ** 2)) / step),
                          "weights": coef.tolist()}
        out["weights"][sname] = res
    # the input data of D_main: Brownian increments, no sine wave
    d = np.diff(data.paths, axis=1)
    z = (d / np.sqrt(data.dt)).ravel()
    sub = np.random.default_rng(0).choice(len(z), 200000, replace=False)
    out["inputs"] = {
        "mean_increment": float(d.mean()), "var_increment_over_dt": float(d.var() / data.dt),
        "lag1_autocorr": float(np.mean(d[:, :-1] * d[:, 1:]) / d.var()),
        "quadratic_variation_mean": float(np.mean(np.sum(d ** 2, axis=1))), "ks_pvalue": float(sps.kstest(z[sub], "norm").pvalue),
        "kurtosis": float(sps.kurtosis(z[sub], fisher=False)),
        "corr_w_sin": float(np.mean([np.corrcoef(row, np.sin(np.pi * times))[0, 1] for row in data.paths[:200]])),
    }
    out["neighbours"] = NEIGHBOURS
    return _save(out, out_dir, "interpolation")


ANALYTIC = {
    "baselines": run_baselines, "properties": run_properties, "olr_floor": run_olr_floor,
    "truncation": run_truncation, "counterexample": run_counterexample, "interpolation": run_interpolation,
}

# cheap extras (geometry of the data variants, Bayes risk floors) live in their own module
from .experiments_extra import run_bayes_floor, run_geometry  # noqa: E402

ANALYTIC.update({"geometry": run_geometry, "bayes": run_bayes_floor})

# information floors of the other equations (extension)
from .experiments_ext import run_ext_bayes  # noqa: E402

ANALYTIC["ext_bayes"] = run_ext_bayes

# follow-up questions: missing tail of the path, horizon of the fixed (N, m) configuration
from .experiments_horizon import run_tail_floor  # noqa: E402

ANALYTIC["tail_floor"] = run_tail_floor

# generality tests: commuting noises, path-dependent labels, fractional noise
from .experiments_general import run_gen_floor, run_gen_kriging  # noqa: E402

ANALYTIC.update({"gen_floor": run_gen_floor, "gen_kriging": run_gen_kriging})
