"""Section 5.1 -- learning the solution map of an SDE (Table 2).

Four methods are compared on three kinds of inputs (high frequency, down-sampling, missing
data):

1. ``RNN_0``      -- the conventional RNN model on the raw stream;
2. ``Sig-OLR``    -- the linear model on the signature (degree 5 -> 62 features);
3. ``Sig-RNN``    -- the RNN model with the signature sequence (N = 4, degree 3 -> 14);
4. ``Logsig-RNN`` -- the proposed model (N = 4, degree 4 -> 8).

2000 samples of ``(X, Y_T)`` are simulated, 80% for training and the rest for testing.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from ..data.sde import (
    SDEDataset,
    downsample,
    drop_points,
    load_sde_dataset,
    save_sde_dataset,
    simulate_sde,
)
from ..data.segmentation import pad_segments_by_time, sequence_features
from ..engine.regression import train_until_tolerance
from ..layers import LogSignatureSequence
from ..models import SequenceRNN, SigOLR
from ..signature import logsig_dim, sig_dim
from ..utils.misc import load_json, save_json, seed_everything, sync
from . import paper


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def get_dataset(cfg: Dict[str, Any], log: Callable[..., None]) -> SDEDataset:
    """Simulate (or load from the cache) the synthetic SDE data set."""
    data_cfg = cfg["data"]
    os.makedirs(data_cfg["dir"], exist_ok=True)
    name = "sde_{interpretation}_S{n_samples}_n{n_steps}_T{horizon:g}_seed{seed}.npz".format(**data_cfg)
    path = os.path.join(data_cfg["dir"], name)
    if os.path.exists(path):
        log(f"loading cached SDE data {path}")
        return load_sde_dataset(path)
    log(
        "simulating {n_samples} paths with Milstein's method, step T/{n_steps}, T = {horizon:g} "
        "({interpretation})".format(**data_cfg)
    )
    start = time.perf_counter()
    dataset = simulate_sde(
        n_samples=data_cfg["n_samples"], n_steps=data_cfg["n_steps"], horizon=data_cfg["horizon"],
        seed=data_cfg["seed"], interpretation=data_cfg["interpretation"],
    )
    log(f"  done in {time.perf_counter() - start:.1f}s; Y_T mean {dataset.targets.mean():+.4f}, var {dataset.targets.var():.3e}")
    save_sde_dataset(dataset, path)
    return dataset


class Regime:
    """One kind of input of Table 2: either a shared regular grid or per-sample time stamps."""

    def __init__(self, name: str, times: np.ndarray, paths: np.ndarray, horizon: float) -> None:
        self.name = name
        self.times = times  # (n,) shared grid, or (S, n) per-sample observation times
        self.paths = paths  # (S, n) observed values of W
        self.horizon = horizon

    @property
    def regular(self) -> bool:
        return self.times.ndim == 1

    @property
    def n_points(self) -> int:
        return self.paths.shape[1]


def build_regimes(dataset: SDEDataset, cfg: Dict[str, Any]) -> Dict[str, Regime]:
    regimes: Dict[str, Regime] = {}
    rcfg = cfg["regimes"]
    if rcfg.get("high_frequency", {}).get("enabled", True):
        regimes["high_frequency"] = Regime("high_frequency", dataset.times, dataset.paths, dataset.horizon)
    if rcfg.get("downsampling", {}).get("enabled", True):
        t, w = downsample(dataset.times, dataset.paths, rcfg["downsampling"]["n_steps"])
        regimes["downsampling"] = Regime("downsampling", t, w, dataset.horizon)
    if rcfg.get("missing_data", {}).get("enabled", True):
        mcfg = rcfg["missing_data"]
        t, w = downsample(dataset.times, dataset.paths, mcfg["n_steps"])
        t, w = drop_points(t, w, mcfg["drop_rate"], mcfg.get("seed", 0))
        regimes["missing_data"] = Regime("missing_data", t, w, dataset.horizon)
    return regimes


# --------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------
@torch.no_grad()
def signature_features(
    regime: Regime, kind: str, depth: int, n_segments: int, device: torch.device, batch_size: int = 200
) -> Tuple[Tensor, float]:
    """(Log-)signature sequence of the time-augmented path ``X = (t, W)`` over ``N`` equal
    sub-intervals of ``[0, T]``: ``(S, N, features)`` in double precision, and the
    computation time."""
    sync(device)
    start = time.perf_counter()
    if regime.regular:
        layer = LogSignatureSequence(depth, n_segments, kind=kind)
        t = torch.as_tensor(regime.times, dtype=torch.float64, device=device)
        out = []
        for i in range(0, len(regime.paths), batch_size):
            w = torch.as_tensor(regime.paths[i : i + batch_size], dtype=torch.float64, device=device)
            path = torch.stack([t.expand_as(w), w], dim=-1)  # X_t = (t, W_t)
            out.append(layer(path).cpu())
        feats = torch.cat(out)
    else:
        # irregular observation times: cut the interpolated path at the fixed times u_k = k T / N
        edges = np.linspace(0.0, regime.horizon, n_segments + 1)
        values = [np.stack([t, w], axis=1) for t, w in zip(regime.times, regime.paths)]
        increments, _ = pad_segments_by_time(list(regime.times), values, edges)
        feats = sequence_features(increments, depth, kind=kind, batch_size=batch_size, device=str(device))
    sync(device)
    return feats, time.perf_counter() - start


# --------------------------------------------------------------------------------------
# methods
# --------------------------------------------------------------------------------------
def _split(n: int, train_fraction: float) -> Tuple[slice, slice]:
    n_train = int(round(n * train_fraction))
    return slice(0, n_train), slice(n_train, n)


def run_rnn(
    features: Tensor, targets: Tensor, train_cfg: Dict[str, Any], hidden: int, rnn_type: str,
    seed: int, device: torch.device, log: Callable[..., None],
) -> Dict[str, Any]:
    tr, te = _split(len(features), train_cfg["train_fraction"])
    seed_everything(seed)
    model = SequenceRNN(features.shape[-1], 1, hidden=hidden, rnn_type=rnn_type).to(device)
    x, y = features.float().to(device), targets.to(device)  # networks are trained in single precision
    return train_until_tolerance(
        model, x[tr], y[tr], x[te], y[te],
        max_iters=train_cfg["max_iters"], batch_size=train_cfg["batch_size"], lr=train_cfg["lr"],
        error_tol=train_cfg["error_tol"], stop_criterion=train_cfg.get("stop_criterion", "batch"),
        seed=seed, log=log, log_every=train_cfg.get("log_every", 5000),
    )


def run_sig_olr(features: Tensor, targets: Tensor, train_fraction: float) -> Dict[str, Any]:
    tr, te = _split(len(features), train_fraction)
    x, y = features.double().flatten(1), targets.double()
    start = time.perf_counter()
    model = SigOLR().fit(x[tr], y[tr])
    fit_time = time.perf_counter() - start
    return {
        "train_time_s": fit_time,
        "train_mse": torch.mean((model.predict(x[tr]) - y[tr]) ** 2).item(),
        "test_mse": torch.mean((model.predict(x[te]) - y[te]) ** 2).item(),
    }


def _run_key(cfg: Dict[str, Any], method_cfg: Dict[str, Any], regime_name: str) -> str:
    """Fingerprint of everything that determines a run except its seed (used by ``resume``)."""
    train = {k: v for k, v in cfg["train"].items() if k not in ("seeds", "log_every")}
    method = {k: v for k, v in method_cfg.items() if k not in ("seeds", "enabled", "run_high_frequency")}
    return json.dumps(
        {"data": cfg["data"], "regime": cfg["regimes"].get(regime_name, {}), "train": train, "method": method},
        sort_keys=True, default=str,
    )


def _aggregate(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    test = np.array([r["test_mse"] for r in runs])
    total = np.array([r["total_time_s"] for r in runs])
    summary = {
        "n_runs": len(runs),
        "test_mse_mean": float(test.mean()),
        "test_mse_std": float(test.std()),
        "test_mse_min": float(test.min()),
        "train_mse_mean": float(np.mean([r["train_mse"] for r in runs])),
        "total_time_s_mean": float(total.mean()),
    }
    if "steps" in runs[0]:
        summary["steps_mean"] = float(np.mean([r["steps"] for r in runs]))
        summary["reached_tolerance"] = [bool(r["reached_tolerance"]) for r in runs]
    return summary


def run_table2(
    cfg: Dict[str, Any], out_dir: str, device: torch.device, log: Callable[..., None], resume: bool = False
) -> Dict[str, Any]:
    """Run every (regime, method) cell of Table 2 and write ``table2.json`` / ``table2.md``.

    With ``resume=True`` the runs already stored in ``<out_dir>/table2.json`` (same regime,
    method and seed) are reused, so seeds or methods can be added without recomputing.
    """
    os.makedirs(out_dir, exist_ok=True)
    previous: Dict[str, Any] = {}
    previous_cfg: Dict[str, Any] = {}
    if resume and os.path.exists(os.path.join(out_dir, "table2.json")):
        stored_file = load_json(os.path.join(out_dir, "table2.json"))
        previous, previous_cfg = stored_file.get("regimes", {}), stored_file.get("config", {})
    dataset = get_dataset(cfg, log)
    targets = torch.as_tensor(dataset.targets, dtype=torch.float32).unsqueeze(1)
    train_cfg = dict(cfg["train"], train_fraction=cfg["data"]["train_fraction"])
    tr, te = _split(len(targets), train_cfg["train_fraction"])
    results: Dict[str, Any] = {
        "config": cfg,
        "data": {
            "n_samples": int(len(targets)),
            "n_train": int(tr.stop),
            "n_test": int(len(targets) - tr.stop),
            "target_mean": float(dataset.targets.mean()),
            "target_variance_test": float(dataset.targets[te].var()),
            "interpretation": dataset.interpretation,
        },
        "regimes": {},
    }
    regimes = build_regimes(dataset, cfg)
    for regime_name, regime in regimes.items():
        log(f"=== regime: {regime_name} ({regime.n_points - 1} steps) ===")
        results["regimes"][regime_name] = {}
        for method_name, mcfg in cfg["methods"].items():
            if not mcfg.get("enabled", True):
                continue
            kind = mcfg["type"]
            entry: Dict[str, Any] = {"type": kind}
            if kind == "rnn":
                if regime_name == "high_frequency" and not mcfg.get("run_high_frequency", False):
                    entry["skipped"] = "not run on the 50k-step stream (reported as '-' in the paper)"
                    results["regimes"][regime_name][method_name] = entry
                    log(f"  {method_name}: skipped on the high-frequency stream")
                    continue
                feats = torch.as_tensor(regime.paths, dtype=torch.float32).unsqueeze(-1)  # raw W, (S, n, 1)
                feature_time = 0.0
                entry["feature_dim"] = f"({feats.shape[1] - 1}, 1)"
                seeds = mcfg.get("seeds", train_cfg["seeds"])
            else:
                depth = mcfg["depth"]
                n_segments = 1 if kind == "sig_olr" else mcfg["n_segments"]
                feats, feature_time = signature_features(
                    regime, "logsig" if kind == "logsig_rnn" else "sig", depth, n_segments, device
                )
                dim = logsig_dim(2, depth) if kind == "logsig_rnn" else sig_dim(2, depth)
                assert feats.shape[1:] == (n_segments, dim)
                entry["feature_dim"] = str(dim) if kind == "sig_olr" else f"({n_segments}, {dim})"
                entry["feature_time_s"] = feature_time
                seeds = [0] if kind == "sig_olr" else mcfg.get("seeds", train_cfg["seeds"])
            runs = []
            # resume: reuse stored runs made with the same settings (the closed-form Sig-OLR
            # is always recomputed, it costs nothing)
            stored_method_cfg = previous_cfg.get("methods", {}).get(method_name)
            reusable = (
                kind != "sig_olr"
                and stored_method_cfg is not None
                and _run_key(previous_cfg, stored_method_cfg, regime_name) == _run_key(cfg, mcfg, regime_name)
            )
            stored = previous.get(regime_name, {}).get(method_name, {})
            done = {r["seed"]: r for r in stored.get("runs", [])} if reusable else {}
            for seed in seeds:
                if seed in done:
                    runs.append(done[seed])
                    log(f"  {method_name}, seed {seed}: reused (test MSE {done[seed]['test_mse'] * 1e6:.2f}e-6)")
                    continue
                if kind == "sig_olr":
                    run = run_sig_olr(feats, targets, train_cfg["train_fraction"])
                else:
                    log(f"  {method_name} (features {entry['feature_dim']}), seed {seed}")
                    run = run_rnn(
                        feats, targets, train_cfg, mcfg.get("hidden", 64), mcfg.get("rnn_type", "lstm"),
                        seed, device, log,
                    )
                    if not cfg.get("keep_loss_curves", True):
                        run.pop("loss_curve", None)
                run["seed"] = seed
                run["total_time_s"] = run["train_time_s"] + feature_time
                runs.append(run)
                steps = f", {run['steps']} steps, tol reached: {run['reached_tolerance']}" if "steps" in run else ""
                log(
                    f"  {method_name}: test MSE {run['test_mse'] * 1e6:.2f}e-6, train MSE {run['train_mse'] * 1e6:.2f}e-6, "
                    f"time {run['total_time_s']:.1f}s{steps}"
                )
            entry["runs"] = runs
            entry.update(_aggregate(runs))
            results["regimes"][regime_name][method_name] = entry
            save_json(results, os.path.join(out_dir, "table2.json"))
    with open(os.path.join(out_dir, "table2.md"), "w", encoding="utf-8") as handle:
        handle.write(format_table2(results))
    log("\n" + format_table2(results))
    return results


def format_table2(results: Dict[str, Any]) -> str:
    """Markdown rendering of Table 2 with the paper's numbers next to ours."""
    lines = [
        "| Data | Method | Fea. dim | Test error (x1e-6), ours: mean +- std [min] | Train error (x1e-6), ours | "
        "Error (x1e-6), paper | Steps, ours | Time (s), ours | Time (s), paper |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for regime_name, methods in results["regimes"].items():
        for method_name, entry in methods.items():
            ref = paper.TABLE2.get(regime_name, {}).get(method_name, (None, None, None))
            ref_err = "-" if ref[1] is None else f"{ref[1]:.2f}"
            ref_time = "-" if ref[2] is None else f"{ref[2]}"
            if "skipped" in entry:
                ours_err, ours_train, ours_time, steps, dim = "-", "-", "-", "-", ref[0] or "-"
            else:
                ours_err = f"{entry['test_mse_mean'] * 1e6:.2f} +- {entry['test_mse_std'] * 1e6:.2f} [{entry['test_mse_min'] * 1e6:.2f}]"
                ours_train = f"{entry['train_mse_mean'] * 1e6:.2f}"
                ours_time = f"{entry['total_time_s_mean']:.1f}"
                steps = f"{entry['steps_mean']:.0f}" if "steps_mean" in entry else "closed form"
                dim = entry["feature_dim"]
            lines.append(
                f"| {paper.TABLE2_REGIME_NAMES.get(regime_name, regime_name)} | "
                f"{paper.TABLE2_METHOD_NAMES.get(method_name, method_name)} | {dim} | {ours_err} | {ours_train} | "
                f"{ref_err} | {steps} | {ours_time} | {ref_time} |"
            )
    var = results["data"]["target_variance_test"]
    lines.append("")
    lines.append(
        f"Test error = MSE on the {results['data']['n_test']} held-out samples; train error = MSE on the "
        f"{results['data']['n_train']} training samples when training stopped.  "
        f"Variance of Y_T on the test set: {var:.3e}."
    )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# sensitivity study (not in the paper): accuracy as a function of (M, N)
# --------------------------------------------------------------------------------------
def run_grid(cfg: Dict[str, Any], out_dir: str, device: torch.device, log: Callable[..., None]) -> Dict[str, Any]:
    """Logsig-RNN test error for several degrees ``M`` and numbers of segments ``N``."""
    os.makedirs(out_dir, exist_ok=True)
    dataset = get_dataset(cfg, log)
    targets = torch.as_tensor(dataset.targets, dtype=torch.float32).unsqueeze(1)
    train_cfg = dict(cfg["train"], train_fraction=cfg["data"]["train_fraction"])
    grid_cfg = cfg["grid"]
    regime = build_regimes(dataset, cfg)[grid_cfg.get("regime", "downsampling")]
    results: Dict[str, Any] = {"regime": regime.name, "cells": []}
    for n_segments in grid_cfg["n_segments"]:
        for depth in grid_cfg["depths"]:
            feats, feature_time = signature_features(regime, "logsig", depth, n_segments, device)
            run = run_rnn(feats, targets, train_cfg, grid_cfg.get("hidden", 64), "lstm", grid_cfg.get("seed", 0), device, log)
            run.pop("loss_curve", None)
            run.update(n_segments=n_segments, depth=depth, feature_dim=feats.shape[-1], feature_time_s=feature_time)
            results["cells"].append(run)
            log(f"  N={n_segments:3d} M={depth}: test MSE {run['test_mse'] * 1e6:8.2f}e-6 ({run['steps']} steps)")
            save_json(results, os.path.join(out_dir, "sde_grid.json"))
    depths = grid_cfg["depths"]
    lines = ["| N \\ M | " + " | ".join(str(m) for m in depths) + " |", "|---|" + "---|" * len(depths)]
    for n_segments in grid_cfg["n_segments"]:
        row = [c for c in results["cells"] if c["n_segments"] == n_segments]
        lines.append(f"| {n_segments} | " + " | ".join(f"{c['test_mse'] * 1e6:.2f}" for c in row) + " |")
    table = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "sde_grid.md"), "w", encoding="utf-8") as handle:
        handle.write(table)
    log("\nLogsig-RNN test error (x1e-6) vs number of segments N and degree M:\n" + table)
    return results
