"""Sections 5.2 / 5.3 -- skeleton-based action and gesture recognition (Tables 3, 4, 5, 7).

* Table 3 (NTU RGB+D 120): ``LSTM (baseline)``, ``PT + LSTM`` and ``PT + Logsig + LSTM`` on
  the X-Subject and X-Setup protocols.
* Table 4 (Chalearn 2013): ``RNN_0`` and ``PT-Logsig-RNN``, with / without data augmentation.
* Table 5 (Chalearn 2013): robustness to missing data -- a ratio ``r`` of the frames of every
  validation sample is set to all-zeros and the *trained* models (``M = 2, 3, 4`` and
  ``RNN_0``) are evaluated on the modified data.
* Table 7: architecture of the action recognition model.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..data.augment import ConcatAugmentation
from ..data.skeleton import zero_frames
from ..engine.classification import evaluate_classifier, train_classifier
from ..models import build_skeleton_model, count_parameters
from ..utils.config import deep_update, load_config, save_config
from ..utils.misc import load_json, save_json, seed_everything
from . import paper

DATASET_SHAPES = {  # (n_frames, n_joints, in_channels, n_classes)
    "chalearn2013": (39, 20, 3, 20),
    "ntu120": (72, 25, 6, 120),
}


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def make_synthetic_skeleton(
    n_train: int = 512, n_test: int = 256, n_frames: int = 39, n_joints: int = 20, in_channels: int = 3,
    n_classes: int = 20, noise: float = 0.05, seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Toy class-dependent skeleton motions, only meant to exercise the pipeline end to end
    (unit tests, smoke runs).  It is *not* a substitute for the data sets of the paper."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_frames)[:, None, None]
    freq = rng.uniform(0.5, 3.0, size=(n_classes, 1, n_joints, in_channels))
    phase = rng.uniform(0.0, 2 * np.pi, size=(n_classes, 1, n_joints, in_channels))
    amp = rng.uniform(0.2, 1.0, size=(n_classes, 1, n_joints, in_channels))

    def sample(n: int) -> Tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, n_classes, size=n)
        speed = rng.uniform(0.8, 1.2, size=(n, 1, 1, 1))
        x = amp[y] * np.sin(2 * np.pi * freq[y] * speed * t[None] + phase[y])
        x += noise * rng.standard_normal(x.shape)
        return x.astype(np.float32), y.astype(np.int64)

    x_train, y_train = sample(n_train)
    x_test, y_test = sample(n_test)
    return x_train, y_train, x_test, y_test


def load_skeleton_data(dcfg: Dict[str, Any], log: Callable[..., None]):
    """Return ``train, test`` tensor dictionaries and ``(n_frames, n_joints, channels, n_classes)``."""
    name = dcfg["name"]
    if name == "chalearn2013":
        from ..data.chalearn2013 import load_chalearn2013

        arrays = load_chalearn2013(dcfg["path"])
        n_classes = 20
    elif name == "ntu120":
        from ..data.ntu120 import load_ntu120

        arrays = load_ntu120(dcfg["path"], dcfg["protocol"])
        n_classes = 120
    elif name == "synthetic":
        arrays = make_synthetic_skeleton(**dcfg.get("args", {}))
        n_classes = int(dcfg.get("args", {}).get("n_classes", 20))
    else:
        raise ValueError(f"unknown dataset {name!r}")
    x_train, y_train, x_test, y_test = arrays
    train = {"x": torch.from_numpy(np.ascontiguousarray(x_train)).float(), "y": torch.from_numpy(np.asarray(y_train)).long()}
    test = {"x": torch.from_numpy(np.ascontiguousarray(x_test)).float(), "y": torch.from_numpy(np.asarray(y_test)).long()}
    shape = tuple(train["x"].shape[1:]) + (n_classes,)
    log(f"dataset {name}: train {tuple(train['x'].shape)}, test {tuple(test['x'].shape)}, {n_classes} classes")
    return train, test, shape


# --------------------------------------------------------------------------------------
# single runs
# --------------------------------------------------------------------------------------
def _run_dir(cfg: Dict[str, Any], seed: int) -> str:
    parts = {k: cfg.get(k) for k in ("dataset", "model", "train", "eval")}
    # the list of seeds and the logging settings do not change what a single run computes
    parts["train"] = {k: v for k, v in (cfg.get("train") or {}).items() if k not in ("seeds", "log_every")}
    key = json.dumps(parts, sort_keys=True, default=str)
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    name = cfg["dataset"]["name"] + ("_" + cfg["dataset"]["protocol"] if "protocol" in cfg["dataset"] else "")
    return os.path.join(cfg.get("runs_dir", "outputs/runs"), name, f"{cfg['model']['name']}_{digest}", f"seed{seed}")


def run_single(
    cfg: Dict[str, Any], seed: int, device: torch.device, log: Callable[..., None],
    data=None, force: bool = False,
) -> Dict[str, Any]:
    """Train one model with one seed (or load the cached result) and evaluate it, including
    the missing-frames robustness test."""
    run_dir = _run_dir(cfg, seed)
    metrics_file = os.path.join(run_dir, "metrics.json")
    if os.path.exists(metrics_file) and not force:
        log(f"  cached result found in {run_dir}")
        return load_json(metrics_file)
    train, test, shape = data if data is not None else load_skeleton_data(cfg["dataset"], log)
    n_frames, n_joints, in_channels, n_classes = shape
    seed_everything(seed)
    model = build_skeleton_model(cfg["model"], n_frames, n_joints, in_channels, n_classes).to(device)
    tcfg = cfg["train"]
    if tcfg.get("data_on_device", "auto") in (True, "auto") and train["x"].numel() * 4 < 1.5e9:
        train = {k: v.to(device) for k, v in train.items()}
        test = {k: v.to(device) for k, v in test.items()}
    augment = ConcatAugmentation(seed=seed) if tcfg.get("augment", False) else None
    log(f"  training {cfg['model']['name']} ({count_parameters(model):,} parameters), seed {seed}, "
        f"augmentation: {bool(augment)}")
    fit = train_classifier(
        model, train, test, epochs=tcfg["epochs"], batch_size=tcfg["batch_size"], lr=tcfg["lr"], device=device,
        augment=augment, lr_plateau=tcfg.get("lr_plateau"), early_stopping_patience=tcfg.get("early_stopping_patience"),
        eval_every=tcfg.get("eval_every", 10), seed=seed, checkpoint_dir=run_dir, log=log,
        log_every=tcfg.get("log_every", 10), eval_batch_size=tcfg.get("eval_batch_size", 512),
    )
    ecfg = cfg.get("eval", {})
    missing: Dict[str, float] = {}
    for rate in ecfg.get("missing_rates", []):
        if rate == 0:
            missing[str(rate)] = fit["test_acc"]
            continue
        accs = []
        for rep in range(ecfg.get("missing_repeats", 5)):
            generator = torch.Generator().manual_seed(10_000 * rep + int(rate * 1000))
            accs.append(evaluate_classifier(
                model, test, tcfg.get("eval_batch_size", 512), device,
                transform=lambda x, g=generator, r=rate: zero_frames(x, r, g),
            )["accuracy"])
        missing[str(rate)] = float(np.mean(accs))
    metrics = {k: v for k, v in fit.items() if k != "history"}
    metrics.update(seed=seed, n_parameters=count_parameters(model), missing_frames=missing)
    os.makedirs(run_dir, exist_ok=True)
    save_json(metrics, metrics_file)
    save_json(fit["history"], os.path.join(run_dir, "history.json"))
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    log(f"  -> test accuracy {metrics['test_acc'] * 100:.2f}% after {metrics['epochs_run']} epochs "
        f"({metrics['train_time_s'] / 60:.1f} min); missing frames: "
        + ", ".join(f"{float(k):.0%}: {v * 100:.2f}" for k, v in missing.items()))
    return metrics


def run_config(cfg: Dict[str, Any], device: torch.device, log: Callable[..., None], force: bool = False) -> Dict[str, Any]:
    """Run all seeds of one configuration and aggregate."""
    seeds = cfg["train"].get("seeds", [0])
    data = None
    runs = []
    for seed in seeds:
        cached = os.path.exists(os.path.join(_run_dir(cfg, seed), "metrics.json")) and not force
        if data is None and not cached:
            data = load_skeleton_data(cfg["dataset"], log)
        runs.append(run_single(cfg, seed, device, log, data=data, force=force))
    accs = np.array([r["test_acc"] for r in runs])
    summary = {"runs": runs, "test_acc_mean": float(accs.mean()), "test_acc_std": float(accs.std()), "n_runs": len(runs)}
    rates = runs[0]["missing_frames"].keys()
    summary["missing_frames_mean"] = {r: float(np.mean([run["missing_frames"][r] for run in runs])) for r in rates}
    return summary


# --------------------------------------------------------------------------------------
# suites (tables)
# --------------------------------------------------------------------------------------
def _suite_configs(suite_cfg: Dict[str, Any], suite_file_dir: str) -> Dict[str, Dict[str, Any]]:
    """Resolve the variants of a suite file: ``name -> full configuration``.

    A variant set to null is skipped, so that one can be left out from the command line
    (``--set suite.M4=null``).
    """
    configs = {}
    for name, variant in suite_cfg["suite"].items():
        if variant is None:
            continue
        cfg = load_config(os.path.join(suite_file_dir, variant["config"]), variant.get("overrides", []))
        cfg = deep_update(cfg, suite_cfg.get("common", {}))
        configs[name] = cfg
    return configs


def _acc(summary: Dict[str, Any]) -> str:
    text = f"{summary['test_acc_mean'] * 100:.2f}"
    if summary["n_runs"] > 1:
        text += f" +- {summary['test_acc_std'] * 100:.2f}"
    return text


def run_table4(cfg: Dict[str, Any], out_dir: str, device: torch.device, log: Callable[..., None]) -> Dict[str, Any]:
    """Chalearn 2013: RNN_0 / PT-Logsig-RNN, each with and without data augmentation."""
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for name, variant in _suite_configs(cfg, cfg["_dir"]).items():
        log(f"=== Table 4: {name} ===")
        results[name] = run_config(variant, device, log)
        save_json(results, os.path.join(out_dir, "table4.json"))
    lines = ["| Methods | Accuracy (%), ours | Accuracy (%), paper | Data aug. |", "|---|---|---|---|"]
    for name, (acc, aug) in paper.TABLE4_CITED.items():
        lines.append(f"| {name} (cited) | - | {acc:.2f} | {aug} |")
    for name, summary in results.items():
        ref = paper.TABLE4.get(name)
        lines.append(f"| {paper.TABLE4_NAMES.get(name, name)} | {_acc(summary)} | "
                     f"{'-' if ref is None else f'{ref:.2f}'} | {'yes' if name.endswith('_aug') else 'no'} |")
    table = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "table4.md"), "w", encoding="utf-8") as handle:
        handle.write(table)
    log("\n" + table)
    return results


def run_table5(cfg: Dict[str, Any], out_dir: str, device: torch.device, log: Callable[..., None]) -> Dict[str, Any]:
    """Chalearn 2013: accuracy with a ratio ``r`` of frames set to zero, ``M = 2, 3, 4`` vs RNN_0."""
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for name, variant in _suite_configs(cfg, cfg["_dir"]).items():
        log(f"=== Table 5: {name} ===")
        results[name] = run_config(variant, device, log)
        save_json(results, os.path.join(out_dir, "table5.json"))
    names = list(results)
    rates = list(next(iter(results.values()))["missing_frames_mean"].keys())
    lines = ["| r | " + " | ".join(n if n == "rnn0" else n.replace("M", "M = ") for n in names) + " |",
             "|---|" + "---|" * len(names)]
    for rate in rates:
        cells = []
        for name in names:
            ref = paper.TABLE5.get(float(rate), {}).get(name)
            cells.append(f"{results[name]['missing_frames_mean'][rate] * 100:.2f}" + (f" [{ref:.2f}]" if ref is not None else ""))
        lines.append(f"| {float(rate):.0%} | " + " | ".join(cells) + " |")
    table = "Accuracy (%) of the trained models, paper values in brackets.\n\n" + "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "table5.md"), "w", encoding="utf-8") as handle:
        handle.write(table)
    log("\n" + table)
    return results


def run_table3(cfg: Dict[str, Any], out_dir: str, device: torch.device, log: Callable[..., None]) -> Dict[str, Any]:
    """NTU RGB+D 120: LSTM / PT + LSTM / PT + Logsig + LSTM on X-Subject and X-Setup."""
    os.makedirs(out_dir, exist_ok=True)
    results: Dict[str, Dict[str, Any]] = {}
    for name, variant in _suite_configs(cfg, cfg["_dir"]).items():
        results[name] = {}
        for protocol in cfg.get("protocols", ["xsub", "xset"]):
            log(f"=== Table 3: {name} / {protocol} ===")
            run_cfg = deep_update(variant, {"dataset": {"protocol": protocol}})
            results[name][protocol] = run_config(run_cfg, device, log)
            save_json(results, os.path.join(out_dir, "table3.json"))
    lines = ["| Methods | X-Subject (%), ours | paper | X-Setup (%), ours | paper |", "|---|---|---|---|---|"]
    for name, (xsub, xset) in paper.TABLE3_CITED.items():
        lines.append(f"| {name} (cited) | - | {xsub:.1f} | - | {xset:.1f} |")
    for name, by_protocol in results.items():
        ref = paper.TABLE3.get(name, (None, None))
        cells = []
        for protocol, value in zip(("xsub", "xset"), ref):
            ours = _acc(by_protocol[protocol]) if protocol in by_protocol else "-"
            cells += [ours, "-" if value is None else f"{value:.1f}"]
        lines.append(f"| {paper.TABLE3_NAMES.get(name, name)} | " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "table3.md"), "w", encoding="utf-8") as handle:
        handle.write(table)
    log("\n" + table)
    return results


def print_architecture(cfg: Dict[str, Any], log: Callable[..., None]) -> List[Tuple[str, Tuple[int, ...]]]:
    """Print the per-layer output shapes of a model configuration (cf. Table 7)."""
    name = cfg["dataset"]["name"]
    shape = cfg["dataset"].get("shape") or DATASET_SHAPES[name]
    model = build_skeleton_model(cfg["model"], *shape)
    shapes = model.layer_shapes() if hasattr(model, "layer_shapes") else []
    reference = dict(enumerate(paper.TABLE7)) if name == "ntu120" and cfg["model"]["name"] == "pt_logsig_rnn" else {}
    log(f"{cfg['model']['name']} on {name}: {count_parameters(model):,} trainable parameters")
    log(f"{'Layer':<22}{'Output shape':<18}{'Table 7 of the paper' if reference else ''}")
    for i, (layer, out_shape) in enumerate(shapes):
        ref = reference.get(i)
        mark = "" if ref is None else f"{ref[1]}  {'OK' if tuple(ref[1]) == tuple(out_shape) and ref[0] == layer else 'MISMATCH'}"
        log(f"{layer:<22}{str(out_shape):<18}{mark}")
    return shapes
