"""Illustrations of the properties of the (log-)signature: Figures 2, 4, 5 and 6.

They follow the authors' ``pendigit_demo`` notebook and use the UCI pen-digit data:

* Figure 2 -- invariance under time parameterisation (Section 2.3.3): a pen trajectory of
  the digit 2 traversed at three different speeds has one and the same (log-)signature.
* Figure 4 -- a pen trajectory of the digit 9 of length 53 and a version from which at
  most 16 randomly chosen points have been dropped (Appendix A.3).
* Figure 5 -- mean absolute relative error of the signature / log-signature (degree 3) over
  100 such randomly thinned trajectories.
* Figure 6 -- box plots of the signature / log-signature coordinates of the thinned paths.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict

import numpy as np
import torch

from ..signature import logsig_labels, logsignature, sig_labels, signature
from ..utils.misc import save_json
from .pendigits import load_data

REPARAMETERISATIONS = {
    "no reparametrization": lambda t: t,
    r"$\lambda(x) = x^2$": lambda t: t**2,
    r"$\lambda(x) = -x^2 + 2x$": lambda t: -(t**2) + 2 * t,
}


def _sig(path: np.ndarray, depth: int) -> np.ndarray:
    return signature(torch.as_tensor(path), depth).numpy()


def _logsig_hall(path: np.ndarray, depth: int) -> np.ndarray:
    """Log-signature in the Hall basis printed in the paper's figures for ``d = 2, M <= 3``:
    ``1, 2, [1,2], [1,[1,2]], [2,[1,2]]``.  It differs from our Lyndon basis
    (``..., [[1,2],2]``) only by the sign of the last coordinate: ``[2,[1,2]] = -[[1,2],2]``.
    """
    values = logsignature(torch.as_tensor(path), depth).numpy().copy()
    if path.shape[1] == 2 and depth == 3:
        values[4] *= -1.0
    return values


def _hall_labels(depth: int):
    labels = logsig_labels(2, depth)
    if depth == 3:
        labels[4] = "[2,[1,2]]"
    return labels


def reparameterise(path: np.ndarray, warp, n_fine: int = 400) -> np.ndarray:
    """Sample the piecewise linear path ``X`` at a different speed.

    Returns the points ``X_{lambda(s)}`` for ``s`` in the union of a fine uniform grid and
    the pre-images of the knots, i.e. the same trajectory traversed with another time
    parameterisation (the re-parameterised path ``X~_t = X_{lambda(t)}`` of Lemma 2.2).
    """
    knots = np.linspace(0.0, 1.0, len(path))
    fine = np.linspace(0.0, 1.0, n_fine)
    s = np.unique(np.concatenate([warp(fine), knots]))  # lambda is a bijection of [0, 1] here
    return np.stack([np.interp(s, knots, path[:, c]) for c in range(path.shape[1])], axis=1)


def drop_points_path(path: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly drop fewer than ``max_points`` points (the notebook's ``drop_points_path``)."""
    n_drop = int(rng.integers(max_points))
    mask = np.ones(len(path), dtype=bool)
    mask[rng.integers(len(path), size=n_drop)] = False
    return path[mask]


def run_figures(cfg: Dict[str, Any], out_dir: str, log: Callable[..., None]) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    fcfg = cfg.get("figures", {})
    data = load_data(cfg, log)
    paths, labels = data["train_paths"], data["y_train"]
    results: Dict[str, Any] = {}

    # ------------------------------------------------------------------ Figure 2
    idx2 = fcfg.get("figure2_sample", 47)
    path = paths[idx2]
    s2, ls2 = _sig(path, 2), _logsig_hall(path, 2)
    t = np.linspace(0.0, 1.0, len(path))
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    axes[0].plot(path[:, 0], path[:, 1], "--*", color="blue")
    for i, (x, y) in enumerate(path):
        axes[0].annotate(str(i + 1), (x, y), fontsize=6)
    axes[0].set_xlabel("$X^{(1)}$")
    axes[0].set_ylabel("$X^{(2)}$")
    axes[0].set_title(
        "$S_2$ = [" + ", ".join(f"{v:.3f}" for v in s2) + "]\n$lS_2$ = [" + ", ".join(f"{v:.3f}" for v in ls2) + "]",
        fontsize=8,
    )
    invariance = {}
    for ax, (title, warp) in zip(axes[1:], REPARAMETERISATIONS.items()):
        ax.plot(warp(t), path[:, 0], "*-", color="blue", label="$x_t^{(1)}$")
        ax.plot(warp(t), path[:, 1], "*-", color="red", label="$x_t^{(2)}$")
        ax.set_title(title)
        ax.set_xlabel("Time")
        ax.legend(frameon=False)
        warped = reparameterise(path, warp)
        invariance[title] = {
            "n_points": int(len(warped)),
            "max_abs_diff_signature_deg4": float(np.abs(_sig(warped, 4) - _sig(path, 4)).max()),
            "max_abs_diff_logsignature_deg4": float(
                np.abs(logsignature(torch.as_tensor(warped), 4).numpy() - logsignature(torch.as_tensor(path), 4).numpy()).max()
            ),
        }
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure2_reparameterisation.png"), dpi=150)
    plt.close(fig)
    results["figure2"] = {"sample": idx2, "label": int(labels[idx2]), "S2": s2, "lS2": ls2, "invariance": invariance}
    log(f"Figure 2: sample {idx2} (digit {labels[idx2]}), invariance check {invariance}")

    # ------------------------------------------------------------------ Figures 4, 5, 6
    idx9 = fcfg.get("figure4_sample", 10)
    path = paths[idx9]
    rng = np.random.default_rng(fcfg.get("seed", 0))
    max_points, n_draws, depth = fcfg.get("max_dropped_points", 16), fcfg.get("n_draws", 100), 3

    dropped = drop_points_path(path, max_points, rng)
    while len(dropped) == len(path):  # show an example where something was removed
        dropped = drop_points_path(path, max_points, rng)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, p in zip(axes, (path, dropped)):
        ax.plot(p[:, 0], p[:, 1], "-*", color="blue")
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
    axes[1].text(-0.9, -0.6, f"randomly throw\naway {len(path) - len(dropped)} points")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure4_missing_points.png"), dpi=150)
    plt.close(fig)

    sig_ref, logsig_ref = _sig(path, depth), _logsig_hall(path, depth)
    sigs, logsigs = [], []
    for _ in range(n_draws):
        thinned = drop_points_path(path, max_points, rng)
        sigs.append(_sig(thinned, depth))
        logsigs.append(_logsig_hall(thinned, depth))
    sigs, logsigs = np.array(sigs), np.array(logsigs)
    sig_err = np.abs(sigs - sig_ref).mean(axis=0) / np.abs(sig_ref)
    logsig_err = np.abs(logsigs - logsig_ref).mean(axis=0) / np.abs(logsig_ref)
    sig_names, logsig_names = sig_labels(2, depth), _hall_labels(depth)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].bar(["()"] + sig_names, np.concatenate([[0.0], sig_err]))
    axes[0].set_title("Mean Absolute Relative Error of Signature")
    axes[0].tick_params(axis="x", rotation=90)
    axes[1].bar(logsig_names, logsig_err, width=0.3)
    axes[1].set_title("Mean Absolute Relative Error of Log-signature")
    axes[1].tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure5_relative_error.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].boxplot(np.concatenate([np.ones((n_draws, 1)), sigs], axis=1))
    axes[0].set_xticks(range(1, len(sig_names) + 2), ["()"] + sig_names, rotation=90)
    axes[0].set_title("Boxplot of the signature of dropped paths")
    axes[1].boxplot(logsigs)
    axes[1].set_xticks(range(1, len(logsig_names) + 1), logsig_names, rotation=90)
    axes[1].set_title("Boxplot of the log-signature of dropped paths")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure6_boxplots.png"), dpi=150)
    plt.close(fig)

    results["figure4_5_6"] = {
        "sample": idx9, "label": int(labels[idx9]), "length": int(len(path)), "n_draws": n_draws,
        "signature_labels": sig_names, "signature_mean_abs_rel_error": sig_err,
        "logsignature_labels": logsig_names, "logsignature_mean_abs_rel_error": logsig_err,
        "max_signature_error": float(sig_err.max()), "max_logsignature_error": float(logsig_err.max()),
    }
    log(f"Figures 4-6: sample {idx9} (digit {labels[idx9]}, length {len(path)}); "
        f"max mean-abs-relative error: signature {sig_err.max():.4f}, log-signature {logsig_err.max():.4f} "
        "(paper: 'no more than 6%')")
    save_json(results, os.path.join(out_dir, "figures.json"))
    return results
