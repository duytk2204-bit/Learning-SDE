"""Model inputs computed from a completed path, and geometric distortion measures.

All signature computations call the reproduction's PyTorch implementation
(``logsig_rnn.signature`` / ``logsig_rnn.layers.LogSignatureSequence``) on the
time-augmented path ``X = (t, W)``; the segments are the ``N`` equal index blocks of the
regular grid that share their end points (the Log-Signature Layer of Definition 3.1).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor

from ..layers import LogSignatureSequence
from ..signature import logsignature, signature

Array = np.ndarray


def time_augmented(t_hat: Array, w_hat: Array) -> Array:
    """``(S, n + 1, 1 + d)`` path ``(t, W)``; ``w_hat`` is ``(S, n + 1)`` or ``(S, n + 1, d)``."""
    if w_hat.ndim == 3:
        t = np.broadcast_to(t_hat, w_hat.shape[:2])[..., None]
        return np.concatenate([t, w_hat], axis=-1)
    return np.stack([np.broadcast_to(t_hat, w_hat.shape), w_hat], axis=-1)


def raw_inputs(t_hat: Array, w_hat: Array, steps: int) -> Tensor:
    """``(S, K + 1, 2)`` values ``(t, W)`` at ``K + 1`` equally spaced grid points (uniform thinning)."""
    n = w_hat.shape[1] - 1
    if n % steps == 0:
        idx = np.arange(0, n + 1, n // steps)
    else:
        idx = np.unique(np.round(np.linspace(0, n, steps + 1)).astype(int))
    path = time_augmented(t_hat, w_hat)[:, idx, :]
    return torch.as_tensor(np.ascontiguousarray(path), dtype=torch.float32)


@torch.no_grad()
def sig_sequence(
    t_hat: Array, w_hat: Array, kind: str, depth: int, n_segments: int, device: torch.device, batch: int = 500,
) -> Tensor:
    """``(S, N, dim)`` signature (``kind="sig"``) or log-signature (``"logsig"``) sequence, float64."""
    layer = LogSignatureSequence(depth, n_segments, kind=kind)
    path = time_augmented(t_hat, w_hat)
    out = []
    for i in range(0, len(path), batch):
        x = torch.as_tensor(path[i : i + batch], dtype=torch.float64, device=device)
        out.append(layer(x).cpu())
    return torch.cat(out)


@torch.no_grad()
def global_signature(t_hat: Array, w_hat: Array, depth: int, device: torch.device, batch: int = 500,
                     kind: str = "sig") -> Tensor:
    """``(S, dim)`` signature (or log-signature) of the whole path, float64."""
    path = time_augmented(t_hat, w_hat)
    fn = signature if kind == "sig" else logsignature
    out = []
    for i in range(0, len(path), batch):
        x = torch.as_tensor(path[i : i + batch], dtype=torch.float64, device=device)
        out.append(fn(x, depth).cpu())
    return torch.cat(out)


def segment_bounds(n_points: int, n_segments: int) -> Array:
    return np.round(np.linspace(0, n_points - 1, n_segments + 1)).astype(int)


def levy_areas(t_hat: Array, w_hat: Array, n_segments: int = 1) -> Array:
    """Levy area ``A_12 = 1/2 int (x dy - y dx)`` of ``(t, W)`` on each segment, ``(S, N)``.

    Exact for piecewise linear paths: ``1/2 sum_k (x_k dy_k - y_k dx_k)`` with ``(x, y)``
    measured from the start of the segment.
    """
    t = np.broadcast_to(t_hat, w_hat.shape)
    bounds = segment_bounds(w_hat.shape[1], n_segments)
    areas = np.empty((w_hat.shape[0], n_segments))
    for j in range(n_segments):
        a, b = bounds[j], bounds[j + 1]
        x = t[:, a : b + 1] - t[:, a : a + 1]
        y = w_hat[:, a : b + 1] - w_hat[:, a : a + 1]
        dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
        areas[:, j] = 0.5 * np.sum(x[:, :-1] * dy - y[:, :-1] * dx, axis=1)
    return areas


def distortion(
    times: Array, paths: Array, t_hat: Array, w_hat: Array, observed: Optional[Array] = None, n_segments: int = 4,
) -> Dict[str, float]:
    """How much a completed path differs from the true one.

    * ``rms_error``: RMS of ``e_k = W_hat_k - W_k`` over the missing points (all points if no mask);
    * ``spike_ratio``: median over paths of ``max |dW_hat| / max |dW|``;
    * ``qv_ratio``: median of ``sum (dW_hat)^2 / sum (dW)^2`` (quadratic variation);
    * ``levy_rel_dev``: median of ``||A_hat - A|| / ||A||`` for the ``N`` segment Levy areas;
    * ``rho_a12``: RMS of ``A_hat - A`` over RMS of ``A`` for the Levy area of the whole path.
    """
    e = w_hat - paths
    mask = (~observed) if observed is not None else np.ones_like(paths, dtype=bool)
    rms = float(np.sqrt(np.mean(e[mask] ** 2))) if mask.any() else 0.0
    dw, dw_hat = np.diff(paths, axis=1), np.diff(w_hat, axis=1)
    spike = np.median(np.max(np.abs(dw_hat), axis=1) / np.max(np.abs(dw), axis=1))
    qv = np.median(np.sum(dw_hat ** 2, axis=1) / np.sum(dw ** 2, axis=1))
    a_true = levy_areas(times, paths, n_segments)
    a_hat = levy_areas(t_hat, w_hat, n_segments)
    rel = np.linalg.norm(a_hat - a_true, axis=1) / np.maximum(np.linalg.norm(a_true, axis=1), 1e-300)
    g_true = levy_areas(times, paths, 1)[:, 0]
    g_hat = levy_areas(t_hat, w_hat, 1)[:, 0]
    rho = np.sqrt(np.mean((g_hat - g_true) ** 2)) / np.sqrt(np.mean(g_true ** 2))
    return {"rms_error": rms, "spike_ratio": float(spike), "qv_ratio": float(qv),
            "levy_rel_dev": float(np.median(rel)), "rho_a12": float(rho)}
