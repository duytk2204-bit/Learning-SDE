"""Synthetic data of Section 5.1 (Example 5.1).

The solution ``Y_T`` of

    dY_t = (-pi Y_t + sin(pi t)) dX_t^(1) + Y_t dX_t^(2),   Y_0 = 0,     (Eq. (18))

with ``X_t = (t, W_t)``, ``W`` a one-dimensional Brownian motion and the integral understood
in the Stratonovich sense, is simulated with Milstein's method with time step ``T / 50000``
for ``T = 10``.  An input path is the discretised Brownian motion on ``D_50001``.

Three kinds of inputs are used in Table 2:

* high frequency: the full 50k-step path;
* down-sampling: the path down-sampled to 1k time steps;
* missing data: 5% of the points of the 1k-step path are thrown away at random.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

INTERPRETATIONS = ("stratonovich", "ito")


@dataclass
class SDEDataset:
    """``times``: ``(n + 1,)``; ``paths``: ``(S, n + 1)`` Brownian paths; ``targets``: ``(S,)`` = Y_T."""

    times: np.ndarray
    paths: np.ndarray
    targets: np.ndarray
    interpretation: str = "stratonovich"

    @property
    def horizon(self) -> float:
        return float(self.times[-1])


def simulate_sde(
    n_samples: int = 2000,
    n_steps: int = 50000,
    horizon: float = 10.0,
    seed: int = 0,
    interpretation: str = "stratonovich",
    chunk: int = 1000,
) -> SDEDataset:
    """Milstein simulation of Example 5.1 driven by ``n_samples`` independent Brownian paths.

    For ``dY = a(t, Y) dt + b(Y) o dW`` (Stratonovich) the Milstein step is
    ``Y + a dt + b dW + 1/2 b b' dW^2``; here ``a = -pi Y + sin(pi t)``, ``b = Y``, ``b' = 1``.
    ``interpretation="ito"`` instead uses ``Y + a dt + b dW + 1/2 b b' (dW^2 - dt)``, i.e. the
    scheme of the authors' released ``SDEdataSimulation.py`` (the paper states Stratonovich).
    """
    if interpretation not in INTERPRETATIONS:
        raise ValueError(f"interpretation must be one of {INTERPRETATIONS}")
    rng = np.random.default_rng(seed)
    dt = horizon / n_steps
    sqrt_dt = np.sqrt(dt)
    ito_correction = dt if interpretation == "ito" else 0.0
    paths = np.empty((n_samples, n_steps + 1), dtype=np.float64)
    paths[:, 0] = 0.0
    y = np.zeros(n_samples, dtype=np.float64)
    buffer = np.empty((n_samples, chunk), dtype=np.float64)
    for start in range(0, n_steps, chunk):
        m = min(chunk, n_steps - start)
        for j in range(m):
            dw = rng.standard_normal(n_samples) * sqrt_dt
            t = (start + j) * dt
            y = y + (-np.pi * y + np.sin(np.pi * t)) * dt + y * dw + 0.5 * y * (dw * dw - ito_correction)
            buffer[:, j] = dw
        paths[:, start + 1 : start + m + 1] = paths[:, start : start + 1] + np.cumsum(buffer[:, :m], axis=1)
    times = np.linspace(0.0, horizon, n_steps + 1)
    return SDEDataset(times=times, paths=paths, targets=y, interpretation=interpretation)


def closed_form_solution(times: np.ndarray, paths: np.ndarray, interpretation: str = "stratonovich") -> np.ndarray:
    """Quadrature of the explicit solution of the linear SDE (used to validate the simulator).

    Stratonovich:  ``Y_T = int_0^T exp(-pi (T - s) + W_T - W_s) sin(pi s) ds``;
    Ito:           ``Y_T = int_0^T exp(-(pi + 1/2)(T - s) + W_T - W_s) sin(pi s) ds``.
    """
    rate = np.pi + (0.5 if interpretation == "ito" else 0.0)
    horizon = times[-1]
    integrand = np.exp(-rate * (horizon - times)[None, :] + paths[:, -1:] - paths) * np.sin(np.pi * times)[None, :]
    return np.trapezoid(integrand, times, axis=1) if hasattr(np, "trapezoid") else np.trapz(integrand, times, axis=1)


def save_sde_dataset(dataset: SDEDataset, path: str) -> None:
    np.savez(path, times=dataset.times, paths=dataset.paths, targets=dataset.targets, interpretation=dataset.interpretation)


def load_sde_dataset(path: str) -> SDEDataset:
    with np.load(path) as data:
        return SDEDataset(data["times"], data["paths"], data["targets"], str(data["interpretation"]))


# --------------------------------------------------------------------------------------
# the three input regimes of Table 2
# --------------------------------------------------------------------------------------
def downsample(times: np.ndarray, paths: np.ndarray, n_steps: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """Keep every ``k``-th point so that the path has ``n_steps`` steps (1k in the paper)."""
    total = paths.shape[1] - 1
    if total % n_steps != 0:
        raise ValueError(f"cannot down-sample {total} steps to {n_steps} steps evenly")
    stride = total // n_steps
    return times[::stride], paths[:, ::stride]


def drop_points(
    times: np.ndarray, paths: np.ndarray, drop_rate: float = 0.05, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly throw away ``drop_rate`` of the points of every path (missing data).

    The first and last points are always kept, so every path still spans ``[0, T]``.
    Returns per-sample observation times ``(S, n_keep)`` and values ``(S, n_keep)``.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_points = paths.shape
    n_drop = int(drop_rate * n_points)
    n_keep = n_points - n_drop
    kept_times = np.empty((n_samples, n_keep), dtype=times.dtype)
    kept_values = np.empty((n_samples, n_keep), dtype=paths.dtype)
    for i in range(n_samples):
        dropped = rng.choice(np.arange(1, n_points - 1), size=n_drop, replace=False)
        keep = np.ones(n_points, dtype=bool)
        keep[dropped] = False
        kept_times[i] = times[keep]
        kept_values[i] = paths[i, keep]
    return kept_times, kept_values


def time_augment(times: np.ndarray, paths: np.ndarray) -> np.ndarray:
    """Build ``X_t = (t, W_t)``: ``(S, n) -> (S, n, 2)`` (``times`` may be shared or per-sample)."""
    t = np.broadcast_to(times, paths.shape)
    return np.stack([t, paths], axis=-1)
