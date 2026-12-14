"""Data of the seminar experiments.

The main data set ``D_main`` follows Section 5.1 of the paper except for the horizon: 2000
Brownian paths, the solution of Eq. (18) simulated with Milstein's method with step
``T / 50000``, the inputs down-sampled to the 1k grid (1001 points) and the first 80% of the
samples used for training.  The horizon is ``T = 1``: at ``T = 10`` the solution forgets
everything but the last ``~1/pi`` time units of the path, and ``N = 4`` segments of length
2.5 cannot represent that (see the Table 2 analysis of the reproduction).

The labels are computed with both conventions on the same Brownian paths:

* ``"strat"``: the Stratonovich equation of the paper (Milstein ``+ 1/2 Y dW^2``);
* ``"ito"``: the scheme of the authors' released code (Milstein ``+ 1/2 Y (dW^2 - dt)``).

:func:`simulate_dual` reproduces ``logsig_rnn.data.sde.simulate_sde`` exactly (same random
stream, same arithmetic) while computing both labels at once and keeping only every
``keep_every``-th point of the path, which makes samples of tens of thousands of paths
possible (``tests/test_seminar.py`` checks the equality with the reproduction's simulator).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

MAIN_SEED = 2019          # seed of the Table 2 runs of the reproduction (configs/sde/table2.yaml)
N_SAMPLES = 2000
N_FINE_STEPS = 50000      # Milstein step T / 50000 (paper)
GRID_STEPS = 1000         # the "1k" grid of Table 2
TRAIN_FRACTION = 0.8


@dataclass
class GridData:
    """Paths on a regular grid with their labels.

    ``times``: ``(n + 1,)``; ``paths``: ``(S, n + 1)`` values of ``W``; ``y``: labels by
    convention (``"strat"`` / ``"ito"``), each ``(S,)``; the first ``n_train`` samples are the
    training set.
    """

    times: np.ndarray
    paths: np.ndarray
    y: Dict[str, np.ndarray]
    n_train: int
    horizon: float
    seed: int
    meta: Dict[str, float] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return self.paths.shape[0]

    @property
    def n_steps(self) -> int:
        return self.paths.shape[1] - 1

    @property
    def dt(self) -> float:
        return float(self.times[1] - self.times[0])

    def split(self) -> Tuple[slice, slice]:
        return slice(0, self.n_train), slice(self.n_train, self.n_samples)


def simulate_dual(
    n_samples: int,
    horizon: float,
    seed: int,
    n_steps: int = N_FINE_STEPS,
    keep_every: int = N_FINE_STEPS // GRID_STEPS,
    chunk: int = 1000,
    full_path: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Milstein simulation of Eq. (18) with both label conventions on the same paths.

    Returns ``times``, ``paths`` (every ``keep_every``-th point, or every point if
    ``full_path``), ``y_strat`` and ``y_ito``.  With ``keep_every = 1`` / ``full_path`` and the
    same seed, ``paths`` and ``y_strat`` (``y_ito``) equal those of
    ``simulate_sde(..., interpretation="stratonovich")`` (``"ito"``) bit for bit.
    """
    if n_steps % keep_every != 0:
        raise ValueError("n_steps must be a multiple of keep_every")
    if full_path:
        keep_every = 1
    rng = np.random.default_rng(seed)
    dt = horizon / n_steps
    sqrt_dt = np.sqrt(dt)
    n_kept = n_steps // keep_every
    kept = np.empty((n_samples, n_kept + 1), dtype=np.float64)
    kept[:, 0] = 0.0
    y_s = np.zeros(n_samples, dtype=np.float64)
    y_i = np.zeros(n_samples, dtype=np.float64)
    buffer = np.empty((n_samples, chunk), dtype=np.float64)
    last = np.zeros(n_samples, dtype=np.float64)   # W at the start of the current chunk
    for start in range(0, n_steps, chunk):
        m = min(chunk, n_steps - start)
        for j in range(m):
            dw = rng.standard_normal(n_samples) * sqrt_dt
            t = (start + j) * dt
            drift = np.sin(np.pi * t)
            dw2 = dw * dw
            y_s = y_s + (-np.pi * y_s + drift) * dt + y_s * dw + 0.5 * y_s * (dw2 - 0.0)
            y_i = y_i + (-np.pi * y_i + drift) * dt + y_i * dw + 0.5 * y_i * (dw2 - dt)
            buffer[:, j] = dw
        values = last[:, None] + np.cumsum(buffer[:, :m], axis=1)   # W at steps start+1 .. start+m
        steps = np.arange(start + 1, start + m + 1)
        take = steps % keep_every == 0
        kept[:, steps[take] // keep_every] = values[:, take]
        last = values[:, -1].copy()
    times = np.linspace(0.0, horizon, n_kept + 1)
    return times, kept, y_s, y_i


def _cache_path(cache_dir: str, horizon: float, n_samples: int, seed: int) -> str:
    return os.path.join(cache_dir, f"main_T{horizon:g}_S{n_samples}_seed{seed}_grid{GRID_STEPS}.npz")


def main_dataset(
    horizon: float = 1.0,
    n_samples: int = N_SAMPLES,
    seed: int = MAIN_SEED,
    cache_dir: str = os.path.join("data", "seminar"),
) -> GridData:
    """``D_main`` (``horizon = 1``) or its ``T = 10`` counterpart, cached as a small ``.npz``."""
    path = _cache_path(cache_dir, horizon, n_samples, seed)
    if os.path.exists(path):
        with np.load(path) as data:
            times, paths = data["times"], data["paths"]
            y = {"strat": data["y_strat"], "ito": data["y_ito"]}
    else:
        times, paths, y_s, y_i = simulate_dual(n_samples, horizon, seed)
        y = {"strat": y_s, "ito": y_i}
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez(tmp, times=times, paths=paths, y_strat=y_s, y_ito=y_i)
        os.replace(tmp, path)
    n_train = int(round(TRAIN_FRACTION * paths.shape[0]))
    meta = {
        "var_y_strat_test": float(np.var(y["strat"][n_train:])),
        "mean_y2_strat": float(np.mean(y["strat"] ** 2)),
    }
    return GridData(times, paths, y, n_train, float(horizon), int(seed), meta)


def large_sample(
    n_samples: int, horizon: float, seed: int, batch: int = 2000, n_train: Optional[int] = None,
) -> GridData:
    """Many paths on the 1k grid, simulated in independent batches (seeds ``seed * 1000 + b``)."""
    times = None
    parts, ys, yi = [], [], []
    for b, start in enumerate(range(0, n_samples, batch)):
        m = min(batch, n_samples - start)
        times, paths, y_s, y_i = simulate_dual(m, horizon, seed * 1000 + b)
        parts.append(paths)
        ys.append(y_s)
        yi.append(y_i)
    paths = np.concatenate(parts)
    y = {"strat": np.concatenate(ys), "ito": np.concatenate(yi)}
    n_train = int(round(TRAIN_FRACTION * n_samples)) if n_train is None else n_train
    return GridData(times, paths, y, n_train, float(horizon), int(seed))


def label_moments(horizon: float, convention: str, n_quad: int = 200001) -> Dict[str, float]:
    """Exact ``E[Y_T]`` and ``E[Y_T^2]`` of the linear equation (quadrature of the closed form).

    Stratonovich: ``Y_T = int exp(-pi (T - s) + W_T - W_s) sin(pi s) ds``; the authors' Ito scheme
    has ``-pi - 1/2`` in place of ``-pi``.  ``E exp(W_T - W_s) = exp((T - s) / 2)`` and
    ``E exp(W_T - W_s + W_T - W_u) = exp(2 (T - v) + (v - w) / 2)`` with ``v = max(s, u)``,
    ``w = min(s, u)``.
    """
    rate = np.pi + (0.5 if convention == "ito" else 0.0)
    s = np.linspace(0.0, horizon, n_quad)
    f = np.exp(-rate * (horizon - s)) * np.sin(np.pi * s)
    mean = np.trapezoid(f * np.exp(0.5 * (horizon - s)), s)
    # second moment: 2 * int_{w < v} f(v) f(w) exp(2 (T - v) + (v - w) / 2) dw dv
    n2 = 4001
    g = np.linspace(0.0, horizon, n2)
    fg = np.exp(-rate * (horizon - g)) * np.sin(np.pi * g)
    inner = np.zeros(n2)   # inner[v] = int_0^v f(w) exp((v - w) / 2) dw
    for i in range(1, n2):
        w = g[: i + 1]
        inner[i] = np.trapezoid(fg[: i + 1] * np.exp(0.5 * (g[i] - w)), w)
    second = 2.0 * np.trapezoid(fg * np.exp(2.0 * (horizon - g)) * inner, g)
    return {"mean": float(mean), "second_moment": float(second), "variance": float(second - mean ** 2)}
