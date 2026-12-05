"""Fractional Brownian motion: exact simulation and Gaussian conditioning (extension, generality tests).

``B^H`` is the centred Gaussian process with ``B_0 = 0`` and covariance
``R(s, t) = (s^{2H} + t^{2H} - |t - s|^{2H}) / 2``; ``H = 1/2`` is the Brownian motion.  Its increments
on a regular grid (fractional Gaussian noise) are stationary but correlated, positively for
``H > 1/2`` and negatively for ``H < 1/2``, so the process is not Markov: given two observed values,
the path in between still depends on the values outside.

* :func:`fbm_paths` simulates exactly on a regular grid with the circulant embedding of
  Davies and Harte (Wood and Chan), ``O(n log n)`` per path.
* :func:`conditional_fbm` draws paths from the law of ``B^H`` given its values at observed
  grid points by Matheron's rule ``B~ = B' + Sigma_FO Sigma_OO^{-1} (B_O - B'_O)`` with an
  independent copy ``B'``: the conditional covariance does not depend on the observed values.
* :func:`kriging_fill` is the conditional mean ``E[B_M | B_O]`` of the missing grid values (the
  optimal fill in mean square), computed with the precision matrix of the grid values.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import numpy as np


def fgn_autocov(n: int, hurst: float) -> np.ndarray:
    """``gamma(k) = Cov(G_0, G_k)``, ``k = 0..n``, of unit-step fractional Gaussian noise."""
    k = np.arange(n + 1, dtype=np.float64)
    h2 = 2.0 * hurst
    return 0.5 * ((k + 1.0) ** h2 - 2.0 * k ** h2 + np.abs(k - 1.0) ** h2)


@lru_cache(maxsize=8)
def _circulant_sqrt(n: int, hurst: float) -> np.ndarray:
    gamma = fgn_autocov(n, hurst)
    row = np.concatenate([gamma, gamma[-2:0:-1]])           # first row of the 2n x 2n circulant
    lam = np.fft.fft(row).real
    if lam.min() < -1e-8 * lam.max():
        raise ValueError(f"circulant embedding not non-negative for H={hurst}, n={n}")
    return np.sqrt(np.clip(lam, 0.0, None) / row.size)


def fgn(n_samples: int, n: int, hurst: float, rng: np.random.Generator, batch: int = 16) -> np.ndarray:
    """``(n_samples, n)`` unit-step fractional Gaussian noise (exact).  Each complex FFT gives two paths."""
    if abs(hurst - 0.5) < 1e-12:
        return rng.standard_normal((n_samples, n))
    root = _circulant_sqrt(n, float(hurst))
    m = root.size
    out = np.empty((n_samples, n))
    i = 0
    while i < n_samples:
        pairs = min(batch, (n_samples - i + 1) // 2)
        z = rng.standard_normal((pairs, m)) + 1j * rng.standard_normal((pairs, m))
        y = np.fft.fft(root * z, axis=1)[:, :n]
        both = np.concatenate([y.real, y.imag], axis=0)      # real and imaginary parts are independent
        take = min(2 * pairs, n_samples - i)
        out[i:i + take] = both[:take]
        i += take
    return out


def fbm_paths(n_samples: int, n_steps: int, hurst: float, rng: np.random.Generator, horizon: float = 1.0) -> np.ndarray:
    """``(n_samples, n_steps + 1)`` values of ``B^H`` on the regular grid of ``[0, horizon]`` (``B_0 = 0``)."""
    dt = horizon / n_steps
    inc = fgn(n_samples, n_steps, hurst, rng) * dt ** hurst
    return np.concatenate([np.zeros((n_samples, 1)), np.cumsum(inc, axis=1)], axis=1)


def fbm_cov(s: np.ndarray, t: np.ndarray, hurst: float) -> np.ndarray:
    """``R(s, t)`` for broadcastable arrays of times."""
    h2 = 2.0 * hurst
    return 0.5 * (np.abs(s) ** h2 + np.abs(t) ** h2 - np.abs(t - s) ** h2)


# --------------------------------------------------------------------------------------
# conditioning on observed grid values
# --------------------------------------------------------------------------------------
class Conditioner:
    """Matheron sampler of ``B^H`` on a fine grid given values at a subset of coarse points.

    ``fine_t``: ``(n_fine + 1,)`` regular grid; the coarse points are every ``sub_steps``-th fine point.
    Observed sets are given as coarse indices (index 0, where ``B = 0`` is known, is dropped).
    """

    def __init__(self, fine_t: np.ndarray, sub_steps: int, hurst: float):
        self.fine_t = np.asarray(fine_t, dtype=np.float64)
        self.sub = int(sub_steps)
        self.hurst = float(hurst)
        coarse_t = self.fine_t[:: self.sub]
        self.sigma_fc = fbm_cov(self.fine_t[:, None], coarse_t[None, :], self.hurst)      # (n_fine + 1, n_coarse + 1)
        self.sigma_cc = fbm_cov(coarse_t[:, None], coarse_t[None, :], self.hurst)

    def weights(self, coarse_idx: np.ndarray) -> np.ndarray:
        """``Lambda^T = Sigma_OO^{-1} Sigma_OF``: ``(|O|, n_fine + 1)``."""
        o = np.asarray(coarse_idx)
        o = o[o > 0]
        chol = np.linalg.cholesky(self.sigma_cc[np.ix_(o, o)])
        rhs = self.sigma_fc[:, o].T
        return o, np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))

    def sample(self, w: np.ndarray, coarse_idx: np.ndarray, n_inner: int, rng: np.random.Generator,
               weights: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
        """``(B, n_inner, n_fine + 1)`` conditional paths for outer paths ``w`` ``(B, n_fine + 1)`` (same observed set)."""
        o, lam_t = weights if weights is not None else self.weights(coarse_idx)
        b, n1 = w.shape
        fresh = fbm_paths(b * n_inner, n1 - 1, self.hurst, rng, float(self.fine_t[-1])).reshape(b, n_inner, n1)
        fo = o * self.sub
        diff = w[:, None, fo] - fresh[:, :, fo]                                         # (B, n_inner, |O|)
        return fresh + diff @ lam_t

    def sample_masks(self, w: np.ndarray, observed: np.ndarray, n_inner: int, rng: np.random.Generator) -> np.ndarray:
        """As :meth:`sample` with a different observed set per path (``observed``: ``(B, n_coarse + 1)``)."""
        b, n1 = w.shape
        fresh = fbm_paths(b * n_inner, n1 - 1, self.hurst, rng, float(self.fine_t[-1])).reshape(b, n_inner, n1)
        out = np.empty_like(fresh)
        for i in range(b):
            o = np.flatnonzero(observed[i])
            o = o[o > 0]
            chol = np.linalg.cholesky(self.sigma_cc[np.ix_(o, o)])
            fo = o * self.sub
            diff = (w[i, fo][None, :] - fresh[i][:, fo]).T                               # (|O|, n_inner)
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, diff))
            out[i] = fresh[i] + (self.sigma_fc[:, o] @ alpha).T
        return out


@lru_cache(maxsize=4)
def _grid_precision(n_points: int, horizon: float, hurst: float) -> np.ndarray:
    t = np.linspace(0.0, horizon, n_points)[1:]
    sigma = fbm_cov(t[:, None], t[None, :], hurst)
    chol = np.linalg.cholesky(sigma)
    inv_chol = np.linalg.solve(chol, np.eye(len(t)))
    return inv_chol.T @ inv_chol


def kriging_fill(times: np.ndarray, paths: np.ndarray, observed: np.ndarray, hurst: float) -> np.ndarray:
    """``E[B_M | B_O]`` at the missing points of every path (observed points are kept; ``B_0 = 0``).

    With the precision matrix ``Q`` of the grid values ``(B_{t_1}, ..., B_{t_n})``, the conditional
    mean of the missing block is ``-Q_MM^{-1} Q_MO B_O``: one small solve per path (``|M|`` unknowns).
    """
    n_points = paths.shape[1]
    q = _grid_precision(n_points, float(times[-1] - times[0]), float(hurst))
    out = paths.copy()
    for i in range(paths.shape[0]):
        miss = np.flatnonzero(~observed[i, 1:])
        if miss.size == 0:
            continue
        obs = np.flatnonzero(observed[i, 1:])
        rhs = q[np.ix_(miss, obs)] @ paths[i, 1:][obs]
        out[i, 1 + miss] = -np.linalg.solve(q[np.ix_(miss, miss)], rhs)
    return out


def neighbour_kriging(times: np.ndarray, paths: np.ndarray, observed: np.ndarray, hurst: float) -> np.ndarray:
    """``E[B_t | B_0 = 0, B_a, B_b]`` with ``a, b`` the observed neighbours of each missing point.

    Uses only the two neighbours (and the known start), like linear interpolation does: the
    difference with :func:`kriging_fill` measures how much the values further away add.
    """
    n = paths.shape[1]
    t = np.asarray(times, dtype=np.float64)
    out = paths.copy()
    ar = np.arange(n)
    for i in range(paths.shape[0]):
        obs = observed[i]
        if obs.all():
            continue
        prev = np.maximum.accumulate(np.where(obs, ar, 0))
        nxt = np.where(obs, ar, n)
        nxt = np.minimum.accumulate(nxt[::-1])[::-1]
        for j in np.flatnonzero(~obs):
            nodes = [prev[j]] + ([nxt[j]] if nxt[j] < n else [])
            nodes = [k for k in nodes if k > 0]
            if not nodes:
                out[i, j] = 0.0
                continue
            tn = t[nodes]
            s_oo = fbm_cov(tn[:, None], tn[None, :], hurst)
            s_to = fbm_cov(np.full(len(nodes), t[j]), tn, hurst)
            out[i, j] = s_to @ np.linalg.solve(s_oo, paths[i, nodes])
    return out
