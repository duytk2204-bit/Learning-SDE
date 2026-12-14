"""Missingness masks on a regular grid.

A mask is a boolean array ``observed`` of shape ``(S, n + 1)``; ``observed[:, 0]`` is always
``True`` (the start ``W_0 = 0`` is known).  Mechanisms (Rubin's classification plus two
structured ones):

* ``mcar``  -- every point is missing independently with probability ``rate``;
* ``mar``   -- the probability depends on the *last observed* value only:
  ``p_k = rate * 2 Phi(W_last / sqrt(t_last))`` (``E[2 Phi(Z)] = 1``, so the mean rate is ``rate``);
* ``block`` -- gaps of ``block_len`` consecutive grid points placed at random;
* ``mnar``  -- sensor saturation: a point is missing iff ``|W_k| > c``, ``c`` being the
  ``1 - rate`` quantile of ``|W|`` over all interior points of the data set.

``keep_end=True`` keeps the end point ``t = T`` observed (it may be lost otherwise).
"""
from __future__ import annotations

import zlib
from typing import Optional

import numpy as np
from scipy.special import ndtr


def stable_seed(*parts) -> int:
    """A reproducible 31-bit seed from a description of the variant."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def _finish(observed: np.ndarray, keep_end: bool) -> np.ndarray:
    observed[:, 0] = True
    if keep_end:
        observed[:, -1] = True
    return observed


def mcar(n_samples: int, n_points: int, rate: float, rng: np.random.Generator, keep_end: bool = True) -> np.ndarray:
    observed = rng.random((n_samples, n_points)) >= rate
    return _finish(observed, keep_end)


def mar(paths: np.ndarray, times: np.ndarray, rate: float, rng: np.random.Generator, keep_end: bool = True) -> np.ndarray:
    n_samples, n_points = paths.shape
    observed = np.ones((n_samples, n_points), dtype=bool)
    last_w = paths[:, 0].copy()
    last_t = np.full(n_samples, times[0])
    u = rng.random((n_samples, n_points))
    for k in range(1, n_points):
        z = np.where(last_t > 0, last_w / np.sqrt(np.maximum(last_t, 1e-12)), 0.0)
        p = np.clip(rate * 2.0 * ndtr(z), 0.0, 0.98)
        miss = u[:, k] < p
        observed[:, k] = ~miss
        last_w = np.where(miss, last_w, paths[:, k])
        last_t = np.where(miss, last_t, times[k])
    return _finish(observed, keep_end)


def block(n_samples: int, n_points: int, rate: float, block_len: int, rng: np.random.Generator, keep_end: bool = True) -> np.ndarray:
    """Non-overlapping gaps of ``block_len`` interior points, as many as needed for ``rate``."""
    interior = n_points - 2
    n_blocks = int(round(rate * interior / block_len))
    observed = np.ones((n_samples, n_points), dtype=bool)
    if n_blocks == 0:
        return _finish(observed, keep_end)
    # stars and bars: F free interior points are distributed before / between / after the
    # blocks, consecutive blocks being separated by at least one observed point
    free = interior - n_blocks * block_len - (n_blocks - 1)
    if free < 0:
        raise ValueError("too many blocks for this grid")
    for i in range(n_samples):
        offsets = np.sort(rng.choice(free + n_blocks, size=n_blocks, replace=False))
        starts = 1 + (offsets - np.arange(n_blocks)) + np.arange(n_blocks) * (block_len + 1)
        for s in starts:
            observed[i, s : s + block_len] = False
    return _finish(observed, keep_end)


def mnar_saturation(paths: np.ndarray, rate: float, keep_end: bool = True, threshold: Optional[float] = None) -> np.ndarray:
    c = saturation_threshold(paths, rate) if threshold is None else threshold
    return _finish(np.abs(paths) <= c, keep_end)


def saturation_threshold(paths: np.ndarray, rate: float) -> float:
    return float(np.quantile(np.abs(paths[:, 1:-1]), 1.0 - rate))


def make_mask(spec: dict, paths: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Mask of a variant: ``spec = {mech, rate, keep_end, [block_len], [seed]}``."""
    mech = spec["mech"]
    rate = float(spec["rate"])
    keep_end = bool(spec.get("keep_end", True))
    seed = int(spec.get("seed", stable_seed(mech, rate, keep_end, spec.get("block_len", 0))))
    rng = np.random.default_rng(seed)
    n_samples, n_points = paths.shape
    if mech == "mcar":
        return mcar(n_samples, n_points, rate, rng, keep_end)
    if mech == "mar":
        return mar(paths, times, rate, rng, keep_end)
    if mech == "block":
        return block(n_samples, n_points, rate, int(spec.get("block_len", 20)), rng, keep_end)
    if mech == "mnar":
        return mnar_saturation(paths, rate, keep_end)
    if mech == "tail":   # extension: the last `length` points of every path are lost
        observed = np.ones((n_samples, n_points), dtype=bool)
        observed[:, n_points - int(spec["length"]):] = False
        observed[:, 0] = True
        return observed
    raise ValueError(f"unknown missingness mechanism {mech!r}")


def gap_lengths(observed_row: np.ndarray) -> np.ndarray:
    """Lengths (in grid steps) between consecutive observed points of one path."""
    idx = np.flatnonzero(observed_row)
    return np.diff(idx)


def trailing_gap(observed: np.ndarray) -> np.ndarray:
    """Number ``g`` of missing points at the end of each path (0 if the end point is observed)."""
    n_points = observed.shape[1]
    last_obs = n_points - 1 - np.argmax(observed[:, ::-1], axis=1)
    return (n_points - 1) - last_obs
