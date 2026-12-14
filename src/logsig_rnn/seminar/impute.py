"""Imputation of missing points on a regular grid.

Every method returns ``(t_hat, w_hat)``, two ``(S, n + 1)`` arrays: the time channel and the
value channel of the completed path ``X_hat = (t_hat, w_hat)``.  Only ``zero_tw`` touches the
time channel (it writes ``(0, 0)`` at the missing points, the way a missing frame is set to
zero in the paper's Chalearn experiment).  Points after the last observation (lost end
point) are filled with the last observed value by every method except the two "zero" ones.

Methods (number of observed points used per missing point in brackets):

``zero_tw`` (0), ``zero_w`` (0), ``mean`` (all), ``median`` (all), ``locf`` (1), ``nearest`` (1),
``linear`` (2), ``poly2`` (3), ``poly3`` (4), ``pchip`` (4, monotone cubic Hermite),
``spline`` (all, cubic spline), ``endpoint_only`` (keeps every point but replaces ``W_T`` by the
last observation before ``T``; used to isolate the role of the end point), ``krig30`` / ``krig70``
(all: conditional mean of a fractional Brownian motion with ``H = 0.3`` / ``0.7`` given every
observed value, the optimal fill for the fractional equations of the extension).
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

Array = np.ndarray


def _prev_obs(observed: Array) -> Array:
    """Index of the last observed point ``<= k`` (the start is always observed)."""
    n = observed.shape[1]
    idx = np.where(observed, np.arange(n)[None, :], 0)
    return np.maximum.accumulate(idx, axis=1)


def _next_obs(observed: Array) -> Array:
    """Index of the first observed point ``>= k``, or ``n`` (one past the end) if none."""
    n = observed.shape[1]
    idx = np.where(observed, np.arange(n)[None, :], n)
    return np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]


def _broadcast_times(times: Array, shape) -> Array:
    return np.broadcast_to(times, shape).astype(np.float64).copy()


def zero_tw(times: Array, paths: Array, observed: Array) -> Tuple[Array, Array]:
    t_hat = _broadcast_times(times, paths.shape)
    w_hat = paths.copy()
    t_hat[~observed] = 0.0
    w_hat[~observed] = 0.0
    return t_hat, w_hat


def zero_w(times: Array, paths: Array, observed: Array) -> Tuple[Array, Array]:
    w_hat = paths.copy()
    w_hat[~observed] = 0.0
    return _broadcast_times(times, paths.shape), w_hat


def _statistic(times, paths, observed, fn) -> Tuple[Array, Array]:
    masked = np.where(observed, paths, np.nan)
    value = fn(masked, axis=1)
    w_hat = np.where(observed, paths, value[:, None])
    return _broadcast_times(times, paths.shape), w_hat


def mean(times, paths, observed):
    return _statistic(times, paths, observed, np.nanmean)


def median(times, paths, observed):
    return _statistic(times, paths, observed, np.nanmedian)


def locf(times, paths, observed):
    prev = _prev_obs(observed)
    w_hat = np.take_along_axis(paths, prev, axis=1)
    return _broadcast_times(times, paths.shape), w_hat


def nearest(times, paths, observed):
    n = paths.shape[1]
    prev, nxt = _prev_obs(observed), _next_obs(observed)
    k = np.arange(n)[None, :]
    has_next = nxt < n
    use_next = has_next & ((nxt - k) < (k - prev))
    idx = np.where(use_next, np.minimum(nxt, n - 1), prev)
    return _broadcast_times(times, paths.shape), np.take_along_axis(paths, idx, axis=1)


def linear(times, paths, observed):
    n = paths.shape[1]
    prev, nxt = _prev_obs(observed), _next_obs(observed)
    has_next = nxt < n
    nxt_c = np.minimum(nxt, n - 1)
    t = np.asarray(times, dtype=np.float64)
    tl, tr = t[prev], t[nxt_c]
    wl = np.take_along_axis(paths, prev, axis=1)
    wr = np.take_along_axis(paths, nxt_c, axis=1)
    k_t = np.broadcast_to(t, paths.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = np.where(tr > tl, (k_t - tl) / (tr - tl), 0.0)
    w_hat = np.where(has_next, wl + lam * (wr - wl), wl)
    w_hat = np.where(observed, paths, w_hat)
    return _broadcast_times(times, paths.shape), w_hat


def _lagrange(x_nodes: Array, y_nodes: Array, valid: Array, x: Array) -> Array:
    """Interpolating polynomial through the valid nodes (rows), evaluated at ``x`` (rows)."""
    m = x_nodes.shape[1]
    out = np.zeros(len(x))
    for j in range(m):
        basis = np.ones(len(x))
        for i in range(m):
            if i == j:
                continue
            denom = x_nodes[:, j] - x_nodes[:, i]
            usable = valid[:, i] & (denom != 0)   # invalid nodes duplicate a valid one
            factor = np.where(usable, (x - x_nodes[:, i]) / np.where(usable, denom, 1.0), 1.0)
            basis = basis * factor
        out += np.where(valid[:, j], y_nodes[:, j] * basis, 0.0)
    return out


def _local_poly(times, paths, observed, degree: int):
    n = paths.shape[1]
    t_hat, w_lin = linear(times, paths, observed)
    prev, nxt = _prev_obs(observed), _next_obs(observed)
    rows, cols = np.nonzero(~observed)
    keep = nxt[rows, cols] < n           # points after the last observation stay LOCF (as linear)
    rows, cols = rows[keep], cols[keep]
    if len(rows) == 0:
        return t_hat, w_lin
    l1 = prev[rows, cols]
    r1 = nxt[rows, cols]
    l2 = np.where(l1 > 0, prev[rows, np.maximum(l1 - 1, 0)], -1)
    r2 = np.where(r1 < n - 1, nxt[rows, np.minimum(r1 + 1, n - 1)], n)
    has_l2 = (l2 >= 0) & (l2 < l1)
    has_r2 = (r2 < n) & (r2 > r1)
    if degree == 3:
        nodes = np.stack([np.where(has_l2, l2, l1), l1, r1, np.where(has_r2, r2, r1)], axis=1)
        valid = np.stack([has_l2, np.ones_like(has_l2), np.ones_like(has_l2), has_r2], axis=1)
    elif degree == 2:
        # the third node is the nearer of the second neighbours (left on ties)
        d_l = np.where(has_l2, cols - l2, np.inf)
        d_r = np.where(has_r2, r2 - cols, np.inf)
        use_left = d_l <= d_r
        third = np.where(use_left, np.where(has_l2, l2, l1), np.where(has_r2, r2, r1))
        has_third = np.isfinite(np.minimum(d_l, d_r))
        nodes = np.stack([l1, r1, third], axis=1)
        valid = np.stack([np.ones_like(has_third), np.ones_like(has_third), has_third], axis=1)
    else:
        raise ValueError("degree must be 2 or 3")
    t = np.asarray(times, dtype=np.float64)
    x_nodes = t[nodes]
    y_nodes = paths[rows[:, None], nodes]
    values = _lagrange(x_nodes, y_nodes, valid, t[cols])
    w_hat = w_lin.copy()
    w_hat[rows, cols] = values
    return t_hat, w_hat


def poly2(times, paths, observed):
    return _local_poly(times, paths, observed, 2)


def poly3(times, paths, observed):
    return _local_poly(times, paths, observed, 3)


def _per_path(times, paths, observed, make: Callable) -> Tuple[Array, Array]:
    t = np.asarray(times, dtype=np.float64)
    w_hat = paths.copy()
    for i in range(paths.shape[0]):
        obs = observed[i]
        if obs.all():
            continue
        x, y = t[obs], paths[i, obs]
        miss = np.flatnonzero(~obs)
        inside = miss[t[miss] < x[-1]]
        after = miss[t[miss] > x[-1]]
        if len(inside):
            if len(x) >= 4:
                w_hat[i, inside] = make(x, y)(t[inside])
            else:
                w_hat[i, inside] = np.interp(t[inside], x, y)
        if len(after):
            w_hat[i, after] = y[-1]
    return _broadcast_times(times, paths.shape), w_hat


def pchip(times, paths, observed):
    return _per_path(times, paths, observed, lambda x, y: PchipInterpolator(x, y, extrapolate=False))


def spline(times, paths, observed):
    return _per_path(times, paths, observed, lambda x, y: CubicSpline(x, y, bc_type="not-a-knot"))


def endpoint_only(times, paths, observed):
    """Clean path except ``W_T``, replaced by the last value observed before ``T``."""
    w_hat = paths.copy()
    prev = _prev_obs(observed)
    w_hat[:, -1] = paths[np.arange(paths.shape[0]), prev[:, -1]]
    return _broadcast_times(times, paths.shape), w_hat


def _kriging(hurst: float) -> Callable:
    def fill(times, paths, observed):
        from .fbm import kriging_fill
        return _broadcast_times(times, paths.shape), kriging_fill(times, paths, observed, hurst)
    fill.__name__ = f"krig{int(round(hurst * 100)):02d}"
    return fill


METHODS: Dict[str, Callable] = {
    "zero_tw": zero_tw,
    "zero_w": zero_w,
    "mean": mean,
    "median": median,
    "locf": locf,
    "nearest": nearest,
    "linear": linear,
    "poly2": poly2,
    "poly3": poly3,
    "pchip": pchip,
    "spline": spline,
    "endpoint_only": endpoint_only,
    "krig30": _kriging(0.3),
    "krig70": _kriging(0.7),
}

NEIGHBOURS = {"zero_tw": 0, "zero_w": 0, "mean": "all", "median": "all", "locf": 1, "nearest": 1,
              "linear": 2, "poly2": 3, "poly3": 4, "pchip": 4, "spline": "all",
              "krig30": "all", "krig70": "all"}


def impute(method: str, times: Array, paths: Array, observed: Array) -> Tuple[Array, Array]:
    try:
        fn = METHODS[method]
    except KeyError as exc:
        raise ValueError(f"unknown imputation method {method!r}; choose from {sorted(METHODS)}") from exc
    return fn(times, paths, observed)
