"""Imputation noise, measurement noise, blind noise estimation and smoothing.

Two noise models on the value channel ``W`` (the time channel is never touched):

* ``fill``  -- the imputed values carry an error: ``W_hat_k = W_k + s eps_k`` at the missing
  points only (dose-response experiments, scenario A of the denoising experiment);
* ``white`` -- every observation ``k >= 1`` (end point included) carries measurement noise
  ``W_hat_k = W_k + s eps_k`` (scenario B).

Without the clean path the noise level is estimated from the data alone:

* :func:`estimate_lag1` -- for white noise, ``d_k = W_hat_{k+1} - W_hat_k`` satisfies
  ``E d_k^2 = q + 2 s^2`` and ``E d_k d_{k+1} = -s^2`` (``q`` = variance of one Brownian step);
* :func:`estimate_residual` -- for noisy imputed points at known positions, the residual
  ``r_k`` of ``W_hat_k`` around the chord through the clean neighbours (``a`` steps left,
  ``b`` steps right) satisfies ``E r_k^2 = q a b / (a + b) + s^2`` (Brownian bridge).

:func:`kalman_rts` is the exact posterior mean ``E[W_k | observations]`` of the random walk
``W_{k+1} = W_k + eta_k`` (``Var eta = q``) observed with independent noise of variance
``R_k`` (``R_k = 0``: exact observation), computed by a forward Kalman filter and a backward
Rauch-Tung-Striebel pass, vectorised over the paths.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .impute import linear

Array = np.ndarray


def add_fill_noise(paths: Array, observed: Array, s: float, rng: np.random.Generator) -> Array:
    eps = rng.standard_normal(paths.shape)
    return np.where(observed, paths, paths + s * eps)


def add_white_noise(paths: Array, s: float, rng: np.random.Generator) -> Array:
    eps = rng.standard_normal(paths.shape)
    eps[:, 0] = 0.0                                   # W_0 = 0 is known
    return paths + s * eps


def estimate_lag1(noisy: Array) -> Dict[str, float]:
    """Moment estimators of ``(q, s)`` from the first differences of white-noise data."""
    d = np.diff(noisy, axis=1)
    lag1 = np.mean(d[:, :-1] * d[:, 1:])
    s2 = max(-lag1, 0.0)
    q = float(np.mean(d ** 2) - 2.0 * s2)
    # two-scale check: Var of m-step differences = m q + 2 s^2
    m = 10
    dm = noisy[:, m:] - noisy[:, :-m]
    q_two = (np.mean(dm ** 2) - np.mean(d ** 2)) / (m - 1)
    s2_two = max((np.mean(d ** 2) - q_two) / 2.0, 0.0)
    return {"q": q, "s": float(np.sqrt(s2)), "q_two_scale": float(q_two), "s_two_scale": float(np.sqrt(s2_two))}


def estimate_residual(noisy: Array, filled: Array) -> Dict[str, float]:
    """``(q, s)`` for noisy imputed points at known positions (``filled`` = True there).

    ``q`` comes from consecutive clean points; ``s^2`` from the residuals around the chord
    through the nearest clean points, after removing the Brownian-bridge part ``q a b/(a+b)``.
    """
    clean = ~filled
    d = np.diff(noisy, axis=1)
    both = clean[:, 1:] & clean[:, :-1]
    q = float(np.mean(d[both] ** 2))
    n = noisy.shape[1]
    _, chord = linear(np.arange(n, dtype=np.float64), noisy, clean)
    prev = np.maximum.accumulate(np.where(clean, np.arange(n)[None, :], 0), axis=1)
    nxt = np.minimum.accumulate(np.where(clean, np.arange(n)[None, :], n)[:, ::-1], axis=1)[:, ::-1]
    k = np.arange(n)[None, :]
    inside = filled & (nxt < n)
    a = (k - prev)[inside].astype(np.float64)
    b = (nxt - k)[inside].astype(np.float64)
    r2 = (noisy - chord)[inside] ** 2
    s2 = max(float(np.mean(r2 - q * a * b / (a + b))), 0.0)
    return {"q": q, "s": float(np.sqrt(s2))}


def kalman_rts(noisy: Array, obs_var: Array, q: float, eps_var: float = 1e-14) -> Array:
    """Posterior mean of the random walk given noisy observations (``W_0 = 0`` known)."""
    n_samples, n = noisy.shape
    r = np.broadcast_to(obs_var, noisy.shape).astype(np.float64)
    m_f = np.zeros((n_samples, n))
    p_f = np.zeros((n_samples, n))
    m_pred = np.zeros((n_samples, n))
    p_pred = np.zeros((n_samples, n))
    m, p = np.zeros(n_samples), np.zeros(n_samples)       # W_0 = 0 exactly
    m_f[:, 0], p_f[:, 0] = m, p
    for k in range(1, n):
        mp, pp = m, p + q
        m_pred[:, k], p_pred[:, k] = mp, pp
        rk = np.maximum(r[:, k], eps_var)
        gain = pp / (pp + rk)
        m = mp + gain * (noisy[:, k] - mp)
        p = (1.0 - gain) * pp
        m_f[:, k], p_f[:, k] = m, p
    m_s = m_f.copy()
    for k in range(n - 2, -1, -1):
        c = np.where(p_pred[:, k + 1] > 0, p_f[:, k] / np.maximum(p_pred[:, k + 1], 1e-300), 0.0)
        m_s[:, k] = m_f[:, k] + c * (m_s[:, k + 1] - m_pred[:, k + 1])
    return m_s


def hampel_relinear(noisy: Array, times: Array, threshold: float = 4.0) -> Tuple[Array, Array]:
    """Flag local outliers (robust z-score of the second difference) and re-interpolate them."""
    r = noisy[:, 1:-1] - 0.5 * (noisy[:, :-2] + noisy[:, 2:])
    sigma = 1.4826 * np.median(np.abs(r), axis=1, keepdims=True)
    flagged = np.zeros(noisy.shape, dtype=bool)
    flagged[:, 1:-1] = np.abs(r) > threshold * np.maximum(sigma, 1e-12)
    _, w_hat = linear(times, noisy, ~flagged)
    return w_hat, flagged


def moving_average(noisy: Array, window: int = 5) -> Array:
    """Centred moving average (shrinking window at the ends); ``W_0`` is kept."""
    half = window // 2
    padded = np.pad(noisy, ((0, 0), (half, half)), mode="edge")
    kernel = np.ones(window) / window
    out = np.stack([np.convolve(row, kernel, mode="valid") for row in padded])
    out[:, 0] = noisy[:, 0]
    return out


def process(
    kind: Optional[str], times: Array, noisy: Array, filled: Optional[Array], noise_type: str,
    endpoint_repeats: int = 1, info: Optional[dict] = None,
) -> Array:
    """Denoising step applied to a noisy path before the features are computed.

    ``kind``: ``None`` / ``"none"``, ``"relinear"`` (drop the noisy imputed points and re-draw
    the chord; scenario A), ``"kalman"`` (RTS smoother with blindly estimated ``q`` and ``s``),
    ``"hampel"`` (detect outliers without knowing their positions, re-interpolate) or
    ``"movavg5"`` (blind moving average).
    """
    if kind in (None, "none"):
        return noisy
    if kind == "relinear":
        if filled is None:
            raise ValueError("relinear needs the positions of the imputed points")
        return linear(times, noisy, ~filled)[1]
    if kind == "kalman":
        if noise_type == "fill":
            est = estimate_residual(noisy, filled)
            obs_var = np.where(filled, est["s"] ** 2, 0.0)
        else:
            est = estimate_lag1(noisy)
            obs_var = np.full(noisy.shape, est["s"] ** 2)
            obs_var[:, 0] = 0.0
            if endpoint_repeats > 1:
                obs_var[:, -1] = est["s"] ** 2 / endpoint_repeats
        if info is not None:
            info.update({k: float(v) for k, v in est.items()})
        return kalman_rts(noisy, obs_var, est["q"])
    if kind == "hampel":
        return hampel_relinear(noisy, times)[0]
    if kind == "movavg5":
        return moving_average(noisy, 5)
    raise ValueError(f"unknown processing {kind!r}")
