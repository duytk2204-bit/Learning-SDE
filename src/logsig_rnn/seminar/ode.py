"""The controlled equation of Example 5.1 driven by a given (bounded variation) path.

Along a continuous path ``w`` of bounded variation the Stratonovich equation

    dY_t = (-a Y_t + f(t)) dt + Y_t dw_t,     Y_0 = y0,

is an ordinary (Riemann-Stieltjes) equation whose solution, by variation of constants, is

    Y_T = y0 exp(-a T + w_T - w_0) + int_0^T exp(-a (T - s) + w_T - w_s) f(s) ds.

With ``a = pi`` and ``f(t) = sin(pi t)`` this is the formula of the closed-form solution
used to validate the simulator; switching terms off gives the ablations of the
counterexample (no noise: ``w = 0``; no forcing: ``f = 0``; no mean reversion: ``a = 0``).
:func:`heun` integrates the same equation step by step as an independent check.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

Array = np.ndarray


def solve_closed_form(times: Array, w: Array, a: float = np.pi, forcing: Optional[Callable[[Array], Array]] = None,
                      y0: float = 0.0) -> float:
    f = (lambda t: np.sin(np.pi * t)) if forcing is None else forcing
    horizon = times[-1]
    integrand = np.exp(-a * (horizon - times) + w[-1] - w) * f(times)
    return float(y0 * np.exp(-a * horizon + w[-1] - w[0]) + np.trapezoid(integrand, times))


def heun(times: Array, w: Array, a: float = np.pi, forcing: Optional[Callable[[Array], Array]] = None,
         y0: float = 0.0) -> float:
    """Predictor-corrector (Stratonovich-consistent) integration on the grid of ``w``."""
    f = (lambda t: np.sin(np.pi * t)) if forcing is None else forcing
    y = y0
    for k in range(len(times) - 1):
        dt, dw = times[k + 1] - times[k], w[k + 1] - w[k]
        drift0 = (-a * y + f(times[k])) * dt + y * dw
        y_pred = y + drift0
        drift1 = (-a * y_pred + f(times[k + 1])) * dt + y_pred * dw
        y = y + 0.5 * (drift0 + drift1)
    return float(y)


def ramp(times: Array, start: float, duration: float, height: float) -> Array:
    """0 before ``start``, linear rise to ``height`` over ``duration``, then constant."""
    return height * np.clip((times - start) / duration, 0.0, 1.0)


def bump(times: Array, start: float, duration: float, height: float) -> Array:
    """Rise to ``height`` over ``duration / 2`` then back to 0 (a closed excursion, ``w_T = 0``)."""
    half = duration / 2.0
    up = np.clip((times - start) / half, 0.0, 1.0)
    down = np.clip((times - start - half) / half, 0.0, 1.0)
    return height * (up - down)
