"""Other stochastic differential equations for the extension of the seminar experiments.

Every equation is driven by the observed Brownian path (``d = 1`` or ``2`` channels besides time)
and its label is the value ``Y_T`` (the first component for a vector state) at ``T = 1``.  All
equations are read in the Stratonovich sense and solved, like the main data set, on a fine grid
of 50 000 steps: on each fine step the driving path is linear, so the equation becomes an
ordinary differential equation with constant coefficients that is integrated exactly or to
second order (Wong--Zakai).  The observed paths are the 1k-grid points of the same Brownian
paths.

=============  ===================================================================  ============
key            equation                                                             noise
=============  ===================================================================  ============
``paper_L``    ``dY = (-L Y + c sin(pi t)) dt + Y o dW``  (the paper's, rate ``L``)   1, multipl.
``ou_L``       ``dY = -L Y dt + c dW``  (Ornstein--Uhlenbeck)                         1, additive
``dw``         ``dY = (Y - Y^3 / c^2) dt + c sigma dW``  (double well, ``Y_0 = 0``)   1, additive
``mat``        ``dY = (-pi Y + c sin(pi t) e_1) dt + sigma (A Y o dW^1 + B Y o dW^2)``  2, multipl.
=============  ===================================================================  ============

``A = [[0, -1], [1, 0]]`` and ``B = [[1, 0], [0, -1]]`` do not commute (``[A, B] = [[0, 2], [2, 0]]``),
so the solution of ``mat`` depends on the Levy area between ``W^1`` and ``W^2``.  The scale ``c`` of
each equation is fixed so that ``Var(Y_T)`` is about ``0.0127``, the variance of the paper's ``Y_1``:
the absolute stopping threshold ``2e-6`` of the training protocol then means the same thing for
every equation.  ``sigma_T2`` is ``E|dY_T / d(last increment)|^2``, the coefficient of the end-point
formula ``Delta R ~ E[sigma(T, Y_T)^2] delta r / (1 - r)``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

from .data import GRID_STEPS, MAIN_SEED, N_FINE_STEPS, N_SAMPLES, TRAIN_FRACTION, GridData

TARGET_VAR = 0.0127
A_MAT = np.array([[0.0, -1.0], [1.0, 0.0]])
B_MAT = np.array([[1.0, 0.0], [0.0, -1.0]])


@dataclass(frozen=True)
class Equation:
    key: str
    kind: str              # "paper", "ou", "dw", "mat"
    rate: float = np.pi    # mean-reversion rate L (paper, ou, mat)
    scale: float = 1.0     # c (calibrated, see module docstring)
    sigma: float = 1.0     # noise amplitude (dw, mat)
    noise_dim: int = 1
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def state_dim(self) -> int:
        return 2 if self.kind == "mat" else 1


# scales calibrated with calibrate_scale() (4000 paths, seed 7) so that Var(Y_1) ~ 0.0127
EQUATIONS: Dict[str, Equation] = {
    "paper_1": Equation("paper_1", "paper", rate=1.0, scale=0.3432),
    "paper_10": Equation("paper_10", "paper", rate=10.0, scale=9.9847),
    "paper_30": Equation("paper_30", "paper", rate=30.0, scale=151.7081),
    "ou_1": Equation("ou_1", "ou", rate=1.0, scale=0.1725),
    "ou_pi": Equation("ou_pi", "ou", rate=np.pi, scale=0.2837),
    "ou_10": Equation("ou_10", "ou", rate=10.0, scale=0.5067),
    "dw": Equation("dw", "dw", scale=0.1794, sigma=0.5),
    "mat": Equation("mat", "mat", rate=np.pi, scale=2.6771, sigma=0.5, noise_dim=2),
}


# --------------------------------------------------------------------------------------
# one fine step (vectorised over paths); the driving path is linear on the step
# --------------------------------------------------------------------------------------
def _expm2(m: np.ndarray) -> np.ndarray:
    """``exp`` of a batch of 2 x 2 matrices ``(..., 2, 2)`` (closed form)."""
    a = 0.5 * (m[..., 0, 0] + m[..., 1, 1])
    n = m - a[..., None, None] * np.eye(2)
    mu2 = n[..., 0, 0] ** 2 + n[..., 0, 1] * n[..., 1, 0]
    mu = np.sqrt(np.abs(mu2))
    small = mu < 1e-6
    safe = np.where(small, 1.0, mu)
    c = np.where(mu2 >= 0, np.cosh(mu), np.cos(mu))
    s = np.where(small, 1.0 + mu2 / 6.0, np.where(mu2 >= 0, np.sinh(safe), np.sin(safe)) / safe)
    return np.exp(a)[..., None, None] * (c[..., None, None] * np.eye(2) + s[..., None, None] * n)


def step(eq: Equation, y: np.ndarray, t0: float, dt: float, dw: np.ndarray) -> np.ndarray:
    """State after one fine step ``[t0, t0 + dt]`` with driving increment ``dw`` (``(S,)`` or ``(S, 2)``)."""
    t1 = t0 + dt
    if eq.kind == "paper":
        g = np.exp(-eq.rate * dt + dw)                       # exact flow of the homogeneous part
        f0, f1 = eq.scale * np.sin(np.pi * t0), eq.scale * np.sin(np.pi * t1)
        return g * (y + 0.5 * dt * f0) + 0.5 * dt * f1
    if eq.kind == "ou":
        decay = np.exp(-eq.rate * dt)
        return decay * y + eq.scale * dw * (1.0 - decay) / (eq.rate * dt)
    if eq.kind == "dw":
        def drift(v):
            return v - v ** 3 / (eq.scale ** 2)
        noise = eq.scale * eq.sigma * dw
        pred = y + drift(y) * dt + noise                      # Heun (strong order 1 for additive noise)
        return y + 0.5 * (drift(y) + drift(pred)) * dt + noise
    if eq.kind == "mat":
        gen = (-eq.rate * dt) * np.eye(2) + eq.sigma * (dw[:, 0, None, None] * A_MAT + dw[:, 1, None, None] * B_MAT)
        flow = _expm2(gen)
        f0 = np.zeros_like(y)
        f0[:, 0] = eq.scale * np.sin(np.pi * t0)
        f1 = np.zeros_like(y)
        f1[:, 0] = eq.scale * np.sin(np.pi * t1)
        return np.einsum("sij,sj->si", flow, y + 0.5 * dt * f0) + 0.5 * dt * f1
    raise ValueError(f"unknown equation kind {eq.kind!r}")


def sensitivity2(eq: Equation, y_final: np.ndarray) -> np.ndarray:
    """``|d Y_T / d(last increment)|^2`` per path: ``sigma(T, Y_T)^2`` of the end-point formula."""
    if eq.kind == "paper":
        return y_final ** 2
    if eq.kind == "ou":
        return np.full(y_final.shape[0], eq.scale ** 2)
    if eq.kind == "dw":
        return np.full(y_final.shape[0], (eq.scale * eq.sigma) ** 2)
    if eq.kind == "mat":
        a = (A_MAT @ y_final.T).T[:, 0]
        b = (B_MAT @ y_final.T).T[:, 0]
        return eq.sigma ** 2 * (a ** 2 + b ** 2)
    raise ValueError(eq.kind)


def solve_paths(eq: Equation, fine_t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Final state for driving paths ``w`` given on ``fine_t`` (``(..., n + 1)`` or ``(..., n + 1, 2)``)."""
    lead = w.shape[:-1] if eq.noise_dim == 1 else w.shape[:-2]
    flat = w.reshape((-1,) + w.shape[len(lead):])
    y = np.zeros((flat.shape[0], eq.state_dim)) if eq.state_dim > 1 else np.zeros(flat.shape[0])
    for k in range(len(fine_t) - 1):
        dw = flat[:, k + 1] - flat[:, k]
        y = step(eq, y, float(fine_t[k]), float(fine_t[k + 1] - fine_t[k]), dw)
    return y.reshape(lead + y.shape[1:])


# --------------------------------------------------------------------------------------
# data sets
# --------------------------------------------------------------------------------------
def simulate(eq: Equation, n_samples: int, seed: int, horizon: float = 1.0, n_steps: int = N_FINE_STEPS,
             keep_every: int = N_FINE_STEPS // GRID_STEPS, chunk: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brownian paths on the 1k grid and the final state ``(S,)`` / ``(S, 2)`` of the equation."""
    rng = np.random.default_rng(seed)
    dt = horizon / n_steps
    d = eq.noise_dim
    n_kept = n_steps // keep_every
    kept = np.zeros((n_samples, n_kept + 1, d))
    last = np.zeros((n_samples, d))
    y = np.zeros((n_samples, eq.state_dim)) if eq.state_dim > 1 else np.zeros(n_samples)
    for start in range(0, n_steps, chunk):
        m = min(chunk, n_steps - start)
        if d == 1:   # step after step, like simulate_dual: the same Brownian paths as D_main for the same seed
            dws = rng.standard_normal((m, n_samples)).T[:, :, None] * np.sqrt(dt)
        else:
            dws = rng.standard_normal((n_samples, m, d)) * np.sqrt(dt)
        for j in range(m):
            dw = dws[:, j, 0] if d == 1 else dws[:, j, :]
            y = step(eq, y, (start + j) * dt, dt, dw)
        values = last[:, None, :] + np.cumsum(dws, axis=1)
        steps = np.arange(start + 1, start + m + 1)
        take = steps % keep_every == 0
        kept[:, steps[take] // keep_every, :] = values[:, take, :]
        last = values[:, -1, :].copy()
    paths = kept[..., 0] if d == 1 else kept
    return np.linspace(0.0, horizon, n_kept + 1), paths, y


@lru_cache(maxsize=16)
def ext_dataset(key: str, n_samples: int = N_SAMPLES, seed: int = MAIN_SEED,
                cache_dir: str = os.path.join("data", "seminar_ext")) -> GridData:
    """The 2000-path data set of an equation (same Brownian stream as ``D_main`` for one-channel noise)."""
    eq = EQUATIONS[key]
    path = os.path.join(cache_dir, f"{key}_S{n_samples}_seed{seed}_grid{GRID_STEPS}.npz")
    if os.path.exists(path):
        with np.load(path) as data:
            times, paths, y_full = data["times"], data["paths"], data["y_full"]
    else:
        times, paths, y_full = simulate(eq, n_samples, seed)
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, times=times, paths=paths, y_full=y_full)
        os.replace(tmp, path)
    y = y_full[:, 0] if y_full.ndim == 2 else y_full
    n_train = int(round(TRAIN_FRACTION * n_samples))
    meta = {"var_y": float(np.var(y)), "mean_y2": float(np.mean(y ** 2)),
            "sigma_T2": float(np.mean(sensitivity2(eq, y_full)))}
    return GridData(times, paths, {"strat": y}, n_train, 1.0, int(seed), meta)


def calibrate_scale(key: str, n_samples: int = 4000, seed: int = 7, n_steps: int = 10000) -> float:
    """Scale ``c`` giving ``Var(Y_1) = TARGET_VAR`` (linear in ``c`` except for ``dw``, solved by bisection there)."""
    eq = EQUATIONS[key]
    if eq.kind != "dw":
        base = Equation(eq.key, eq.kind, eq.rate, 1.0, eq.sigma, eq.noise_dim)
        _, _, y = simulate(base, n_samples, seed, n_steps=n_steps, keep_every=n_steps // 100)
        y = y[:, 0] if y.ndim == 2 else y
        return float(np.sqrt(TARGET_VAR / np.var(y)))
    # double well: Z = c Y with Y solving dY = (Y - Y^3) dt + sigma dW, so Var(Z) = c^2 Var(Y)
    base = Equation(eq.key, "dw", scale=1.0, sigma=eq.sigma)
    _, _, y = simulate(base, n_samples, seed, n_steps=n_steps, keep_every=n_steps // 100)
    return float(np.sqrt(TARGET_VAR / np.var(y)))
