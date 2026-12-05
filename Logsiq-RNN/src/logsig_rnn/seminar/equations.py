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
``matc``       as ``mat`` with ``B`` replaced by the identity (commuting fields)      2, multipl.
``paper_mean`` the paper's equation, label ``int_0^1 Y_t dt`` (time average)           1, multipl.
``paper_max``  the paper's equation, label ``max_t Y_t`` (running maximum)             1, multipl.
``fbm_03/07``  the paper's equation driven by a fractional Brownian motion, H 0.3/0.7  1, multipl.
=============  ===================================================================  ============

The last five equations test the assumptions shared by the first eight (generality tests):
two noises whose vector fields commute (control for ``mat``), labels that depend on the whole
path instead of ``Y_T``, and a driving noise with correlated increments.  The fractional
equations are solved pathwise (Doss--Sussmann, one noise), with the same Wong--Zakai step.

``A = [[0, -1], [1, 0]]`` and ``B = [[1, 0], [0, -1]]`` do not commute (``[A, B] = [[0, 2], [2, 0]]``),
so the solution of ``mat`` depends on the Levy area between ``W^1`` and ``W^2``.  The scale ``c`` of
each equation is fixed so that ``Var(Y_T)`` is about ``0.0127``, the variance of the paper's ``Y_1``:
the absolute stopping threshold ``2e-6`` of the training protocol then means the same thing for
every equation.  ``sigma_T2`` is ``E|dY_T / d(last increment)|^2``, the coefficient of the end-point
formula ``Delta R ~ E[sigma(T, Y_T)^2] delta r / (1 - r)``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

from .data import GRID_STEPS, MAIN_SEED, N_FINE_STEPS, N_SAMPLES, TRAIN_FRACTION, GridData

TARGET_VAR = 0.0127
A_MAT = np.array([[0.0, -1.0], [1.0, 0.0]])
B_MAT = np.array([[1.0, 0.0], [0.0, -1.0]])
B_COMM = np.eye(2)          # commutes with A_MAT: the control system ``matc``


@dataclass(frozen=True)
class Equation:
    key: str
    kind: str              # "paper", "ou", "dw", "mat"
    rate: float = np.pi    # mean-reversion rate L (paper, ou, mat)
    scale: float = 1.0     # c (calibrated, see module docstring)
    sigma: float = 1.0     # noise amplitude (dw, mat)
    noise_dim: int = 1
    extra: Dict[str, float] = field(default_factory=dict)
    label: str = "end"     # "end": Y_T; "mean": int_0^T Y_t dt / T; "max": max_t Y_t (first component)
    hurst: float = 0.5     # Hurst index of the driving noise (0.5: Brownian motion)

    @property
    def state_dim(self) -> int:
        return 2 if self.kind in ("mat", "matc") else 1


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
    # generality tests (scales calibrated the same way)
    "matc": Equation("matc", "matc", rate=np.pi, scale=2.6762, sigma=0.5, noise_dim=2),
    "paper_mean": Equation("paper_mean", "paper", rate=np.pi, scale=2.8662, label="mean"),
    "paper_max": Equation("paper_max", "paper", rate=np.pi, scale=0.837, label="max"),
    "fbm_03": Equation("fbm_03", "paper", rate=np.pi, scale=0.7833, hurst=0.3),
    "fbm_07": Equation("fbm_07", "paper", rate=np.pi, scale=1.1815, hurst=0.7),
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
    if eq.kind in ("mat", "matc"):
        b_mat = B_MAT if eq.kind == "mat" else B_COMM
        gen = (-eq.rate * dt) * np.eye(2) + eq.sigma * (dw[:, 0, None, None] * A_MAT + dw[:, 1, None, None] * b_mat)
        flow = _expm2(gen)
        f0 = np.zeros_like(y)
        f0[:, 0] = eq.scale * np.sin(np.pi * t0)
        f1 = np.zeros_like(y)
        f1[:, 0] = eq.scale * np.sin(np.pi * t1)
        return np.einsum("sij,sj->si", flow, y + 0.5 * dt * f0) + 0.5 * dt * f1
    raise ValueError(f"unknown equation kind {eq.kind!r}")


def sensitivity2(eq: Equation, y_final: np.ndarray) -> np.ndarray:
    """``|d Y_T / d(last increment)|^2`` per path: ``sigma(T, Y_T)^2`` of the end-point formula.

    Only defined for the label ``Y_T`` (NaN for path-dependent labels, whose end-point cost is of
    higher order, see ``experiments_general.py``).
    """
    if eq.label != "end":
        return np.full(y_final.shape[0], np.nan)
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
    if eq.kind == "matc":
        a = (A_MAT @ y_final.T).T[:, 0]
        return eq.sigma ** 2 * (a ** 2 + y_final[:, 0] ** 2)
    raise ValueError(eq.kind)


class LabelAccumulator:
    """Running label of a solution: ``Y_T``, its time average (trapezoid rule) or its running maximum."""

    def __init__(self, eq: Equation, y0: np.ndarray, horizon: float):
        self.kind = eq.label
        self.horizon = horizon
        first = y0[..., 0] if eq.state_dim > 1 else y0
        self.prev = first.copy()
        self.acc = np.zeros_like(first) if self.kind == "mean" else first.copy()
        self.state_dim = eq.state_dim

    def update(self, y: np.ndarray, dt: float) -> None:
        if self.kind == "end":
            return
        cur = y[..., 0] if self.state_dim > 1 else y
        if self.kind == "mean":
            self.acc += 0.5 * (self.prev + cur) * dt
            self.prev = cur.copy()
        elif self.kind == "max":
            np.maximum(self.acc, cur, out=self.acc)
        else:
            raise ValueError(f"unknown label {self.kind!r}")

    def value(self, y_final: np.ndarray) -> np.ndarray:
        if self.kind == "end":
            return y_final
        return self.acc / self.horizon if self.kind == "mean" else self.acc


def solve_paths(eq: Equation, fine_t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Final state for driving paths ``w`` given on ``fine_t`` (``(..., n + 1)`` or ``(..., n + 1, 2)``).

    For a path-dependent label (``eq.label`` ``"mean"`` / ``"max"``) the label itself is returned.
    """
    lead = w.shape[:-1] if eq.noise_dim == 1 else w.shape[:-2]
    flat = w.reshape((-1,) + w.shape[len(lead):])
    y = np.zeros((flat.shape[0], eq.state_dim)) if eq.state_dim > 1 else np.zeros(flat.shape[0])
    acc = LabelAccumulator(eq, y, float(fine_t[-1] - fine_t[0]))
    for k in range(len(fine_t) - 1):
        dw = flat[:, k + 1] - flat[:, k]
        dt = float(fine_t[k + 1] - fine_t[k])
        y = step(eq, y, float(fine_t[k]), dt, dw)
        acc.update(y, dt)
    y = acc.value(y)
    return y.reshape(lead + y.shape[1:])


# --------------------------------------------------------------------------------------
# data sets
# --------------------------------------------------------------------------------------
def simulate(eq: Equation, n_samples: int, seed: int, horizon: float = 1.0, n_steps: int = N_FINE_STEPS,
             keep_every: int = N_FINE_STEPS // GRID_STEPS, chunk: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Driving paths on the 1k grid and the label ``(S,)`` (final state ``(S, 2)`` for ``Y_T`` of a system)."""
    if abs(eq.hurst - 0.5) > 1e-12:
        return _simulate_fractional(eq, n_samples, seed, horizon, n_steps, keep_every)
    rng = np.random.default_rng(seed)
    dt = horizon / n_steps
    d = eq.noise_dim
    n_kept = n_steps // keep_every
    kept = np.zeros((n_samples, n_kept + 1, d))
    last = np.zeros((n_samples, d))
    y = np.zeros((n_samples, eq.state_dim)) if eq.state_dim > 1 else np.zeros(n_samples)
    acc = LabelAccumulator(eq, y, horizon)
    for start in range(0, n_steps, chunk):
        m = min(chunk, n_steps - start)
        if d == 1:   # step after step, like simulate_dual: the same Brownian paths as D_main for the same seed
            dws = rng.standard_normal((m, n_samples)).T[:, :, None] * np.sqrt(dt)
        else:
            dws = rng.standard_normal((n_samples, m, d)) * np.sqrt(dt)
        for j in range(m):
            dw = dws[:, j, 0] if d == 1 else dws[:, j, :]
            y = step(eq, y, (start + j) * dt, dt, dw)
            acc.update(y, dt)
        values = last[:, None, :] + np.cumsum(dws, axis=1)
        steps = np.arange(start + 1, start + m + 1)
        take = steps % keep_every == 0
        kept[:, steps[take] // keep_every, :] = values[:, take, :]
        last = values[:, -1, :].copy()
    paths = kept[..., 0] if d == 1 else kept
    return np.linspace(0.0, horizon, n_kept + 1), paths, acc.value(y)


def _simulate_fractional(eq: Equation, n_samples: int, seed: int, horizon: float, n_steps: int, keep_every: int,
                         batch: int = 200) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-noise equation driven by a fractional Brownian motion (exact Davies--Harte paths on the fine grid)."""
    from .fbm import fbm_paths
    if eq.noise_dim != 1:
        raise ValueError("fractional noise is only implemented for one-noise equations")
    rng = np.random.default_rng(seed)
    fine_t = np.linspace(0.0, horizon, n_steps + 1)
    n_kept = n_steps // keep_every
    kept = np.zeros((n_samples, n_kept + 1))
    labels = np.zeros(n_samples)
    for start in range(0, n_samples, batch):
        b = min(batch, n_samples - start)
        w = fbm_paths(b, n_steps, eq.hurst, rng, horizon)
        kept[start:start + b] = w[:, ::keep_every]
        labels[start:start + b] = solve_paths(eq, fine_t, w)
    return np.linspace(0.0, horizon, n_kept + 1), kept, labels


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
            "sigma_T2": float(np.mean(sensitivity2(eq, y_full))), "label": eq.label, "hurst": eq.hurst}
    return GridData(times, paths, {"strat": y}, n_train, 1.0, int(seed), meta)


def calibrate_scale(key: str, n_samples: int = 4000, seed: int = 7, n_steps: int = 10000) -> float:
    """Scale ``c`` giving ``Var(Y_1) = TARGET_VAR`` (linear in ``c`` except for ``dw``, solved by bisection there)."""
    eq = EQUATIONS[key]
    if eq.kind != "dw":
        base = replace(eq, scale=1.0)
        _, _, y = simulate(base, n_samples, seed, n_steps=n_steps, keep_every=n_steps // 100)
        y = y[:, 0] if y.ndim == 2 else y
        return float(np.sqrt(TARGET_VAR / np.var(y)))
    # double well: Z = c Y with Y solving dY = (Y - Y^3) dt + sigma dW, so Var(Z) = c^2 Var(Y)
    base = Equation(eq.key, "dw", scale=1.0, sigma=eq.sigma)
    _, _, y = simulate(base, n_samples, seed, n_steps=n_steps, keep_every=n_steps // 100)
    return float(np.sqrt(TARGET_VAR / np.var(y)))
