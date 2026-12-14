"""Training protocol of the synthetic SDE experiment (Section 5.1).

"The training time is the first time of the loss function of the model to reach the error
tolerance level 2 * 10^-6 before 25k epochs in the train set and the MSE is chosen as
performance metric."

As in the authors' ``LSTM_Learning_Lib.py`` an "epoch" is one Adam step on a mini-batch of
64 training samples drawn with replacement, and the loop stops as soon as the mini-batch
MSE drops below the tolerance (``stop_criterion="batch"``).  ``stop_criterion="train_set"``
instead monitors the MSE on the whole training set every ``check_every`` steps.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import torch
from torch import Tensor, nn

from ..utils.misc import sync


@torch.no_grad()
def mse(model: nn.Module, x: Tensor, y: Tensor, batch_size: int = 512) -> float:
    model.eval()
    total = 0.0
    for start in range(0, len(x), batch_size):
        pred = model(x[start : start + batch_size])
        total += torch.sum((pred - y[start : start + batch_size]) ** 2).item()
    return total / y.numel()


def train_until_tolerance(
    model: nn.Module,
    x_train: Tensor,
    y_train: Tensor,
    x_test: Tensor,
    y_test: Tensor,
    max_iters: int = 25000,
    batch_size: int = 64,
    lr: float = 1e-3,
    error_tol: float = 2e-6,
    stop_criterion: str = "batch",
    check_every: int = 100,
    seed: int = 0,
    log: Optional[Callable[..., None]] = None,
    log_every: int = 2500,
) -> Dict[str, Any]:
    """Train ``model`` (inputs/targets already on the model's device) and report MSEs.

    Returns the number of steps, whether the tolerance was reached, the training time and
    the final training / test MSE.
    """
    if stop_criterion not in ("batch", "train_set", "none"):
        raise ValueError("stop_criterion must be 'batch', 'train_set' or 'none'")
    device = x_train.device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)  # Keras: epsilon = 1e-7
    loss_fn = nn.MSELoss()
    n_train = len(x_train)
    curve = []
    reached = False
    sync(device)
    start = time.perf_counter()
    step = 0
    while step < max_iters:
        model.train()
        index = torch.randint(0, n_train, (batch_size,), generator=generator).to(device)
        loss = loss_fn(model(x_train[index]), y_train[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        batch_loss = loss.item()
        if step % check_every == 0:
            curve.append((step, batch_loss))
        if stop_criterion == "batch" and batch_loss < error_tol:
            reached = True
        elif stop_criterion == "train_set" and step % check_every == 0:
            reached = mse(model, x_train, y_train) < error_tol
        if log is not None and step % log_every == 0:
            log(f"    step {step:6d}  batch MSE {batch_loss:.3e}")
        if reached:
            break
    sync(device)
    train_time = time.perf_counter() - start
    return {
        "steps": step,
        "reached_tolerance": reached,
        "train_time_s": train_time,
        "train_mse": mse(model, x_train, y_train),
        "test_mse": mse(model, x_test, y_test),
        "loss_curve": curve,
    }
