"""The five models of the seminar and their training / evaluation.

=============  ============================================================================
``rnn0``       Elman RNN (tanh, 64 units) on the raw stream ``(t, W)`` thinned to ``K`` steps
``lstm0``      the same with an LSTM cell (64 units)
``sig_olr``    least squares on the signature of the whole path, degree 5 (62 features)
``sig_rnn``    LSTM (64 units) on the degree-3 signatures of ``N = 4`` segments, ``(4, 14)``
``logsig_rnn`` LSTM (64 units) on the degree-4 log-signatures of ``N = 4`` segments, ``(4, 8)``
=============  ============================================================================

``sig_olr``, ``sig_rnn`` and ``logsig_rnn`` are the methods of Table 2 exactly as in the
reproduction (``configs/sde/table2.yaml``); the raw-stream baselines read ``(t, W)`` so that
an imputation that overwrites the time channel is visible to them.  Networks are trained with
the protocol of Section 5.1 as implemented in ``engine.regression.train_until_tolerance``:
Adam (learning rate 1e-3, mini-batches of 64), stopping at the first mini-batch with
``MSE < 2e-6`` or after 25 000 steps; the test error is the MSE on the 400 held-out paths.
"""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from ..engine.regression import mse, train_until_tolerance
from ..models import SequenceRNN, SigOLR
from ..utils.misc import seed_everything, sync
from .features import global_signature, raw_inputs, sig_sequence

MODELS: Dict[str, Dict[str, Any]] = {
    "rnn0": {"kind": "raw", "rnn_type": "rnn", "hidden": 64, "steps": 50},
    "lstm0": {"kind": "raw", "rnn_type": "lstm", "hidden": 64, "steps": 50},
    "sig_olr": {"kind": "sig_olr", "depth": 5},
    "sig_rnn": {"kind": "sig", "depth": 3, "n_segments": 4, "rnn_type": "lstm", "hidden": 64},
    "logsig_rnn": {"kind": "logsig", "depth": 4, "n_segments": 4, "rnn_type": "lstm", "hidden": 64},
}

TRAIN: Dict[str, Any] = {"max_iters": 25000, "batch_size": 64, "lr": 1e-3, "error_tol": 2e-6, "stop_criterion": "batch"}

DISPLAY = {"rnn0": "RNN0", "lstm0": "LSTM0", "sig_olr": "Sig-OLR", "sig_rnn": "Sig-RNN", "logsig_rnn": "Logsig-RNN"}


def model_spec(name: str, **overrides) -> Dict[str, Any]:
    base = name.split("@")[0]
    spec = copy.deepcopy(MODELS[base])
    spec.update(overrides)
    return spec


def model_inputs(spec: Dict[str, Any], t_hat: np.ndarray, w_hat: np.ndarray, device: torch.device) -> Tensor:
    kind = spec["kind"]
    if kind == "raw":
        return raw_inputs(t_hat, w_hat, spec["steps"])
    if kind == "sig_olr":
        return global_signature(t_hat, w_hat, spec["depth"], device)
    if kind in ("sig", "logsig"):
        return sig_sequence(t_hat, w_hat, kind, spec["depth"], spec["n_segments"], device)
    raise ValueError(f"unknown model kind {kind!r}")


def is_deterministic(spec: Dict[str, Any]) -> bool:
    return spec["kind"] == "sig_olr"


def fit_evaluate(
    spec: Dict[str, Any],
    x: Tensor,
    y: Tensor,
    n_train: int,
    seed: int,
    device: torch.device,
    extra: Optional[Dict[str, Tuple[Tensor, Tensor]]] = None,
    train_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train on the first ``n_train`` samples, test on the rest; evaluate on extra test sets.

    ``extra`` maps a name to ``(x_test, y_test)`` with the inputs of a modified test set; the
    model trained on ``x`` is evaluated on it without retraining.
    """
    extra = extra or {}
    cfg = dict(TRAIN, **(train_cfg or {}))
    y = y.reshape(-1, 1)
    if is_deterministic(spec):
        start = time.perf_counter()
        model = SigOLR().fit(x[:n_train], y[:n_train])
        fit_time = time.perf_counter() - start
        pred_tr, pred_te = model.predict(x[:n_train]), model.predict(x[n_train:])
        out = {
            "train_mse": float(torch.mean((pred_tr - y[:n_train].double()) ** 2)),
            "test_mse": float(torch.mean((pred_te - y[n_train:].double()) ** 2)),
            "train_time_s": fit_time, "steps": 0, "reached_tolerance": True,
            "test_pred": pred_te.reshape(-1).tolist(),
        }
        out["extra"] = {k: float(torch.mean((model.predict(xe) - ye.reshape(-1, 1).double()) ** 2)) for k, (xe, ye) in extra.items()}
        return out
    seed_everything(seed)
    model = SequenceRNN(x.shape[-1], 1, hidden=spec["hidden"], rnn_type=spec["rnn_type"]).to(device)
    xf, yf = x.float().to(device), y.float().to(device)
    result = train_until_tolerance(
        model, xf[:n_train], yf[:n_train], xf[n_train:], yf[n_train:],
        max_iters=cfg["max_iters"], batch_size=cfg["batch_size"], lr=cfg["lr"],
        error_tol=cfg["error_tol"], stop_criterion=cfg["stop_criterion"], seed=seed,
    )
    result.pop("loss_curve", None)
    model.eval()
    with torch.no_grad():
        result["test_pred"] = model(xf[n_train:]).reshape(-1).cpu().tolist()
    result["extra"] = {k: mse(model, xe.float().to(device), ye.reshape(-1, 1).float().to(device)) for k, (xe, ye) in extra.items()}
    sync(device)
    return result
