"""Helpers shared by the Chalearn 2013 diagnostics.

The scripts of this folder are not part of the reproduction pipeline: they were written to find
out why the test accuracy on Chalearn 2013 depends so much on which recording sessions are held
out (see the Chalearn section of the README).  Their printed output is kept in
``results/chalearn_checks/``.

They read the downloaded ``*_data.mat`` files or arrays derived from them, so they are meant to
be run in Python's isolated mode: ``python -I scripts/diagnostics/<script>.py ...``.
"""
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from logsig_rnn.engine.classification import train_classifier  # noqa: E402
from logsig_rnn.models import build_skeleton_model  # noqa: E402
from logsig_rnn.utils.config import load_config  # noqa: E402

RNN0_CONFIG = os.path.join(ROOT, "configs", "chalearn2013", "rnn0.yaml")
N_CLASSES = 20


def fit_rnn0(x_train, y_train, x_test, y_test, epochs, eval_every=10):
    """Train the baseline RNN_0 of Table 4 on the CPU and evaluate it on the test clips.

    Seed 0, batch 120, Adam with a constant learning rate of 1e-3, no augmentation: a short,
    fixed recipe for comparing data splits, not the 500-epoch schedule of the tables.
    Returns ``(metrics, model, test batch)``.
    """
    cfg = load_config(RNN0_CONFIG)
    train = {"x": torch.from_numpy(np.asarray(x_train, dtype=np.float32)), "y": torch.from_numpy(np.asarray(y_train)).long()}
    test = {"x": torch.from_numpy(np.asarray(x_test, dtype=np.float32)), "y": torch.from_numpy(np.asarray(y_test)).long()}
    torch.manual_seed(0)
    model = build_skeleton_model(cfg["model"], x_train.shape[1], x_train.shape[2], x_train.shape[3], N_CLASSES)
    with tempfile.TemporaryDirectory() as tmp:
        fit = train_classifier(model, train, test, epochs=epochs, batch_size=120, lr=1e-3, device=torch.device("cpu"),
                               augment=None, lr_plateau=None, early_stopping_patience=None, eval_every=eval_every, seed=0,
                               checkpoint_dir=tmp, log=lambda *a: None, log_every=10 ** 6, eval_batch_size=512)
    return fit, model, test


def describe(fit) -> str:
    return (f"train acc {fit['final_train_acc']:.3f}, test acc {fit['test_acc']:.3f} "
            f"(best over epochs {fit['max_test_acc_over_epochs']:.3f})")
