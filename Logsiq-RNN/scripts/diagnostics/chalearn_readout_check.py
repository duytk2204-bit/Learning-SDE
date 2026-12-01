"""Does the read-out of the baseline LSTM matter for the accuracy on the Chalearn 2013
validation set?

    python -I scripts/diagnostics/chalearn_readout_check.py <training gestures .npz> <validation gestures .npz> [epochs]

The paper does not describe its baseline RNN_0.  RNN_0 of the project feeds the whole output
sequence of the LSTM (39 x 128 values) to the dense layer, like PT-Logsig-RNN does.  Here the
dense layer sees the last output or the mean over time instead, and one variant is a larger
two-layer LSTM; all are trained on all training sessions and tested on the validation set (the
protocol of the paper) with the settings of the other checks.
"""
import os
import sys
import tempfile

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import N_CLASSES, describe, fit_rnn0  # noqa: E402
from logsig_rnn.engine.classification import train_classifier  # noqa: E402


class PooledLSTM(nn.Module):
    """LSTM on the flattened joints; dropout and a dense layer on one vector per clip."""

    def __init__(self, n_inputs: int, hidden: int = 128, layers: int = 1, pool: str = "last", dropout: float = 0.5):
        super().__init__()
        self.rnn = nn.LSTM(n_inputs, hidden, num_layers=layers, batch_first=True)
        self.drop, self.fc, self.pool = nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES), pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x.flatten(2))
        return self.fc(self.drop(out[:, -1] if self.pool == "last" else out.mean(dim=1)))


def fit(model: nn.Module, x_train, y_train, x_test, y_test, epochs: int):
    """Same training settings as ``_common.fit_rnn0``."""
    train = {"x": torch.from_numpy(np.asarray(x_train, dtype=np.float32)), "y": torch.from_numpy(np.asarray(y_train)).long()}
    test = {"x": torch.from_numpy(np.asarray(x_test, dtype=np.float32)), "y": torch.from_numpy(np.asarray(y_test)).long()}
    with tempfile.TemporaryDirectory() as tmp:
        return train_classifier(model, train, test, epochs=epochs, batch_size=120, lr=1e-3, device=torch.device("cpu"),
                                augment=None, lr_plateau=None, early_stopping_patience=None, eval_every=10, seed=0,
                                checkpoint_dir=tmp, log=lambda *a: None, log_every=10 ** 6, eval_batch_size=512)


def main() -> None:
    train, val = np.load(sys.argv[1]), np.load(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    x, y, xv, yv = train["x"], train["y"], val["x"], val["y"]
    n_inputs = x.shape[2] * x.shape[3]
    print(f"all training sessions ({len(y)} gestures) / validation set ({len(yv)} gestures); {epochs} epochs")
    result, _, _ = fit_rnn0(x, y, xv, yv, epochs)
    print(f"RNN_0 of the project (whole output sequence -> dense): {describe(result)}", flush=True)
    for name, kwargs in (("last output -> dense, LSTM(128)", dict(pool="last")),
                         ("mean over time -> dense, LSTM(128)", dict(pool="mean")),
                         ("last output -> dense, 2 x LSTM(256)", dict(pool="last", hidden=256, layers=2))):
        torch.manual_seed(0)
        print(f"{name}: {describe(fit(PooledLSTM(n_inputs, **kwargs), x, y, xv, yv, epochs))}", flush=True)


if __name__ == "__main__":
    main()
