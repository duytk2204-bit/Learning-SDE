"""Baselines of Section 5.1 / Appendix D.1 that are not plain :class:`SequenceRNN` models."""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .common import keras_style_init_, make_rnn


class SigOLR:
    """Sig-OLR: ordinary linear regression on the signature of the whole path [20].

    Section 5.1, baseline (2): "the linear model on the signature".  The 62 features of
    Table 2 are the signature of the 2-dimensional path ``(t, W_t)`` truncated at degree 5.
    The model is fitted in closed form by least squares (with an intercept).
    """

    def __init__(self) -> None:
        self.coef: Optional[Tensor] = None
        self.mean: Optional[Tensor] = None
        self.scale: Optional[Tensor] = None

    def _design(self, features: Tensor) -> Tensor:
        # Columns are standardised with the training statistics.  This does not change the
        # least-squares predictor but is essential numerically: signature coordinates of
        # different levels differ by orders of magnitude, and the pure-time coordinates of
        # (t, W_t) are constant across samples (collinear with the intercept).
        z = (features.double().cpu() - self.mean) / self.scale
        return torch.cat([torch.ones(len(z), 1, dtype=torch.float64), z], dim=1)

    def fit(self, features: Tensor, targets: Tensor) -> "SigOLR":
        x = features.double().cpu()
        self.mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True)
        constant = std <= 1e-12 * x.abs().amax(dim=0, keepdim=True).clamp(min=1e-300)
        self.scale = torch.where(constant, torch.ones_like(std), std)
        design = self._design(x)
        y = targets.double().cpu().reshape(len(design), -1)
        # The design matrix is rank deficient by construction: with the time coordinate, the
        # signature coordinates satisfy exact linear (shuffle) relations.  ``gelsd`` returns
        # the minimum-norm solution after discarding singular values below ``rcond``; the
        # features must be kept in double precision for these directions to be recognised.
        self.coef = torch.linalg.lstsq(design, y, rcond=1e-10, driver="gelsd").solution
        return self

    def predict(self, features: Tensor) -> Tensor:
        if self.coef is None:
            raise RuntimeError("call fit() first")
        return self._design(features) @ self.coef


class RNNClassifier(nn.Module):
    """(Bi-)RNN -> temporal average pooling -> Dense/ReLU -> Dropout -> Dense.

    This is the recurrent classifier of the authors' UCI pen-digit notebook
    (``Bidirectional(LSTM(256)) -> GlobalAveragePooling1D -> Dense(512, relu) ->
    Dropout(0.3) -> Dense(10)``); the paper itself does not describe the network used
    for Appendix D.1.  It is used both on log-signature sequences (Logsig-RNN) and on the
    raw / folded raw streams (``RNN_0`` / ``RNN_D``).

    If ``lengths`` is given the padded steps are masked out (packed sequence + masked
    mean); otherwise the zero padding is processed like data, as in the authors' code.
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden: int = 256,
        rnn_type: str = "lstm",
        bidirectional: bool = True,
        mlp_hidden: int = 512,
        dropout: float = 0.3,
        keras_init: bool = True,
    ) -> None:
        super().__init__()
        self.rnn = make_rnn(rnn_type, input_dim, hidden, bidirectional=bidirectional)
        feat = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(feat, mlp_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(mlp_hidden, n_classes)
        )
        if keras_init:
            keras_style_init_(self)

    def forward(self, x: Tensor, lengths: Optional[Tensor] = None) -> Tensor:
        if lengths is None:
            out, _ = self.rnn(x)
            pooled = out.mean(dim=1)
        else:
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.rnn(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
            mask = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]).unsqueeze(-1)
            pooled = (out * mask).sum(dim=1) / lengths.to(x.device).clamp(min=1).unsqueeze(-1)
        return self.head(pooled)
