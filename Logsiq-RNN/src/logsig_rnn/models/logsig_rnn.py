"""Logsig-RNN network -- Model 3.1 of the paper -- and the plain RNN it builds on.

Model 3.1: given the coarse partition ``D = (u_k)_{k=0}^N``,

1. compute ``(l_k)_{k=0}^{N-1}``, the output of the Log-Signature Layer of degree ``M``;
2. the output layer is ``R_sigma((l_k)_k | Theta)``, an RNN applied to that sequence.

Remark 3.1: for ``M = 1`` the model reduces to an RNN fed with the increments
``x_{u_{k+1}} - x_{u_k}``.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from ..layers import LogSignatureSequence, StartPoints, TimeIncorporatedLayer
from .common import keras_style_init_, make_rnn


class SequenceRNN(nn.Module):
    """Conventional RNN ``R_sigma`` of Eq. (12): recurrent layer + linear output layer.

    ``(B, T, input_dim) -> (B, out_dim)``; the output layer ``q`` is linear and is applied
    to the last hidden state (Keras ``LSTM(units)`` followed by ``Dense``).  Fed with raw
    data this is the baseline ``RNN_0`` of Section 5.1.
    """

    def __init__(
        self,
        input_dim: int,
        out_dim: int = 1,
        hidden: int = 64,
        rnn_type: str = "lstm",
        keras_init: bool = True,
    ) -> None:
        super().__init__()
        self.rnn = make_rnn(rnn_type, input_dim, hidden)
        self.fc = nn.Linear(hidden, out_dim)
        if keras_init:
            keras_style_init_(self)

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])


class LogsigRNN(nn.Module):
    """Logsig-RNN (Model 3.1): Log-Signature (Sequence) Layer -> RNN -> linear output.

    Parameters
    ----------
    path_dim:
        Dimension ``d`` of the input stream.
    out_dim:
        Output dimension.
    depth, n_segments:
        Degree ``M`` of the log-signature and number ``N`` of sub-intervals.
    kind:
        ``"logsig"`` for Logsig-RNN, ``"sig"`` for the Sig-RNN baseline of Section 5.1.
    add_time:
        Prepend the time coordinate before the layer, i.e. use ``X_t = (t, x_t)``.
    add_start_point:
        Concatenate the starting point of each sub-interval to the features.

    Because the Log-Signature Layer has no weights, ``features(x)`` can be computed once
    for a whole dataset and the network trained with ``forward(features, precomputed=True)``;
    this is mathematically identical to end-to-end training and is how the synthetic SDE
    experiment is run (the 50k-step streams never have to be re-processed).
    """

    def __init__(
        self,
        path_dim: int,
        out_dim: int = 1,
        depth: int = 4,
        n_segments: int = 4,
        hidden: int = 64,
        rnn_type: str = "lstm",
        kind: str = "logsig",
        mode: str = "brackets",
        add_time: bool = False,
        add_start_point: bool = False,
        keras_init: bool = True,
    ) -> None:
        super().__init__()
        self.time = TimeIncorporatedLayer("first") if add_time else None
        dim = path_dim + (1 if add_time else 0)
        self.logsig = LogSignatureSequence(depth, n_segments, mode=mode, kind=kind)
        self.start: Optional[StartPoints] = StartPoints(n_segments) if add_start_point else None
        self.feature_dim = self.logsig.output_dim(dim) + (dim if add_start_point else 0)
        self.rnn = SequenceRNN(self.feature_dim, out_dim, hidden, rnn_type, keras_init)

    def features(self, x: Tensor) -> Tensor:
        """``(B, n, d) -> (B, N, feature_dim)``: weight-free part of the network."""
        if self.time is not None:
            x = self.time(x)
        feats = self.logsig(x)
        if self.start is not None:
            feats = torch.cat([self.start(x), feats], dim=-1)
        return feats

    def forward(self, x: Tensor, precomputed: bool = False) -> Tensor:
        return self.rnn(x if precomputed else self.features(x))
