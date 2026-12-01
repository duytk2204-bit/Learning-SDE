"""PT-Logsig-RNN -- Figure 3, Section 3.3 and Appendix D.2 / D.3 of the paper.

    skeleton sequence
      -> Path Transformation Layers (embedding / accumulative / time-incorporated)
      -> Log-Signature (Sequence) Layer
      -> RNN / LSTM / GRU layer
      -> Fully-connected layer -> class probabilities

NTU RGB+D 120 configuration (Table 7)::

    Layer                 Output shape   Description
    Input                 (72, 25, 6)
    Conv2D                (72, 25, 32)   kernel 1 x 1 x 32
    Conv2D                (68, 25, 16)   kernel 5 x 1 x 16
    Conv1D                (68, 40)       kernel 1 x 400 x 40
    Logsig                (32, 820)      M = 2
    Add Starting Points   (32, 860)      starting points of the Conv1D output
    LSTM                  (32, 256)      return sequential output
    Output                120

Chalearn 2013 configuration (Appendix D.3): two Conv2D + one Conv1D (``d' = 30``), dropout
0.3 on the embedding, Accumulative and Time-incorporated layers, log-signature with
``M = 2, N = 4``, LSTM with 128 hidden units followed by dropout 0.5.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
from torch import Tensor, nn

from ..layers import (
    AccumulativeLayer,
    LogSignatureSequence,
    SkeletonEmbedding,
    StartPoints,
    TimeIncorporatedLayer,
)
from .common import keras_style_init_, make_rnn


class PTLogsigRNN(nn.Module):
    """Path-Transformation + Log-Signature + RNN classifier for skeleton sequences.

    Input ``(B, T, J, C)``: ``T`` frames, ``J`` joints, ``C`` coordinates per joint
    (``C = 3`` for one body, ``C = 6`` for the two bodies of NTU RGB+D).
    Output: ``(B, n_classes)`` logits (the soft-max is part of the cross-entropy loss).

    ``use_logsig=False`` removes the Log-Signature Layer and feeds the embedded path
    directly to the RNN: the "PT + LSTM" ablation of Table 3.

    Notes on details that the paper does not spell out and that are taken from the
    authors' released Keras notebooks (they can all be switched off):

    * ``logsig_batchnorm``: batch normalisation of the log-signature sequence before it is
      concatenated with the starting points;
    * the recurrent layer returns its whole output sequence, which is flattened and fed to
      the fully-connected layer (Table 7: "Return sequential output").
    """

    def __init__(
        self,
        n_frames: int,
        n_joints: int,
        in_channels: int,
        n_classes: int,
        # ---- Path Transformation Layers (Section 3.3)
        conv1_filters: int = 32,
        conv2_filters: int = 16,
        conv2_kernel: int = 5,
        conv2_padding: str = "valid",
        embed_dim: int = 40,
        embed_dropout: float = 0.0,
        accumulative: bool = False,
        time_incorporated: bool = False,
        time_position: str = "first",
        pt_order: str = "accumulative_time",
        # ---- Log-Signature (Sequence) Layer (Definition 3.1)
        use_logsig: bool = True,
        logsig_depth: int = 2,
        n_segments: int = 32,
        logsig_mode: str = "brackets",
        add_start_point: bool = True,
        logsig_batchnorm: bool = True,
        # ---- RNN-type layer and fully-connected layer
        rnn_type: str = "lstm",
        rnn_hidden: int = 256,
        rnn_dropout: float = 0.8,
        keras_init: bool = True,
    ) -> None:
        super().__init__()
        if pt_order not in ("accumulative_time", "time_accumulative"):
            raise ValueError("pt_order must be 'accumulative_time' or 'time_accumulative'")
        self.n_frames, self.n_joints, self.in_channels = n_frames, n_joints, in_channels
        self.use_logsig = use_logsig
        self.pt_order = pt_order

        # Path Transformation Layers
        self.embedding = SkeletonEmbedding(
            n_joints, in_channels, conv1_filters, conv2_filters, conv2_kernel, conv2_padding, embed_dim
        )
        self.embed_dropout = nn.Dropout(embed_dropout) if embed_dropout > 0 else nn.Identity()
        self.accumulative = AccumulativeLayer() if accumulative else nn.Identity()
        self.time = TimeIncorporatedLayer(time_position) if time_incorporated else nn.Identity()
        path_dim = embed_dim + (1 if time_incorporated else 0)
        seq_len = self.embedding.out_frames(n_frames)

        if use_logsig:
            # Log-Signature (Sequence) Layer
            self.logsig = LogSignatureSequence(logsig_depth, n_segments, mode=logsig_mode)
            logsig_dim = self.logsig.output_dim(path_dim)
            # Keras BatchNormalization defaults: momentum 0.99, epsilon 1e-3
            self.logsig_bn = nn.BatchNorm1d(logsig_dim, eps=1e-3, momentum=0.01) if logsig_batchnorm else None
            self.start = StartPoints(n_segments) if add_start_point else None
            rnn_input = logsig_dim + (path_dim if add_start_point else 0)
            seq_len = n_segments
        else:
            self.logsig, self.logsig_bn, self.start = None, None, None
            rnn_input = path_dim

        # RNN-type layer -> dropout -> fully-connected layer
        self.rnn = make_rnn(rnn_type, rnn_input, rnn_hidden)
        self.rnn_dropout = nn.Dropout(rnn_dropout) if rnn_dropout > 0 else nn.Identity()
        self.fc = nn.Linear(seq_len * rnn_hidden, n_classes)
        if keras_init:
            keras_style_init_(self)

    # ------------------------------------------------------------------ forward passes
    def path_transform(self, x: Tensor) -> Tensor:
        """Path Transformation Layers: ``(B, T, J, C) -> (B, T', d'[+1])``.

        ``pt_order="accumulative_time"`` (default): embedding -> accumulative ->
        time-incorporated, the order of Figure 3 / Section 3.3 (and of the authors' code).
        ``pt_order="time_accumulative"``: the order in which Appendix D.3 lists the layers
        (the time coordinate is then accumulated as well).
        """
        h = self.embed_dropout(self.embedding(x))
        if self.pt_order == "time_accumulative":
            return self.accumulative(self.time(h))
        return self.time(self.accumulative(h))

    def sequence_features(self, path: Tensor) -> Tensor:
        """Log-signature sequence (+ starting points): ``(B, T', d) -> (B, N, features)``."""
        feats = self.logsig(path)
        if self.logsig_bn is not None:
            feats = self.logsig_bn(feats.transpose(1, 2)).transpose(1, 2)
        if self.start is not None:
            feats = torch.cat([self.start(path), feats], dim=-1)
        return feats

    def forward(self, x: Tensor) -> Tensor:
        path = self.path_transform(x)
        seq = self.sequence_features(path) if self.use_logsig else path
        out, _ = self.rnn(seq)
        return self.fc(self.rnn_dropout(out).flatten(1))

    # ------------------------------------------------------------------ introspection
    @torch.no_grad()
    def layer_shapes(self) -> List[Tuple[str, Tuple[int, ...]]]:
        """Per-sample output shape of every stage (to be compared with Table 7)."""
        was_training = self.training
        self.eval()
        param = next(self.parameters())
        x = torch.zeros(2, self.n_frames, self.n_joints, self.in_channels, device=param.device, dtype=param.dtype)
        shapes: List[Tuple[str, Tuple[int, ...]]] = [("Input", tuple(x.shape[1:]))]
        emb, (h1, h2) = self.embedding(x, return_intermediate=True)
        shapes += [("Conv2D", tuple(h1.shape[1:])), ("Conv2D", tuple(h2.shape[1:])), ("Conv1D", tuple(emb.shape[1:]))]
        path = emb
        stages = [("Accumulative", self.accumulative), ("Time-incorporated", self.time)]
        if self.pt_order == "time_accumulative":
            stages.reverse()
        for name, layer in stages:
            if not isinstance(layer, nn.Identity):
                path = layer(path)
                shapes.append((name, tuple(path.shape[1:])))
        seq = path
        if self.use_logsig:
            seq = self.logsig(path)
            shapes.append(("Logsig", tuple(seq.shape[1:])))
            if self.start is not None:
                seq = torch.cat([self.start(path), seq], dim=-1)
                shapes.append(("Add Starting Points", tuple(seq.shape[1:])))
        out, _ = self.rnn(seq)
        shapes.append((type(self.rnn).__name__, tuple(out.shape[1:])))
        shapes.append(("Output", (self.fc.out_features,)))
        self.train(was_training)
        return shapes


class SkeletonLSTM(nn.Module):
    """Plain recurrent baseline on raw skeleton coordinates.

    ``(B, T, J, C)`` is flattened to ``(B, T, J * C)`` and fed to the RNN; the read-out is
    the same as in :class:`PTLogsigRNN` (output sequence -> dropout -> flatten -> dense) so
    that the comparison isolates the effect of the PT and Log-Signature layers.  This is
    the "LSTM (baseline)" of Table 3 and the ``RNN_0`` of Table 4 (Appendix D.3: "a
    DropOut layer is added to the benchmark RNN_0").
    """

    def __init__(
        self,
        n_frames: int,
        n_joints: int,
        in_channels: int,
        n_classes: int,
        rnn_type: str = "lstm",
        rnn_hidden: int = 256,
        rnn_dropout: float = 0.8,
        keras_init: bool = True,
    ) -> None:
        super().__init__()
        self.rnn = make_rnn(rnn_type, n_joints * in_channels, rnn_hidden)
        self.rnn_dropout = nn.Dropout(rnn_dropout) if rnn_dropout > 0 else nn.Identity()
        self.fc = nn.Linear(n_frames * rnn_hidden, n_classes)
        if keras_init:
            keras_style_init_(self)

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.rnn(x.flatten(2))
        return self.fc(self.rnn_dropout(out).flatten(1))
