"""Log-Signature (Sequence) Layer -- Definition 3.1 of the paper.

Given the fine time partition ``D_hat = (t_1, ..., t_n)`` on which the stream is observed
and a coarser partition ``D = (u_0 < u_1 < ... < u_N)`` that is a subset of ``D_hat``, the
layer maps a path ``x in R^{d x n}`` to the sequence ``(l_k)_{k=0}^{N-1}`` with

    l_k = lS_M(x)_{[u_k, u_{k+1}]}                                   (Eq. (9))

the truncated log-signature of degree ``M`` of the (piecewise linearly interpolated) path
over the sub-interval ``[u_k, u_{k+1}]``.  The layer has no trainable weights; gradients
with respect to the input path (Eq. (10)-(11)) are obtained by autograd.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import Tensor, nn

from ..signature import (
    logsig_dim,
    logsignature_from_increments,
    sig_dim,
    signature_from_increments,
)


def segment_boundaries(n_points: int, n_segments: int) -> List[int]:
    """0-based indices ``b_0 = 0 <= b_1 <= ... <= b_N = n_points - 1`` of the partition ``D``.

    Sub-interval ``k`` consists of the points ``b_k, b_k + 1, ..., b_{k+1}`` (consecutive
    sub-intervals share their end point, as ``[u_k, u_{k+1}]`` and ``[u_{k+1}, u_{k+2}]`` do).
    The equally spaced rule is the one of the authors' implementation:
    ``round(linspace(1, n, N + 1)) - 1``.
    """
    if n_points < 1 or n_segments < 1:
        raise ValueError("n_points and n_segments must be positive")
    return [int(round(float(v))) - 1 for v in np.linspace(1, n_points, n_segments + 1)]


def segment_gather_index(n_points: int, n_segments: int) -> Tensor:
    """``(N, L_max + 1)`` index tensor selecting the points of every sub-interval.

    Shorter sub-intervals are padded by repeating their last point, i.e. with zero
    increments, which leaves the (log-)signature unchanged.
    """
    b = segment_boundaries(n_points, n_segments)
    max_len = max(b[k + 1] - b[k] for k in range(n_segments))
    index = torch.empty(n_segments, max_len + 1, dtype=torch.long)
    for k in range(n_segments):
        length = b[k + 1] - b[k] + 1
        index[k, :length] = torch.arange(b[k], b[k + 1] + 1)
        index[k, length:] = b[k + 1]
    return index


class LogSignatureSequence(nn.Module):
    """Log-Signature (Sequence) Layer: ``(B, n, d) -> (B, N, d_ls)``.

    Parameters
    ----------
    depth:
        Degree ``M`` of the truncated log-signature.
    n_segments:
        Number ``N`` of sub-intervals of the coarse partition ``D``.
    mode:
        Coordinates of the log-signature: ``"brackets"`` (Lyndon basis, identical to
        ``iisignature.logsig`` used by the authors), ``"words"`` or ``"expand"``.
    kind:
        ``"logsig"`` (the proposed layer) or ``"sig"`` (signature sequence, used by the
        Sig-RNN baseline of Section 5.1).
    """

    def __init__(
        self,
        depth: int,
        n_segments: int,
        mode: str = "brackets",
        kind: str = "logsig",
        chunk_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if kind not in ("logsig", "sig"):
            raise ValueError("kind must be 'logsig' or 'sig'")
        self.depth = depth
        self.n_segments = n_segments
        self.mode = mode
        self.kind = kind
        self.chunk_size = chunk_size
        self._index_cache: Dict[int, Tensor] = {}

    def output_dim(self, path_dim: int) -> int:
        """Feature dimension ``d_ls`` of one element of the output sequence."""
        if self.kind == "sig" or self.mode == "expand":
            return sig_dim(path_dim, self.depth)
        return logsig_dim(path_dim, self.depth)

    def _index(self, n_points: int, device: torch.device) -> Tensor:
        index = self._index_cache.get(n_points)
        if index is None:
            index = segment_gather_index(n_points, self.n_segments)
            self._index_cache[n_points] = index
        return index.to(device)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 3:
            raise ValueError(f"expected a (batch, time, dim) tensor, got shape {tuple(x.shape)}")
        segments = x[:, self._index(x.shape[1], x.device)]  # (B, N, L_max + 1, d)
        increments = segments[:, :, 1:] - segments[:, :, :-1]
        if self.kind == "sig":
            return signature_from_increments(increments, self.depth, self.chunk_size)
        return logsignature_from_increments(increments, self.depth, self.mode, self.chunk_size)

    def extra_repr(self) -> str:
        return f"depth(M)={self.depth}, n_segments(N)={self.n_segments}, kind={self.kind}, mode={self.mode}"


class StartPoints(nn.Module):
    """Starting point ``x_{u_k}`` of every sub-interval: ``(B, n, d) -> (B, N, d)``.

    The log-signature is translation invariant; Appendix D.2 / Table 7 ("Add Starting
    Points") concatenate the starting frame of each segment to the log-signature sequence.
    """

    def __init__(self, n_segments: int) -> None:
        super().__init__()
        self.n_segments = n_segments

    def forward(self, x: Tensor) -> Tensor:
        b = segment_boundaries(x.shape[1], self.n_segments)[: self.n_segments]
        return x[:, torch.as_tensor(b, device=x.device)]

    def extra_repr(self) -> str:
        return f"n_segments(N)={self.n_segments}"
