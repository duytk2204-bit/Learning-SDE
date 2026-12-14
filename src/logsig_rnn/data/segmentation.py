"""Cut streams into sub-intervals and compute (log-)signature sequences in batches.

The Log-Signature Layer handles regularly shaped batches ``(B, n, d)``.  The helpers here
cover the two other situations met in the experiments -- they rely on the fact that a zero
increment does not change the signature, so sub-paths of different lengths can be padded:

* streams of *variable length* (UCI pen-digits): every stream gets its own equally spaced
  index partition (:func:`pad_segments_by_index`);
* streams observed at *irregular times* (missing data): the stream is embedded as the
  piecewise linear path through its observations and cut at fixed times ``u_k``
  (:func:`pad_segments_by_time`), which is the "functional view" of Section 2.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from ..layers.logsig_layer import segment_boundaries
from ..signature import logsignature_from_increments, signature_from_increments


def pad_segments_by_index(paths: Sequence[np.ndarray], n_segments: int) -> Tuple[np.ndarray, np.ndarray]:
    """Equal index partition of each path into ``n_segments`` sub-paths.

    Parameters
    ----------
    paths: sequence of ``(L_i, d)`` arrays.

    Returns
    -------
    increments: ``(B, N, L_max, d)`` zero-padded increments of every sub-path;
    starts: ``(B, N, d)`` starting point of every sub-path.
    """
    d = paths[0].shape[1]
    bounds = [segment_boundaries(len(p), n_segments) for p in paths]
    max_len = max(max(b[k + 1] - b[k] for k in range(n_segments)) for b in bounds)
    max_len = max(max_len, 1)
    increments = np.zeros((len(paths), n_segments, max_len, d), dtype=np.float64)
    starts = np.zeros((len(paths), n_segments, d), dtype=np.float64)
    for i, (path, b) in enumerate(zip(paths, bounds)):
        diffs = np.diff(path, axis=0)
        for k in range(n_segments):
            starts[i, k] = path[b[k]]
            increments[i, k, : b[k + 1] - b[k]] = diffs[b[k] : b[k + 1]]
    return increments, starts


def pad_segments_by_time(
    times: Sequence[np.ndarray], values: Sequence[np.ndarray], edges: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Cut irregularly sampled paths at the fixed times ``edges = (u_0, ..., u_N)``.

    Each path is the piecewise linear interpolation of its observations ``values[i]``
    (``(L_i, d)``) made at the increasing times ``times[i]`` (``(L_i,)``); interpolated points
    are inserted at the cut times that were not observed.

    Returns ``(increments, starts)`` as :func:`pad_segments_by_index`.
    """
    n_segments = len(edges) - 1
    d = values[0].shape[1]
    pieces: List[List[np.ndarray]] = []
    max_len = 1
    for t, v in zip(times, values):
        cuts = np.stack([np.interp(edges, t, v[:, c]) for c in range(d)], axis=1)  # values at u_k
        segs = []
        for k in range(n_segments):
            inside = (t > edges[k]) & (t < edges[k + 1])
            seg = np.concatenate([cuts[k : k + 1], v[inside], cuts[k + 1 : k + 2]], axis=0)
            segs.append(seg)
            max_len = max(max_len, len(seg) - 1)
        pieces.append(segs)
    increments = np.zeros((len(pieces), n_segments, max_len, d), dtype=np.float64)
    starts = np.zeros((len(pieces), n_segments, d), dtype=np.float64)
    for i, segs in enumerate(pieces):
        for k, seg in enumerate(segs):
            starts[i, k] = seg[0]
            increments[i, k, : len(seg) - 1] = np.diff(seg, axis=0)
    return increments, starts


@torch.no_grad()
def sequence_features(
    increments,
    depth: int,
    kind: str = "logsig",
    mode: str = "brackets",
    batch_size: int = 256,
    device: str = "cpu",
    chunk_size: Optional[int] = None,
) -> Tensor:
    """(Log-)signature of every sub-path: ``(B, N, L, d) -> (B, N, features)`` (float64, CPU)."""
    out = []
    for start in range(0, len(increments), batch_size):
        dz = torch.as_tensor(increments[start : start + batch_size], dtype=torch.float64, device=device)
        if kind == "sig":
            feats = signature_from_increments(dz, depth, chunk_size)
        elif kind == "logsig":
            feats = logsignature_from_increments(dz, depth, mode, chunk_size)
        else:
            raise ValueError("kind must be 'logsig' or 'sig'")
        out.append(feats.cpu())
    return torch.cat(out, dim=0)
