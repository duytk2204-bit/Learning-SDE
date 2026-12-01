"""Pre-processing shared by the skeleton data sets (Appendix D.3).

"The skeletons are pre-processed by first subtracting the central joint, which is the
average position of all joints in one sample.  Then we normalize the data and sample all
clips to 39 frames by linear interpolation and uniform sampling."
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


def resample_frames(seq: np.ndarray, n_frames: int) -> np.ndarray:
    """Re-sample a clip ``(T, ...)`` to ``n_frames`` frames: linear interpolation evaluated
    at uniformly spaced positions."""
    t = seq.shape[0]
    if t == 0:
        raise ValueError("empty clip")
    if t == 1:
        return np.repeat(seq, n_frames, axis=0)
    pos = np.linspace(0.0, t - 1.0, n_frames)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo).reshape((-1,) + (1,) * (seq.ndim - 1))
    return (1.0 - w) * seq[lo] + w * seq[hi]


def center_clip(seq: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Subtract the central joint = average position of all joints in the clip.

    ``seq`` is ``(T, J, 3)``; ``valid`` optionally marks the ``(T, J)`` entries that hold real
    joints (absent bodies are stored as zeros and must stay zero).
    """
    if valid is None:
        return seq - seq.reshape(-1, seq.shape[-1]).mean(axis=0)
    if not valid.any():
        return seq
    centre = seq[valid].mean(axis=0)
    out = seq.copy()
    out[valid] -= centre
    return out


def scale_clip(seq: np.ndarray, mode: str = "max_abs") -> np.ndarray:
    """Normalise the coordinates of a (centred) clip.

    ``"max_abs"`` divides by the largest absolute coordinate so that the clip lies in
    ``[-1, 1]``; ``"none"`` leaves the data unchanged.  (The paper only says "we normalize
    the data"; the per-clip max-abs scaling is our reading.)
    """
    if mode == "none":
        return seq
    if mode == "max_abs":
        peak = float(np.abs(seq).max())
        return seq / peak if peak > 0 else seq
    raise ValueError(f"unknown normalisation {mode!r}")


def preprocess_clip(seq: np.ndarray, n_frames: int, normalize: str = "max_abs") -> np.ndarray:
    """Centre, normalise and re-sample one single-body clip ``(T, J, 3) -> (n_frames, J, 3)``."""
    out = scale_clip(center_clip(seq.astype(np.float64)), normalize)
    return resample_frames(out, n_frames).astype(np.float32)


def zero_frames(x: Tensor, rate: float, generator: Optional[torch.Generator] = None) -> Tensor:
    """Missing-data test of Table 5: set ``rate`` of the frames of each sample to all-zeros.

    ``x`` is ``(B, T, ...)``; ``round(rate * T)`` frames are chosen uniformly at random,
    independently for every sample.
    """
    b, t = x.shape[:2]
    n_zero = int(round(rate * t))
    if n_zero == 0:
        return x.clone()
    scores = torch.rand(b, t, generator=generator, device="cpu")
    drop = scores.argsort(dim=1)[:, :n_zero].to(x.device)
    mask = torch.ones(b, t, dtype=torch.bool, device=x.device)
    mask.scatter_(1, drop, False)
    return x * mask.view(b, t, *([1] * (x.dim() - 2))).to(x.dtype)
