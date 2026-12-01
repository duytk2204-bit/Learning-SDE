"""Functional API: signature and log-signature of batched piecewise linear paths."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from .lyndon import lyndon_flat_indices, words_to_brackets_correction
from .tensor_algebra import Levels, logsignature_levels, signature_levels

LOGSIG_MODES = ("brackets", "words", "expand")

_BASIS_CACHE: Dict[Tuple[int, int, str], list] = {}


def _basis(d: int, depth: int, device: torch.device) -> list:
    """Per-level ``(lyndon_index, correction)`` tensors on ``device`` (cached)."""
    key = (d, depth, str(device))
    cached = _BASIS_CACHE.get(key)
    if cached is None:
        cached = []
        for k in range(1, depth + 1):
            index = torch.as_tensor(lyndon_flat_indices(d, k), dtype=torch.long, device=device)
            corr = words_to_brackets_correction(d, k)
            if corr is not None:
                rows, cols, vals = corr
                corr = (
                    torch.as_tensor(rows, dtype=torch.long, device=device),
                    torch.as_tensor(cols, dtype=torch.long, device=device),
                    torch.as_tensor(vals, dtype=torch.float64, device=device),
                )
            cached.append((index, corr))
        _BASIS_CACHE[key] = cached
    return cached


def project_to_lyndon_basis(levels: Levels, d: int, mode: str = "brackets") -> Tensor:
    """Compress an expanded log-signature to its free-Lie-algebra coordinates.

    ``levels`` is the output of :func:`tensor_log`; the result has shape
    ``(*batch, logsig_dim(d, depth))`` (``mode="brackets"``/``"words"``) or
    ``(*batch, sig_dim(d, depth))`` (``mode="expand"``).
    """
    if mode not in LOGSIG_MODES:
        raise ValueError(f"mode must be one of {LOGSIG_MODES}, got {mode!r}")
    if mode == "expand":
        return torch.cat(levels, dim=-1)
    basis = _basis(d, len(levels), levels[0].device)
    out: List[Tensor] = []
    for level, (index, corr) in zip(levels, basis):
        coords = level.index_select(-1, index)
        if mode == "brackets" and corr is not None:
            rows, cols, vals = corr
            coords = coords.index_add(-1, rows, coords.index_select(-1, cols) * vals.to(coords.dtype))
        out.append(coords)
    return torch.cat(out, dim=-1)


def path_increments(path: Tensor) -> Tensor:
    """``(*batch, n, d) -> (*batch, n - 1, d)`` increments of a discretely sampled path."""
    return path[..., 1:, :] - path[..., :-1, :]


def signature_from_increments(increments: Tensor, depth: int, chunk_size: Optional[int] = None) -> Tensor:
    """Truncated signature ``S_M`` (Definition 2.2), levels 1..M concatenated."""
    return torch.cat(signature_levels(increments, depth, chunk_size), dim=-1)


def logsignature_from_increments(
    increments: Tensor, depth: int, mode: str = "brackets", chunk_size: Optional[int] = None
) -> Tensor:
    """Truncated log-signature ``lS_M`` (Definition 2.4) in the requested coordinates."""
    levels = logsignature_levels(increments, depth, chunk_size)
    return project_to_lyndon_basis(levels, increments.shape[-1], mode)


def signature(path: Tensor, depth: int, chunk_size: Optional[int] = None) -> Tensor:
    """Signature of the piecewise linear interpolation of ``path`` (``(*batch, n, d)``).

    Same convention as ``iisignature.sig``: levels 1..depth, without the leading 1.
    """
    return signature_from_increments(path_increments(path), depth, chunk_size)


def logsignature(path: Tensor, depth: int, mode: str = "brackets", chunk_size: Optional[int] = None) -> Tensor:
    """Log-signature of the piecewise linear interpolation of ``path`` (``(*batch, n, d)``).

    With ``mode="brackets"`` the output matches ``iisignature.logsig`` (Lyndon basis).
    """
    return logsignature_from_increments(path_increments(path), depth, mode, chunk_size)
