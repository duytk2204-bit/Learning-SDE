"""Truncated tensor-algebra arithmetic for (log-)signatures of piecewise linear paths.

Notation follows the paper (Section 2.2 and Appendix A):

* ``E = R^d`` is the path space and ``T((E))`` the tensor algebra.
* The signature of a linear path with increment ``z`` is ``exp(z)`` (Lemma A.1) and the
  signature of a piecewise linear path is the tensor product of the signatures of its
  linear pieces (Chen's identity, Lemma A.2)::

      S(X) = exp(z_1) (x) exp(z_2) (x) ... (x) exp(z_L)

* The log-signature is ``log(S(X))`` with the tensor logarithm of Definition 2.3.

Storage convention
------------------
An element ``a = (a_0, a_1, ..., a_M)`` of the truncated tensor algebra is stored as the
python list ``[a_1, ..., a_M]``; ``a_k`` is a tensor of shape ``(*batch, d**k)`` holding the
level-``k`` coefficients flattened in lexicographic (C) order, i.e. the coefficient of the
word ``(i_1, ..., i_k)`` (0-based letters) sits at index ``sum_j i_j * d**(k-j)``.
The scalar term ``a_0`` is implicit: 1 for signatures (group-like elements) and 0 for
log-signatures (Lie elements).

Everything is plain differentiable PyTorch, so the back-propagation through the
log-signature (Eq. (10)-(11) of the paper, which the authors implement with
``iisignature.logsigbackprop``) is obtained from autograd.
"""
from __future__ import annotations

from typing import List, Optional

import torch
from torch import Tensor

Levels = List[Tensor]


def outer(a: Tensor, b: Tensor) -> Tensor:
    """Tensor product of two flattened tensors: ``(..., m), (..., n) -> (..., m * n)``."""
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2)


def tensor_exp(z: Tensor, depth: int) -> Levels:
    """Truncated tensor exponential ``exp(z) = sum_k z^{(x)k} / k!`` (Definition A.5).

    This is the signature of the linear path with increment ``z`` (Lemma A.1, Eq. (22)).
    ``z`` has shape ``(*batch, d)``.
    """
    levels = [z]
    for k in range(2, depth + 1):
        levels.append(outer(levels[-1], z / k))
    return levels


def mult_exp(sig: Levels, z: Tensor) -> Levels:
    """Return ``sig (x) exp(z)``: append a linear piece with increment ``z`` to a path.

    Uses the Horner scheme
    ``new_k = sig_k + (sig_{k-1} + (... (sig_1 + z/k) (x) z/(k-1) ...) (x) z/2) (x) z``
    so that level ``k`` costs ``O(d**k)`` operations.
    """
    depth = len(sig)
    scaled = [z / j for j in range(1, depth + 1)]  # scaled[j-1] = z / j
    out: Levels = []
    for k in range(1, depth + 1):
        t = scaled[k - 1]
        for i in range(1, k):
            t = outer(sig[i - 1] + t, scaled[k - i - 1])
        out.append(sig[k - 1] + t)
    return out


def tensor_mult(a: Levels, b: Levels) -> Levels:
    """Tensor product ``a (x) b`` of two group-like elements (implicit scalar term 1).

    ``(a (x) b)_k = a_k + b_k + sum_{i=1}^{k-1} a_i (x) b_{k-i}``  (Chen's identity,
    Theorem A.1, is ``S(X * Y) = S(X) (x) S(Y)``).
    """
    out: Levels = []
    for k in range(1, len(a) + 1):
        acc = a[k - 1] + b[k - 1]
        for i in range(1, k):
            acc = acc + outer(a[i - 1], b[k - i - 1])
        out.append(acc)
    return out


def reduce_product(levels: Levels) -> Levels:
    """Ordered tensor product over the second-to-last axis.

    ``levels[k-1]`` has shape ``(*batch, C, d**k)`` and holds ``C`` group-like elements
    ``g_1, ..., g_C``; the result is ``g_1 (x) g_2 (x) ... (x) g_C`` with shape
    ``(*batch, d**k)``.  A balanced tree is used, so only ``log2(C)`` python-level
    iterations are needed.
    """
    count = levels[0].shape[-2]
    while count > 1:
        half = count // 2
        left = [lv[..., 0 : 2 * half : 2, :] for lv in levels]
        right = [lv[..., 1 : 2 * half : 2, :] for lv in levels]
        prod = tensor_mult(left, right)
        if count % 2 == 1:
            prod = [torch.cat([p, lv[..., -1:, :]], dim=-2) for p, lv in zip(prod, levels)]
        levels = prod
        count = levels[0].shape[-2]
    return [lv.squeeze(-2) for lv in levels]


def _signature_sequential(increments: Tensor, depth: int) -> Levels:
    sig = tensor_exp(increments[..., 0, :], depth)
    for i in range(1, increments.shape[-2]):
        sig = mult_exp(sig, increments[..., i, :])
    return sig


def signature_levels(increments: Tensor, depth: int, chunk_size: Optional[int] = None) -> Levels:
    """Truncated signature (levels 1..``depth``) of a piecewise linear path.

    Parameters
    ----------
    increments:
        ``(*batch, L, d)`` tensor with the ``L`` increments ``x_{t_{i+1}} - x_{t_i}`` of the
        path.  Zero increments are harmless (they do not change the signature), which is
        what allows paths/segments of different lengths to be batched by zero padding.
    depth:
        Truncation degree ``M``.
    chunk_size:
        Long streams are cut into chunks of this many increments whose signatures are
        computed in parallel and then multiplied together (Chen's identity).  ``None``
        picks ``~sqrt(L)`` automatically for ``L > 64`` and no chunking otherwise.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    *batch, length, d = increments.shape
    if length == 0:  # a path made of a single point: the signature is the unit element
        return [increments.new_zeros(*batch, d**k) for k in range(1, depth + 1)]
    if chunk_size is None:
        chunk_size = length if length <= 64 else max(16, int(round(length**0.5)))
    if chunk_size >= length:
        return _signature_sequential(increments, depth)
    n_chunks = -(-length // chunk_size)
    pad = n_chunks * chunk_size - length
    if pad:
        increments = torch.cat([increments, increments.new_zeros(*batch, pad, d)], dim=-2)
    chunks = increments.reshape(*batch, n_chunks, chunk_size, d)
    return reduce_product(_signature_sequential(chunks, depth))


def tensor_log(sig: Levels) -> Levels:
    """Tensor logarithm of a group-like element (Definition 2.3, Eq. (6)).

    ``log(1 + t) = sum_{n>=1} (-1)^{n-1} t^{(x)n} / n`` truncated at ``depth = len(sig)``,
    evaluated with the Horner scheme ``t (x) (1 - t (x) (1/2 - t (x) (1/3 - ...)))``.
    The result is the *expanded* log-signature (coordinates in the tensor algebra).
    """
    depth = len(sig)
    if depth == 1:
        return [sig[0]]
    # r_n = 1/n - t (x) r_{n+1} with r_M = 1/M;  r_n is only needed up to level M - n.
    r0 = 1.0 / depth
    r: Levels = []
    for n in range(depth - 1, 0, -1):
        new_r: Levels = []
        for k in range(1, depth - n + 1):
            acc = sig[k - 1] * r0
            for i in range(1, k):
                acc = acc + outer(sig[i - 1], r[k - i - 1])
            new_r.append(-acc)
        r = new_r
        r0 = 1.0 / n
    # result = t (x) r_1, where r_1 has scalar term 1 and levels 1..M-1
    out: Levels = []
    for k in range(1, depth + 1):
        acc = sig[k - 1] * r0
        for i in range(1, k):
            acc = acc + outer(sig[i - 1], r[k - i - 1])
        out.append(acc)
    return out


def logsignature_levels(increments: Tensor, depth: int, chunk_size: Optional[int] = None) -> Levels:
    """Expanded log-signature ``log(S(X))`` (Definition 2.4) from path increments."""
    return tensor_log(signature_levels(increments, depth, chunk_size))
