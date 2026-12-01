"""Lyndon words and the Lyndon (Hall) basis of the free Lie algebra.

The truncated log-signature lives in the free Lie algebra (Theorem 2.1 / A.5), whose
dimension is given by Witt's formula (Theorem A.6).  The authors compute it with
``iisignature.logsig``, which returns the coordinates in the *Lyndon basis*: the basis
element attached to a Lyndon word ``w`` is the bracketed polynomial ``P_w`` obtained from
the standard factorisation ``w = uv`` (``v`` the longest proper Lyndon suffix) as
``P_w = [P_u, P_v]``, and basis elements are ordered by length, then lexicographically.

Two coordinate systems are provided:

``"brackets"`` (default, what ``iisignature.logsig`` returns)
    the coefficients ``c_w`` such that ``logsig = sum_w c_w P_w``;
``"words"``
    the coefficients of the Lyndon words themselves in the expanded log-signature
    (cheaper: a plain gather).  It is a unitriangular linear re-parametrisation of
    ``"brackets"`` and coincides with it up to degree 2 (and for ``d = 2`` up to degree 4).

Because ``P_w = w + (lexicographically larger words)``, the matrix ``T[u, w] = <P_w, u>``
restricted to Lyndon words is unitriangular, so ``c = T^{-1} x`` where ``x`` are the
``"words"`` coordinates.  ``T`` is block diagonal (brackets preserve the multiset of
letters) and a block only depends on the *ordered multiplicity pattern* of its letters, so
``T^{-1}`` is computed once per pattern on a tiny alphabet and replicated.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

Word = Tuple[int, ...]

_MAX_WORDS = 60_000_000  # safety guard on d**k


# --------------------------------------------------------------------------------------
# dimensions
# --------------------------------------------------------------------------------------
def _mobius(n: int) -> int:
    if n == 1:
        return 1
    result, p, m = 1, 2, n
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            result = -result
        p += 1
    if m > 1:
        result = -result
    return result


def logsig_level_dim(d: int, k: int) -> int:
    """Number of Lyndon words of length ``k`` over ``d`` letters (Witt's formula, Thm A.6)."""
    total = sum(_mobius(q) * d ** (k // q) for q in range(1, k + 1) if k % q == 0)
    return total // k


def logsig_dim(d: int, depth: int) -> int:
    """Dimension of the truncated log-signature of a ``d``-dimensional path."""
    return sum(logsig_level_dim(d, k) for k in range(1, depth + 1))


def sig_dim(d: int, depth: int) -> int:
    """Dimension of the truncated signature (levels 1..depth, without the constant 1)."""
    return sum(d**k for k in range(1, depth + 1))


# --------------------------------------------------------------------------------------
# Lyndon words
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def lyndon_flat_indices(d: int, k: int) -> np.ndarray:
    """Flat indices (base-``d`` numbers) of the Lyndon words of length ``k``, ascending.

    Ascending flat index == lexicographic order for words of equal length.
    A word is Lyndon iff it is strictly smaller than all its proper rotations.
    """
    n = d**k
    if n > _MAX_WORDS:
        raise ValueError(
            f"d**k = {d}**{k} = {n} words is too large; reduce the path dimension "
            "(embedding layer) or the log-signature degree"
        )
    idx = np.arange(n, dtype=np.int64)
    if k == 1:
        return idx
    is_lyndon = np.ones(n, dtype=bool)
    high = d ** (k - 1)
    rot = idx.copy()
    for _ in range(k - 1):
        rot = (rot % high) * d + rot // high  # rotate the word left by one letter
        is_lyndon &= idx < rot
    return idx[is_lyndon]


def _digits(flat: np.ndarray, d: int, k: int) -> np.ndarray:
    """Letters ``(n, k)`` of the words with the given flat indices."""
    out = np.empty((flat.size, k), dtype=np.int64)
    rem = flat.copy()
    for pos in range(k - 1, -1, -1):
        out[:, pos] = rem % d
        rem //= d
    return out


def lyndon_words(d: int, depth: int) -> List[List[Word]]:
    """Lyndon words of length 1..depth (0-based letters), by length then lexicographic."""
    return [
        [tuple(int(a) for a in row) for row in _digits(lyndon_flat_indices(d, k), d, k)]
        for k in range(1, depth + 1)
    ]


# --------------------------------------------------------------------------------------
# bracketing
# --------------------------------------------------------------------------------------
def standard_factorization(word: Word) -> Tuple[Word, Word]:
    """Split a Lyndon word ``w = uv`` with ``v`` its lexicographically smallest proper
    suffix (equivalently its longest proper suffix that is a Lyndon word)."""
    split = min(range(1, len(word)), key=lambda i: word[i:])
    return word[:split], word[split:]


@lru_cache(maxsize=None)
def bracket_expansion(word: Word) -> Dict[Word, int]:
    """Expansion of the Lyndon bracket ``P_w`` in the tensor algebra, ``{word: coefficient}``."""
    if len(word) == 1:
        return {word: 1}
    u, v = standard_factorization(word)
    out: Dict[Word, int] = {}
    for a, ca in bracket_expansion(u).items():
        for b, cb in bracket_expansion(v).items():
            out[a + b] = out.get(a + b, 0) + ca * cb
            out[b + a] = out.get(b + a, 0) - ca * cb
    return {w: c for w, c in out.items() if c != 0}


def bracket_label(word: Word) -> str:
    """Human readable basis element, 1-based letters, e.g. ``(0, 0, 1) -> '[1,[1,2]]'``."""
    if len(word) == 1:
        return str(word[0] + 1)
    u, v = standard_factorization(word)
    return f"[{bracket_label(u)},{bracket_label(v)}]"


def logsig_labels(d: int, depth: int) -> List[str]:
    """Labels of the Lyndon basis in the order used by :func:`logsignature`."""
    return [bracket_label(w) for level in lyndon_words(d, depth) for w in level]


def sig_labels(d: int, depth: int) -> List[str]:
    """Labels ``(i_1,...,i_k)`` (1-based) of the signature coordinates, levels 1..depth."""
    labels = []
    for k in range(1, depth + 1):
        for word in itertools.product(range(1, d + 1), repeat=k):
            labels.append("(" + ",".join(str(a) for a in word) + ")")
    return labels


# --------------------------------------------------------------------------------------
# words -> brackets change of coordinates
# --------------------------------------------------------------------------------------
def _compositions(k: int):
    """All tuples of positive integers summing to ``k``."""
    if k == 0:
        yield ()
        return
    for first in range(1, k + 1):
        for rest in _compositions(k - first):
            yield (first,) + rest


@lru_cache(maxsize=None)
def _pattern_blocks(k: int):
    """Off-diagonal entries of ``T^{-1}`` for every ordered multiplicity pattern of length k.

    Returns a list of ``(r, pattern_digits, entries)`` where ``r`` is the number of distinct
    letters, ``pattern_digits`` is an ``(nb, k)`` array with the Lyndon words of that
    content over the alphabet ``{0..r-1}`` and ``entries`` lists ``(row, col, value)``.
    """
    blocks = []
    for mult in _compositions(k):
        r = len(mult)
        if r == 1:
            continue
        digits = _digits(lyndon_flat_indices(r, k), r, k)
        counts = np.stack([(digits == a).sum(axis=1) for a in range(r)], axis=1)
        digits = digits[np.all(counts == np.asarray(mult), axis=1)]
        if len(digits) <= 1:
            continue
        words = [tuple(int(a) for a in row) for row in digits]
        index = {w: i for i, w in enumerate(words)}
        t = np.zeros((len(words), len(words)))
        for j, w in enumerate(words):
            for u, c in bracket_expansion(w).items():
                i = index.get(u)
                if i is not None:
                    t[i, j] = c
        t_inv = np.rint(np.linalg.inv(t)).astype(np.int64)
        entries = [(int(i), int(j), int(t_inv[i, j])) for i, j in zip(*np.nonzero(t_inv)) if i != j]
        if entries:
            blocks.append((r, digits, entries))
    return blocks


@lru_cache(maxsize=None)
def words_to_brackets_correction(d: int, k: int):
    """Sparse off-diagonal part of ``T^{-1}`` at level ``k`` as ``(rows, cols, vals)``.

    With ``x`` the level-``k`` ``"words"`` coordinates (ordered like
    :func:`lyndon_flat_indices`), the ``"brackets"`` coordinates are
    ``c = x + sum_e vals[e] * x[cols[e]]`` scattered into ``rows[e]``.
    Returns ``None`` when ``T`` is the identity (always the case for ``k <= 2``).
    """
    if k <= 2:
        return None
    lyn = lyndon_flat_indices(d, k)
    powers = d ** np.arange(k - 1, -1, -1, dtype=np.int64)
    rows, cols, vals = [], [], []
    for r, pattern_digits, entries in _pattern_blocks(k):
        if r > d:
            continue
        combos = np.array(list(itertools.combinations(range(d), r)), dtype=np.int64)
        flat = combos[:, pattern_digits] @ powers  # (n_combos, n_block_words)
        pos = np.searchsorted(lyn, flat)
        if not np.array_equal(lyn[pos], flat):  # pragma: no cover - internal consistency
            raise RuntimeError("Lyndon word lookup failed")
        for i, j, v in entries:
            rows.append(pos[:, i])
            cols.append(pos[:, j])
            vals.append(np.full(len(combos), v, dtype=np.float64))
    if not rows:
        return None
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
