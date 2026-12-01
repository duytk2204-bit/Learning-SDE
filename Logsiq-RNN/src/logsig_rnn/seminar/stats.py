"""Summaries over seeds, paired comparisons and Holm's correction."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy import stats as sps


def summary(values: Sequence[float], scale: float = 1e6) -> Dict[str, float]:
    """Mean, sample standard deviation (ddof = 1), standard error, min, median, max (scaled)."""
    v = np.asarray(values, dtype=np.float64) * scale
    n = len(v)
    if n == 0:
        return {"n": 0}
    std = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {"n": n, "mean": float(v.mean()), "std": std, "se": std / np.sqrt(n) if n > 1 else 0.0,
            "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
            "values": [float(x) for x in v]}


def paired_test(values: Sequence[float], baseline: Sequence[float]) -> Dict[str, float]:
    """Ratio of the means and two-sided paired t-test (same seeds) of ``values`` vs ``baseline``."""
    a, b = np.asarray(values, float), np.asarray(baseline, float)
    out = {"ratio": float(a.mean() / b.mean()) if b.mean() != 0 else float("nan")}
    if len(a) >= 2 and len(a) == len(b) and np.std(a - b) > 0:
        out["p"] = float(sps.ttest_rel(a, b).pvalue)
    else:
        out["p"] = float("nan")
    return out


def holm(pvalues: Iterable[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (NaNs are left out and returned as NaN)."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok) == 0:
        return out.tolist()
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out.tolist()


def threshold_onset(levels: Sequence[float], means: Sequence[float], ses: Sequence[float], base_mean: float,
                    base_se: float, rel: float = 0.10, n_se: float = 2.0) -> Optional[float]:
    """Smallest level whose mean exceeds the baseline by more than ``rel`` and by ``n_se`` SE.

    ``SE`` combines the standard errors of the level and of the baseline.
    """
    for lv, m, se in zip(levels, means, ses):
        if lv == 0:
            continue
        combined = np.sqrt(se ** 2 + base_se ** 2)
        if m > (1 + rel) * base_mean and (m - base_mean) > n_se * combined:
            return float(lv)
    return None


def r2_score(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
