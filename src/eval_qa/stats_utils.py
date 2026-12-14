"""Shared inference helpers: cluster-robust mean tests and Holm family-wise error control."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.stats import t as student_t

from eval_qa.schema import Finding


@dataclass(frozen=True)
class ClusterTest:
    mean: float
    se: float
    p_value: float  # one-sided, H1: mean > 0
    ci95: tuple[float, float]
    n_clusters: int


def cluster_mean_test(
    diffs: Sequence[float], clusters: Sequence[str], min_clusters: int
) -> ClusterTest:
    """One-sided t-test of mean(diffs) > 0 with a cluster-robust (CR1) standard error.

    With fewer than `min_clusters` independent clusters no inference is possible, so the
    test returns p=1 and an unbounded CI rather than a falsely narrow one.
    """
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for d, c in zip(diffs, clusters):
        if not math.isfinite(float(d)):
            continue  # a non-finite gain carries no evidence either way
        sums[c] += float(d)
        counts[c] += 1
    s = np.array(list(sums.values()), dtype=float)
    n_c = np.array([counts[c] for c in sums], dtype=float)
    m = len(s)
    total = float(n_c.sum())
    mean = float(s.sum() / total) if total else 0.0
    if m < max(2, min_clusters):
        return ClusterTest(mean, math.inf, 1.0, (-math.inf, math.inf), m)
    resid = s - mean * n_c
    se = math.sqrt(m / (m - 1) * float(np.sum(resid**2))) / total
    if se <= 1e-15:
        p = 0.0 if mean > 0 else 1.0
        return ClusterTest(mean, 0.0, p, (mean, mean), m)
    p = float(student_t.sf(mean / se, df=m - 1))
    half = float(student_t.ppf(0.975, df=m - 1)) * se
    return ClusterTest(mean, se, p, (mean - half, mean + half), m)


@dataclass
class Candidate:
    """A statistical probe result awaiting family-wise multiple-comparison correction."""

    p_value: float
    effect_ok: bool
    build: Callable[[float], Finding]  # receives the Holm-adjusted p-value


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in input order. NaN p-values count as 1."""
    p_values = [p if math.isfinite(p) else 1.0 for p in p_values]
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    m = len(p_values)
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = min(1.0, max(running, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


def holm_select(candidates: list[Candidate], alpha: float) -> list[Finding]:
    """Keep findings whose Holm-adjusted p <= alpha and whose effect clears its margin."""
    adjusted = holm_adjust([c.p_value for c in candidates])
    return [
        c.build(p_adj)
        for c, p_adj in sorted(zip(candidates, adjusted), key=lambda pair: pair[1])
        if p_adj <= alpha and c.effect_ok
    ]
