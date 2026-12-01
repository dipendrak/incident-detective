"""Scoring helpers: rankings, top-k, TV distance and confidence intervals."""

from __future__ import annotations

import numpy as np


def ranking_from_scores(scores: np.ndarray) -> list[int]:
    """Sort services by score, highest first (ties go to lower index)."""
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]


def top_k_hit(ranking: list[int], true_root: int, k: int) -> bool:
    """Is the true root in the top k?"""
    return true_root in ranking[:k]


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between two distributions (0 = same, 1 = disjoint)."""
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def wilson_ci(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for an accuracy. Behaves better than the normal
    interval when accuracy is close to 0 or 1."""
    if trials == 0:
        return 0.0, 1.0
    phat = successes / trials
    denom = 1 + z**2 / trials
    centre = (phat + z**2 / (2 * trials)) / denom
    half = z * np.sqrt(phat * (1 - phat) / trials + z**2 / (4 * trials**2)) / denom
    return float(centre - half), float(centre + half)


def mean_ci(values: np.ndarray, z: float = 1.96) -> tuple[float, float, float]:
    """Mean with a normal-approx 95% interval, returned as (mean, lo, hi)."""
    v = np.asarray(values, dtype=float)
    m = float(v.mean())
    half = z * float(v.std(ddof=1)) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return m, m - half, m + half
