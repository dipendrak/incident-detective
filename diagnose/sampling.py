"""Approximate inference with likelihood weighting.

Each sample picks a random root, simulates the cascade from the prior, and
gets weight P(observed alarms | F). The posterior for root r is the share of
the total weight from samples that started at r.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from diagnose.graph import Graph
from diagnose.model import Params, log_alarm_likelihood, sample_failures


@dataclass
class LWResult:
    """Estimated posterior plus the effective sample size."""

    posterior: np.ndarray
    ess: float
    n_samples: int


def likelihood_weighting(
    graph: Graph,
    params: Params,
    alarms: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> LWResult:
    """Estimate P(R | A) using n_samples weighted forward samples."""
    n = graph.n
    roots = rng.integers(0, n, size=n_samples)
    failures = sample_failures(graph, params, roots, rng)
    log_w = log_alarm_likelihood(failures, alarms, params)

    m = np.max(log_w)
    if not np.isfinite(m):
        # every sample has zero weight, so we learn nothing
        return LWResult(np.full(n, 1.0 / n), 0.0, n_samples)
    w = np.exp(log_w - m)  # shift for stability, cancels after normalizing
    posterior = np.bincount(roots, weights=w, minlength=n) / w.sum()
    # ESS: roughly how many "useful" samples we really have (close to
    # n_samples is great, close to 1 is bad)
    ess = float(w.sum() ** 2 / np.sum(w**2))
    return LWResult(posterior, ess, n_samples)
