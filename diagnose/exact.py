"""Exact inference by brute-force enumeration.

P(R = r | A) is proportional to sum over F of P(F | R = r) * P(A | F). We put
all 2^N failure configurations in a matrix and do the sum with numpy. This is
O(N * 2^N), so it only really works up to about N = 16-18.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from diagnose.graph import Graph
from diagnose.model import Params, fail_prob, log_alarm_likelihood, safe_log


@lru_cache(maxsize=4)
def all_configurations(n: int) -> np.ndarray:
    """All 2^n failure patterns as a (2^n, n) bool matrix (row k = k in binary)."""
    codes = np.arange(2**n, dtype=np.int64)[:, None]
    return ((codes >> np.arange(n, dtype=np.int64)) & 1).astype(bool)


def _logsumexp(x: np.ndarray) -> float:
    """log(sum(exp(x))) without overflow. Gives -inf if everything is -inf."""
    m = np.max(x)
    if not np.isfinite(m):
        return float("-inf")
    return float(m + np.log(np.sum(np.exp(x - m))))


def exact_posterior(graph: Graph, params: Params, alarms: np.ndarray) -> np.ndarray:
    """Exact P(R = r | A) for every service r (array of length N).

    Everything is done in log space so small probabilities don't underflow.
    """
    n = graph.n
    f = all_configurations(n)
    # k[s, i] = how many parents of i are failed in pattern s
    k = f.astype(np.int32) @ graph.parent_matrix()
    p = fail_prob(k, params)
    # node_log[s, i] = log P(F_i | parents), assuming i is not the root
    node_log = np.where(f, safe_log(p), safe_log(1.0 - p))
    log_lik = log_alarm_likelihood(f, alarms, params)
    # Keep the finite part and the count of -inf terms separately, so we can
    # take one node's term back out later without hitting inf - inf.
    finite = np.isfinite(node_log)
    finite_sum = np.where(finite, node_log, 0.0).sum(axis=1)
    n_impossible = (~finite).sum(axis=1)

    log_post = np.full(n, -np.inf)
    for r in range(n):
        # If r is the root then F_r = 1 for sure: drop patterns with F_r = 0
        # and swap r's own term for log(1) = 0.
        rows = f[:, r]
        own_finite = finite[rows, r]
        rest_sum = finite_sum[rows] - np.where(own_finite, node_log[rows, r], 0.0)
        rest_impossible = n_impossible[rows] - (~own_finite)
        log_prior_f = np.where(rest_impossible > 0, -np.inf, rest_sum)
        log_post[r] = _logsumexp(log_prior_f + log_lik[rows])  # P(R) is uniform so it cancels

    z = _logsumexp(log_post)
    if not np.isfinite(z):
        # nothing explains the alarms (can only happen with zero noise)
        return np.full(n, 1.0 / n)
    return np.exp(log_post - z)
