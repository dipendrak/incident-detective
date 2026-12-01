"""The Bayesian network itself: parameters, CPTs and forward sampling.

    R    root cause, uniform over the N services (one fault at a time)
    F_i  whether service i failed. F_R = 1, and for everything else it's a
         noisy-OR over failed parents plus a small leak:
         P(F_i = 1 | parents) = 1 - (1 - leak) * (1 - p_prop) ** (#failed parents)
    A_i  alarm on service i: P(A_i = 1 | F_i = 1) = 1 - fn_rate,
         P(A_i = 1 | F_i = 0) = fp_rate
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from diagnose.graph import Graph


@dataclass(frozen=True)
class Params:
    """Model parameters (defaults are the ones used in the paper)."""

    p_prop: float = 0.7
    leak: float = 0.01
    fp_rate: float = 0.05
    fn_rate: float = 0.1


def fail_prob(n_failed_parents: np.ndarray, params: Params) -> np.ndarray:
    """Noisy-OR: chance a non-root service fails given k failed parents.

    Each failed parent independently takes it down with prob p_prop, and the
    leak covers it failing on its own.
    """
    return 1.0 - (1.0 - params.leak) * (1.0 - params.p_prop) ** n_failed_parents


def safe_log(x: np.ndarray) -> np.ndarray:
    """np.log but log(0) = -inf without the warning."""
    with np.errstate(divide="ignore"):
        return np.log(x)


def log_alarm_likelihood(failures: np.ndarray, alarms: np.ndarray, params: Params) -> np.ndarray:
    """log P(A | F) for each row of `failures` (shape (S, N)).

    Alarms are independent given the failures, so this is just a sum of one
    term per service.
    """
    f = failures.astype(bool)
    a = alarms.astype(bool)[None, :]
    p_alarm = np.where(f, 1.0 - params.fn_rate, params.fp_rate)
    p_obs = np.where(a, p_alarm, 1.0 - p_alarm)
    return safe_log(p_obs).sum(axis=1)


def sample_failures(graph: Graph, params: Params, roots: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate the failure cascade for a batch of roots (shape (S,)).

    Goes through services in topological order so parents are always decided
    first. Returns a (S, N) bool array of who failed.
    """
    s = len(roots)
    f = np.zeros((s, graph.n), dtype=bool)
    for i in range(graph.n):
        ps = list(graph.parents[i])
        k = f[:, ps].sum(axis=1) if ps else np.zeros(s, dtype=np.int64)
        knocked_over = rng.random(s) < fail_prob(k, params)
        f[:, i] = (roots == i) | knocked_over
    return f


def sample_alarms(failures: np.ndarray, params: Params, rng: np.random.Generator) -> np.ndarray:
    """Noisy alarms: failed services usually alarm, healthy ones sometimes do."""
    p_alarm = np.where(failures, 1.0 - params.fn_rate, params.fp_rate)
    return rng.random(failures.shape) < p_alarm
