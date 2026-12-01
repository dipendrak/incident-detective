"""Heuristic baselines to compare against. Each one returns a full ranking."""

from __future__ import annotations

import numpy as np

from diagnose.graph import Graph


def most_upstream(graph: Graph, alarms: np.ndarray) -> list[int]:
    """Blame the alarmed service furthest upstream.

    Failures flow downstream, so the first alarm in topological order is the
    obvious guess. Alarmed services go first, then the silent ones.
    """
    alarmed = [i for i in range(graph.n) if alarms[i]]
    silent = [i for i in range(graph.n) if not alarms[i]]
    return alarmed + silent


def most_alarmed_descendants(graph: Graph, alarms: np.ndarray) -> list[int]:
    """Blame the alarmed service with the most alarms below it.

    A real root should explain a lot of the downstream alarms. Ties go to the
    lower index, and silent services go last.
    """
    desc = graph.descendants()
    score = [sum(bool(alarms[d]) for d in desc[i]) for i in range(graph.n)]
    alarmed = sorted((i for i in range(graph.n) if alarms[i]), key=lambda i: (-score[i], i))
    silent = sorted((i for i in range(graph.n) if not alarms[i]), key=lambda i: (-score[i], i))
    return alarmed + silent


def random_ranking(graph: Graph, rng: np.random.Generator) -> list[int]:
    """Random ranking, just to show chance level."""
    return [int(i) for i in rng.permutation(graph.n)]
