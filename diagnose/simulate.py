"""Simulates incidents for the experiments and the demo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from diagnose.graph import Graph
from diagnose.model import Params, sample_alarms, sample_failures


@dataclass
class Incident:
    """One incident: the true root, who failed, and which alarms fired."""

    root: int
    failures: np.ndarray
    alarms: np.ndarray


def simulate_incident(
    graph: Graph,
    params: Params,
    rng: np.random.Generator,
    root: int | None = None,
) -> Incident:
    """Break a service (random unless `root` is given), spread the failure,
    and draw alarms. The methods only get to see `alarms`."""
    if root is None:
        root = int(rng.integers(0, graph.n))
    failures = sample_failures(graph, params, np.array([root]), rng)
    alarms = sample_alarms(failures, params, rng)
    return Incident(root=root, failures=failures[0], alarms=alarms[0])
