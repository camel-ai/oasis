# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
# Licensed under the Apache License, Version 2.0 (the “License”);
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an “AS IS” BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Sequence

from oasis.social_agent.relationships import Relationship, RelationshipType


class TopologyType(str, Enum):
    """Supported social-physics network topology models."""

    WATTS_STROGATZ = "watts_strogatz"
    BARABASI_ALBERT = "barabasi_albert"
    ERDOS_RENYI = "erdos_renyi"
    STOCHASTIC_BLOCK = "stochastic_block"


DirectedMode = Literal["out_degree", "mutual", "random_directed"]


@dataclass(frozen=True)
class TopologyConfig:
    """Configuration for initializing follow edges from a social-physics topology."""

    topology: TopologyType | str
    directed_mode: DirectedMode = "out_degree"
    seed: int | None = 42
    clear_existing: bool = False

    # Watts-Strogatz parameters: k nearest neighbors, rewiring probability p
    k: int = 4
    p_rewire: float = 0.1

    # Barabasi-Albert parameter: m edges to attach from each new node
    m: int = 2

    # Erdos-Renyi parameter: edge probability p
    p_edge: float = 0.05

    # Stochastic Block Model parameters: group sizes & probability matrix
    sizes: Sequence[int] | None = None
    probs: Sequence[Sequence[float]] | None = None


@dataclass(frozen=True)
class TopologyDiagnostics:
    """Lightweight structural diagnostics for a generated follow graph."""

    node_count: int
    edge_count: int
    directed_density: float
    average_clustering: float


def _coerce_topology_type(topology: TopologyType | str) -> TopologyType:
    if isinstance(topology, TopologyType):
        return topology
    try:
        return TopologyType(topology)
    except ValueError as exc:
        raise ValueError(f"Unsupported topology type: {topology!r}") from exc


def _validate_config(n: int, config: TopologyConfig) -> TopologyType:
    topo = _coerce_topology_type(config.topology)
    if config.directed_mode not in ("out_degree", "mutual", "random_directed"):
        raise ValueError(
            f"Unsupported directed_mode: {config.directed_mode!r}"
        )

    if topo == TopologyType.WATTS_STROGATZ:
        if config.k < 0 or config.k >= n:
            raise ValueError(
                f"Watts-Strogatz k={config.k} must satisfy 0 <= k < n ({n})."
            )
        if not 0.0 <= config.p_rewire <= 1.0:
            raise ValueError(
                f"Watts-Strogatz p_rewire={config.p_rewire} must be in [0, 1]."
            )
    elif topo == TopologyType.BARABASI_ALBERT:
        if config.m < 1 or config.m >= n:
            raise ValueError(
                f"Barabasi-Albert m={config.m} must satisfy 1 <= m < n ({n})."
            )
    elif topo == TopologyType.ERDOS_RENYI:
        if not 0.0 <= config.p_edge <= 1.0:
            raise ValueError(
                f"Erdos-Renyi p_edge={config.p_edge} must be in [0, 1]."
            )
    elif topo == TopologyType.STOCHASTIC_BLOCK:
        if config.sizes is None or config.probs is None:
            raise ValueError(
                "Stochastic Block Model requires both 'sizes' and 'probs'."
            )
        if sum(config.sizes) != n:
            raise ValueError(
                f"Sum of SBM sizes ({sum(config.sizes)}) must equal n ({n})."
            )
        num_blocks = len(config.sizes)
        if len(config.probs) != num_blocks or any(
            len(row) != num_blocks for row in config.probs
        ):
            raise ValueError(
                f"SBM probs must be a {num_blocks}x{num_blocks} matrix."
            )
        for row in config.probs:
            for p in row:
                if not 0.0 <= p <= 1.0:
                    raise ValueError(
                        f"SBM probability {p} must be in [0, 1]."
                    )
    return topo


def _orient_edge(
    u: int,
    v: int,
    directed_mode: DirectedMode,
    rng: random.Random,
    follow_map: dict[int, set[int]],
) -> None:
    if u == v:
        return
    if directed_mode == "out_degree":
        follow_map[u].add(v)
    elif directed_mode == "mutual":
        follow_map[u].add(v)
        follow_map[v].add(u)
    elif directed_mode == "random_directed":
        if rng.random() < 0.5:
            follow_map[u].add(v)
        else:
            follow_map[v].add(u)


def _build_watts_strogatz(
    agent_ids: list[int],
    config: TopologyConfig,
    rng: random.Random,
) -> dict[int, set[int]]:
    n = len(agent_ids)
    follow_map: dict[int, set[int]] = {aid: set() for aid in agent_ids}
    half_k = config.k // 2
    if half_k == 0 or n < 2:
        return follow_map

    # Track undirected ring edges by index for rewiring, keeping directed order
    adj_undirected: list[set[int]] = [set() for _ in range(n)]
    directed_pairs: list[tuple[int, int]] = []
    for i in range(n):
        for offset in range(1, half_k + 1):
            j = (i + offset) % n
            adj_undirected[i].add(j)
            adj_undirected[j].add(i)
            directed_pairs.append((i, j))

    rewired_pairs: list[tuple[int, int]] = []
    for i, j in directed_pairs:
        if rng.random() < config.p_rewire:
            candidates = [
                cand for cand in range(n)
                if cand != i and cand not in adj_undirected[i]
            ]
            if candidates:
                new_j = rng.choice(candidates)
                adj_undirected[i].discard(j)
                adj_undirected[j].discard(i)
                adj_undirected[i].add(new_j)
                adj_undirected[new_j].add(i)
                rewired_pairs.append((i, new_j))
            else:
                rewired_pairs.append((i, j))
        else:
            rewired_pairs.append((i, j))

    for i, j in rewired_pairs:
        _orient_edge(
            agent_ids[i],
            agent_ids[j],
            config.directed_mode,
            rng,
            follow_map,
        )
    return follow_map


def _build_barabasi_albert(
    agent_ids: list[int],
    config: TopologyConfig,
    rng: random.Random,
) -> dict[int, set[int]]:
    n = len(agent_ids)
    m = config.m
    follow_map: dict[int, set[int]] = {aid: set() for aid in agent_ids}

    # Seed with a small connected star/clique of m+1 nodes (or m nodes)
    repeated_nodes: list[int] = []
    for i in range(m):
        for j in range(i + 1, m):
            _orient_edge(
                agent_ids[j],
                agent_ids[i],
                config.directed_mode,
                rng,
                follow_map,
            )
            repeated_nodes.extend([i, j])

    if not repeated_nodes:
        repeated_nodes = list(range(m))

    for new_idx in range(m, n):
        targets: set[int] = set()
        while len(targets) < m:
            chosen = rng.choice(repeated_nodes)
            if chosen != new_idx:
                targets.add(chosen)
        for target_idx in targets:
            # New node follows the existing hub/target in out_degree mode
            _orient_edge(
                agent_ids[new_idx],
                agent_ids[target_idx],
                config.directed_mode,
                rng,
                follow_map,
            )
        repeated_nodes.extend(targets)
        repeated_nodes.extend([new_idx] * m)

    return follow_map


def _build_erdos_renyi(
    agent_ids: list[int],
    config: TopologyConfig,
    rng: random.Random,
) -> dict[int, set[int]]:
    n = len(agent_ids)
    follow_map: dict[int, set[int]] = {aid: set() for aid in agent_ids}

    if config.directed_mode == "out_degree":
        for i in range(n):
            for j in range(n):
                if i != j and rng.random() < config.p_edge:
                    follow_map[agent_ids[i]].add(agent_ids[j])
    else:
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < config.p_edge:
                    _orient_edge(
                        agent_ids[i],
                        agent_ids[j],
                        config.directed_mode,
                        rng,
                        follow_map,
                    )
    return follow_map


def _build_stochastic_block(
    agent_ids: list[int],
    config: TopologyConfig,
    rng: random.Random,
) -> dict[int, set[int]]:
    assert config.sizes is not None and config.probs is not None
    n = len(agent_ids)
    follow_map: dict[int, set[int]] = {aid: set() for aid in agent_ids}

    block_of: list[int] = []
    for block_idx, size in enumerate(config.sizes):
        block_of.extend([block_idx] * size)

    if config.directed_mode == "out_degree":
        for i in range(n):
            bi = block_of[i]
            for j in range(n):
                if i != j:
                    bj = block_of[j]
                    if rng.random() < config.probs[bi][bj]:
                        follow_map[agent_ids[i]].add(agent_ids[j])
    else:
        for i in range(n):
            bi = block_of[i]
            for j in range(i + 1, n):
                bj = block_of[j]
                if rng.random() < config.probs[bi][bj]:
                    _orient_edge(
                        agent_ids[i],
                        agent_ids[j],
                        config.directed_mode,
                        rng,
                        follow_map,
                    )
    return follow_map


def build_follow_graph(
    agent_ids: Sequence[int],
    config: TopologyConfig,
) -> dict[int, set[int]]:
    """Build a deterministic directed follow adjacency map for ``agent_ids``.

    Returns ``{follower_agent_id: set_of_followee_agent_ids}`` with no
    self-loops.
    """
    ordered_ids = list(agent_ids)
    n = len(ordered_ids)
    topo = _validate_config(n, config)
    rng = random.Random(config.seed)

    if topo == TopologyType.WATTS_STROGATZ:
        return _build_watts_strogatz(ordered_ids, config, rng)
    if topo == TopologyType.BARABASI_ALBERT:
        return _build_barabasi_albert(ordered_ids, config, rng)
    if topo == TopologyType.ERDOS_RENYI:
        return _build_erdos_renyi(ordered_ids, config, rng)
    return _build_stochastic_block(ordered_ids, config, rng)


def compute_topology_diagnostics(
    follow_map: dict[int, set[int]],
) -> TopologyDiagnostics:
    """Compute lightweight structural diagnostics for a follow adjacency map."""
    nodes = list(follow_map.keys())
    n = len(nodes)
    edge_count = sum(len(targets) for targets in follow_map.values())
    directed_density = edge_count / (n * (n - 1)) if n > 1 else 0.0

    # Undirected neighbor sets for local clustering coefficient
    undirected: dict[int, set[int]] = {u: set() for u in nodes}
    for u, targets in follow_map.items():
        for v in targets:
            if u != v and v in undirected:
                undirected[u].add(v)
                undirected[v].add(u)

    clustering_sum = 0.0
    for u in nodes:
        neighbors = list(undirected[u])
        deg = len(neighbors)
        if deg < 2:
            continue
        links = 0
        for idx, n1 in enumerate(neighbors):
            for n2 in neighbors[idx + 1:]:
                if n2 in undirected[n1]:
                    links += 1
        clustering_sum += (2.0 * links) / (deg * (deg - 1))

    avg_clustering = clustering_sum / n if n > 0 else 0.0
    return TopologyDiagnostics(
        node_count=n,
        edge_count=edge_count,
        directed_density=directed_density,
        average_clustering=avg_clustering,
    )


class TopologyRelationshipSource:
    """Pluggable ``RelationshipSource`` generating social-physics topologies.

    Expects ``records`` to be either a sequence of ``agent_id`` ints or any
    sized collection (like a ``pandas.DataFrame`` or ``list``) whose length
    defines ``0..N-1`` agent IDs.
    """

    def __init__(self, config: TopologyConfig) -> None:
        self.config = config

    def extract_relationships(self, records: Any) -> list[Relationship]:
        if isinstance(records, Sequence) and all(
            isinstance(x, int) and not isinstance(x, bool) for x in records
        ):
            agent_ids = list(records)
        else:
            agent_ids = list(range(len(records)))

        follow_map = build_follow_graph(agent_ids, self.config)
        return [
            Relationship(
                source_id=src,
                target_id=dst,
                rel_type=RelationshipType.FOLLOW,
                attributes={"topology": _coerce_topology_type(
                    self.config.topology
                ).value},
            )
            for src, targets in follow_map.items()
            for dst in sorted(targets)
        ]
