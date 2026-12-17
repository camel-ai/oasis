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

from typing import Any, Literal, Sequence

import igraph as ig
from neo4j import GraphDatabase

from oasis.social_agent.agent import SocialAgent
from oasis.social_agent.relationships import Relationship, RelationshipType
from oasis.social_agent.topology import (DirectedMode, TopologyConfig,
                                         TopologyType, build_follow_graph)
from oasis.social_platform.config import Neo4jConfig


class Neo4jHandler:

    def __init__(self, nei4j_config: Neo4jConfig):
        self.driver = GraphDatabase.driver(
            nei4j_config.uri,
            auth=(nei4j_config.username, nei4j_config.password),
        )
        self.driver.verify_connectivity()

    def close(self):
        self.driver.close()

    def create_agent(self, agent_id: int):
        with self.driver.session() as session:
            session.write_transaction(self._create_and_return_agent, agent_id)

    def delete_agent(self, agent_id: int):
        with self.driver.session() as session:
            session.write_transaction(
                self._delete_agent_and_relationships,
                agent_id,
            )

    def get_number_of_nodes(self) -> int:
        with self.driver.session() as session:
            return session.read_transaction(self._get_number_of_nodes)

    def get_number_of_edges(self) -> int:
        with self.driver.session() as session:
            return session.read_transaction(self._get_number_of_edges)

    def add_edge(self, src_agent_id: int, dst_agent_id: int):
        with self.driver.session() as session:
            session.write_transaction(
                self._add_and_return_edge,
                src_agent_id,
                dst_agent_id,
            )

    def add_edges_batch(
        self,
        edges: Sequence[tuple[int, int]],
        batch_size: int = 1000,
    ) -> None:
        """Create ``FOLLOW`` relationships in chunked Neo4j transactions."""
        if not edges:
            return
        with self.driver.session() as session:
            for start in range(0, len(edges), batch_size):
                chunk = [
                    {"src": src, "dst": dst}
                    for src, dst in edges[start:start + batch_size]
                ]
                session.write_transaction(self._add_edges_batch, chunk)

    def remove_edge(self, src_agent_id: int, dst_agent_id: int):
        with self.driver.session() as session:
            session.write_transaction(
                self._remove_and_return_edge,
                src_agent_id,
                dst_agent_id,
            )

    def get_all_nodes(self) -> list[int]:
        with self.driver.session() as session:
            return session.read_transaction(self._get_all_nodes)

    def get_all_edges(self) -> list[tuple[int, int]]:
        with self.driver.session() as session:
            return session.read_transaction(self._get_all_edges)

    def reset_graph(self):
        with self.driver.session() as session:
            session.write_transaction(self._reset_graph)

    def clear_edges(self):
        with self.driver.session() as session:
            session.write_transaction(self._clear_edges)

    @staticmethod
    def _create_and_return_agent(tx: Any, agent_id: int):
        query = """
        CREATE (a:Agent {id: $agent_id})
        RETURN a
        """
        result = tx.run(query, agent_id=agent_id)
        return result.single()

    @staticmethod
    def _delete_agent_and_relationships(tx: Any, agent_id: int):
        query = """
        MATCH (a:Agent {id: $agent_id})
        DETACH DELETE a
        RETURN count(a) AS deleted
        """
        result = tx.run(query, agent_id=agent_id)
        return result.single()

    @staticmethod
    def _add_and_return_edge(tx: Any, src_agent_id: int, dst_agent_id: int):
        query = """
        MATCH (a:Agent {id: $src_agent_id}), (b:Agent {id: $dst_agent_id})
        MERGE (a)-[r:FOLLOW]->(b)
        RETURN r
        """
        result = tx.run(query,
                        src_agent_id=src_agent_id,
                        dst_agent_id=dst_agent_id)
        return result.single()

    @staticmethod
    def _add_edges_batch(tx: Any, edges: list[dict[str, int]]):
        query = """
        UNWIND $edges AS edge
        MATCH (a:Agent {id: edge.src}), (b:Agent {id: edge.dst})
        MERGE (a)-[:FOLLOW]->(b)
        """
        tx.run(query, edges=edges)

    @staticmethod
    def _remove_and_return_edge(tx: Any, src_agent_id: int, dst_agent_id: int):
        query = """
        MATCH (a:Agent {id: $src_agent_id})
        MATCH (b:Agent {id: $dst_agent_id})
        MATCH (a)-[r:FOLLOW]->(b)
        DELETE r
        RETURN count(r) AS deleted
        """
        result = tx.run(query,
                        src_agent_id=src_agent_id,
                        dst_agent_id=dst_agent_id)
        return result.single()

    @staticmethod
    def _get_number_of_nodes(tx: Any) -> int:
        query = """
        MATCH (n)
        RETURN count(n) AS num_nodes
        """
        result = tx.run(query)
        return result.single()["num_nodes"]

    @staticmethod
    def _get_number_of_edges(tx: Any) -> int:
        query = """
        MATCH ()-[r]->()
        RETURN count(r) AS num_edges
        """
        result = tx.run(query)
        return result.single()["num_edges"]

    @staticmethod
    def _get_all_nodes(tx: Any) -> list[int]:
        query = """
        MATCH (a:Agent)
        RETURN a.id AS agent_id
        """
        result = tx.run(query)
        return [record["agent_id"] for record in result]

    @staticmethod
    def _get_all_edges(tx: Any) -> list[tuple[int, int]]:
        query = """
        MATCH (a:Agent)-[r:FOLLOW]->(b:Agent)
        RETURN a.id AS src_agent_id, b.id AS dst_agent_id
        """
        result = tx.run(query)
        return [(record["src_agent_id"], record["dst_agent_id"])
                for record in result]

    @staticmethod
    def _reset_graph(tx: Any):
        query = """
        MATCH (n)
        DETACH DELETE n
        """
        tx.run(query)

    @staticmethod
    def _clear_edges(tx: Any):
        query = """
        MATCH ()-[r:FOLLOW]->()
        DELETE r
        """
        tx.run(query)


class AgentGraph:
    r"""AgentGraph class to manage the social graph of agents."""

    def __init__(
        self,
        backend: Literal["igraph", "neo4j"] = "igraph",
        neo4j_config: Neo4jConfig | None = None,
    ):
        self.backend = backend
        if self.backend == "igraph":
            self.graph = ig.Graph(directed=True)
        else:
            assert neo4j_config is not None
            assert neo4j_config.is_valid()
            self.graph = Neo4jHandler(neo4j_config)
        self.agent_mappings: dict[int, SocialAgent] = {}

    def reset(self):
        if self.backend == "igraph":
            self.graph = ig.Graph(directed=True)
        else:
            self.graph.reset_graph()
        self.agent_mappings: dict[int, SocialAgent] = {}

    def add_agent(self, agent: SocialAgent):
        if self.backend == "igraph":
            self.graph.add_vertex(agent.social_agent_id)
        else:
            self.graph.create_agent(agent.social_agent_id)
        self.agent_mappings[agent.social_agent_id] = agent

    def add_edge(self, agent_id_0: int, agent_id_1: int):
        if agent_id_0 not in self.agent_mappings:
            raise KeyError(
                f"Source agent_id={agent_id_0} is not in AgentGraph."
            )
        if agent_id_1 not in self.agent_mappings:
            raise KeyError(
                f"Target agent_id={agent_id_1} is not in AgentGraph."
            )
        if self.backend == "igraph":
            if not self.graph.are_connected(agent_id_0, agent_id_1):
                self.graph.add_edge(agent_id_0, agent_id_1)
        else:
            self.graph.add_edge(agent_id_0, agent_id_1)

    def add_relationships(self, relationships: Sequence[Relationship]) -> int:
        """Batch-apply normalized relationships to the graph backend.

        Returns the number of unique relationships applied.
        """
        if not relationships:
            return 0

        unique_pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for rel in relationships:
            if rel.rel_type != RelationshipType.FOLLOW:
                raise ValueError(
                    f"Unsupported relationship type: {rel.rel_type}"
                )
            if rel.source_id not in self.agent_mappings:
                raise KeyError(
                    f"Source agent_id={rel.source_id} is not in AgentGraph."
                )
            if rel.target_id not in self.agent_mappings:
                raise KeyError(
                    f"Target agent_id={rel.target_id} is not in AgentGraph."
                )
            pair = (rel.source_id, rel.target_id)
            if pair not in seen:
                seen.add(pair)
                unique_pairs.append(pair)

        if self.backend == "igraph":
            new_pairs = [
                pair for pair in unique_pairs
                if not self.graph.are_connected(pair[0], pair[1])
            ]
            if new_pairs:
                self.graph.add_edges(new_pairs)
            return len(new_pairs)

        self.graph.add_edges_batch(unique_pairs)
        return len(unique_pairs)

    def init_follow_relations(
        self,
        config: TopologyConfig | None = None,
        *,
        topology: TopologyType | str = TopologyType.WATTS_STROGATZ,
        directed_mode: DirectedMode = "out_degree",
        seed: int | None = 42,
        clear_existing: bool = False,
        **kwargs: Any,
    ) -> dict[int, set[int]]:
        """Initialize follow relationships from a social-physics topology.

        Returns a mapping of ``follower_agent_id -> set_of_followee_agent_ids``
        for deterministic inspection and logging.
        """
        cfg = config or TopologyConfig(
            topology=topology,
            directed_mode=directed_mode,
            seed=seed,
            clear_existing=clear_existing,
            **kwargs,
        )
        if cfg.clear_existing:
            if self.backend == "igraph":
                self.graph.delete_edges(self.graph.es)
            else:
                self.graph.clear_edges()

        agent_ids = [agent_id for agent_id, _ in self.get_agents()]
        follow_map = build_follow_graph(agent_ids, cfg)
        relationships = [
            Relationship(
                source_id=src,
                target_id=dst,
                rel_type=RelationshipType.FOLLOW,
            )
            for src, targets in follow_map.items()
            for dst in sorted(targets)
        ]
        self.add_relationships(relationships)
        return follow_map

    def remove_agent(self, agent: SocialAgent):
        if self.backend == "igraph":
            self.graph.delete_vertices(agent.social_agent_id)
        else:
            self.graph.delete_agent(agent.social_agent_id)
        del self.agent_mappings[agent.social_agent_id]

    def remove_edge(self, agent_id_0: int, agent_id_1: int):
        if self.backend == "igraph":
            if self.graph.are_connected(agent_id_0, agent_id_1):
                self.graph.delete_edges([(agent_id_0, agent_id_1)])
        else:
            self.graph.remove_edge(agent_id_0, agent_id_1)

    def get_agent(self, agent_id: int) -> SocialAgent:
        return self.agent_mappings[agent_id]

    def get_agents(
            self,
            agent_ids: list[int] = None) -> list[tuple[int, SocialAgent]]:
        if agent_ids:
            return [(agent_id, self.get_agent(agent_id))
                    for agent_id in agent_ids]
        if self.backend == "igraph":
            return [(node.index, self.agent_mappings[node.index])
                    for node in self.graph.vs]
        else:
            return [(agent_id, self.agent_mappings[agent_id])
                    for agent_id in self.graph.get_all_nodes()]

    def get_edges(self) -> list[tuple[int, int]]:
        if self.backend == "igraph":
            return [(edge.source, edge.target) for edge in self.graph.es]
        else:
            return self.graph.get_all_edges()

    def get_num_nodes(self) -> int:
        if self.backend == "igraph":
            return self.graph.vcount()
        else:
            return self.graph.get_number_of_nodes()

    def get_num_edges(self) -> int:
        if self.backend == "igraph":
            return self.graph.ecount()
        else:
            return self.graph.get_number_of_edges()

    def close(self) -> None:
        if self.backend == "neo4j":
            self.graph.close()

    def visualize(
        self,
        path: str,
        vertex_size: int = 20,
        edge_arrow_size: float = 0.5,
        with_labels: bool = True,
        vertex_color: str = "#f74f1b",
        vertex_frame_width: int = 2,
        width: int = 1000,
        height: int = 1000,
    ):
        if self.backend == "neo4j":
            raise ValueError("Neo4j backend does not support visualization.")
        layout = self.graph.layout("auto")
        if with_labels:
            labels = [node_id for node_id, _ in self.get_agents()]
        else:
            labels = None
        ig.plot(
            self.graph,
            target=path,
            layout=layout,
            vertex_label=labels,
            vertex_size=vertex_size,
            vertex_color=vertex_color,
            edge_arrow_size=edge_arrow_size,
            vertex_frame_width=vertex_frame_width,
            bbox=(width, height),
        )
