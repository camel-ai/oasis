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
import pytest

from oasis.social_agent.agent import SocialAgent
from oasis.social_agent.agent_graph import AgentGraph
from oasis.social_agent.agents_generator import generate_reddit_agent_graph
from oasis.social_agent.topology import (TopologyConfig,
                                         TopologyRelationshipSource,
                                         TopologyType, build_follow_graph,
                                         compute_topology_diagnostics)
from oasis.social_platform.channel import Channel
from oasis.social_platform.config import UserInfo


def test_deterministic_seeding_across_topologies():
    for topo in TopologyType:
        cfg_a = TopologyConfig(
            topology=topo,
            seed=123,
            sizes=[10, 10],
            probs=[[0.4, 0.05], [0.05, 0.4]],
        )
        cfg_b = TopologyConfig(
            topology=topo,
            seed=123,
            sizes=[10, 10],
            probs=[[0.4, 0.05], [0.05, 0.4]],
        )
        cfg_other = TopologyConfig(
            topology=topo,
            seed=999,
            sizes=[10, 10],
            probs=[[0.4, 0.05], [0.05, 0.4]],
        )

        map_a = build_follow_graph(agent_ids=list(range(20)), config=cfg_a)
        map_b = build_follow_graph(agent_ids=list(range(20)), config=cfg_b)
        map_other = build_follow_graph(
            agent_ids=list(range(20)),
            config=cfg_other,
        )

        assert map_a == map_b
        assert map_a != map_other


def test_no_self_loops_and_valid_agent_ids():
    agent_ids = [10, 20, 30, 40, 50, 60, 70, 80]
    cfg = TopologyConfig(
        topology=TopologyType.WATTS_STROGATZ,
        k=2,
        p_rewire=0.3,
        seed=42,
    )
    follow_map = build_follow_graph(agent_ids=agent_ids, config=cfg)

    valid_set = set(agent_ids)
    assert set(follow_map.keys()) == valid_set
    for src, targets in follow_map.items():
        assert src not in targets, f"Self-loop detected for agent {src}"
        assert targets.issubset(valid_set)


def test_watts_strogatz_higher_clustering_than_erdos_renyi():
    n = 60
    ws_map = build_follow_graph(
        list(range(n)),
        TopologyConfig(
            topology=TopologyType.WATTS_STROGATZ,
            k=6,
            p_rewire=0.05,
            directed_mode="mutual",
            seed=42,
        ),
    )
    er_map = build_follow_graph(
        list(range(n)),
        TopologyConfig(
            topology=TopologyType.ERDOS_RENYI,
            p_edge=0.10,
            directed_mode="mutual",
            seed=42,
        ),
    )

    ws_diag = compute_topology_diagnostics(ws_map)
    er_diag = compute_topology_diagnostics(er_map)
    assert ws_diag.average_clustering > er_diag.average_clustering


def test_stochastic_block_echo_chamber_structure():
    sizes = [15, 15]
    probs = [
        [0.65, 0.01],
        [0.01, 0.65],
    ]
    follow_map = build_follow_graph(
        list(range(30)),
        TopologyConfig(
            topology=TopologyType.STOCHASTIC_BLOCK,
            sizes=sizes,
            probs=probs,
            seed=7,
        ),
    )
    intra_edges = 0
    inter_edges = 0
    for src, targets in follow_map.items():
        src_block = 0 if src < 15 else 1
        for dst in targets:
            dst_block = 0 if dst < 15 else 1
            if src_block == dst_block:
                intra_edges += 1
            else:
                inter_edges += 1

    assert intra_edges > inter_edges * 3


def test_agent_graph_init_follow_relations_and_clear_existing():
    graph = AgentGraph()
    channel = Channel()
    for idx in range(12):
        graph.add_agent(
            SocialAgent(
                agent_id=idx,
                user_info=UserInfo(name=f"u{idx}"),
                channel=channel,
            )
        )

    follow_map = graph.init_follow_relations(
        topology=TopologyType.BARABASI_ALBERT,
        m=2,
        seed=5,
    )
    expected_edges = {
        (src, dst)
        for src, targets in follow_map.items()
        for dst in targets
    }
    assert graph.get_num_edges() == len(expected_edges)
    assert set(graph.get_edges()) == expected_edges

    # Re-initializing with clear_existing=True replaces previous edges cleanly
    er_map = graph.init_follow_relations(
        TopologyConfig(
            topology=TopologyType.ERDOS_RENYI,
            p_edge=0.25,
            seed=11,
            clear_existing=True,
        )
    )
    er_edges = {
        (src, dst)
        for src, targets in er_map.items()
        for dst in targets
    }
    assert set(graph.get_edges()) == er_edges


@pytest.mark.asyncio
async def test_topology_relationship_source_with_generator(tmp_path):
    import json

    json_path = tmp_path / "reddit_users.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    "username": f"r{i}",
                    "bio": f"b{i}",
                    "persona": f"p{i}",
                    "mbti": "INTJ",
                    "gender": "M",
                    "age": 25,
                    "country": "US",
                }
                for i in range(10)
            ]
        )
    )

    cfg = TopologyConfig(
        topology=TopologyType.WATTS_STROGATZ,
        k=4,
        p_rewire=0.1,
        seed=42,
    )
    graph = await generate_reddit_agent_graph(
        str(json_path),
        relationship_source=TopologyRelationshipSource(cfg),
    )
    assert graph.get_num_nodes() == 10
    assert graph.get_num_edges() > 0


@pytest.mark.parametrize(
    "bad_cfg",
    [
        TopologyConfig(
            topology=TopologyType.WATTS_STROGATZ, k=10, p_rewire=0.2
        ),
        TopologyConfig(
            topology=TopologyType.WATTS_STROGATZ, k=4, p_rewire=1.5
        ),
        TopologyConfig(topology=TopologyType.BARABASI_ALBERT, m=20),
        TopologyConfig(topology=TopologyType.ERDOS_RENYI, p_edge=-0.1),
        TopologyConfig(
            topology=TopologyType.STOCHASTIC_BLOCK,
            sizes=[4, 5],
            probs=[[0.5, 0.1], [0.1, 0.5]],
        ),
    ],
)
def test_invalid_topology_parameters_raise_value_error(
    bad_cfg: TopologyConfig,
):
    with pytest.raises(ValueError):
        build_follow_graph(list(range(8)), bad_cfg)
