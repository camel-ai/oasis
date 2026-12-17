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
import asyncio
import json
import logging
import os
import sqlite3
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from oasis.social_agent.agent import SocialAgent
from oasis.social_agent.agent_graph import AgentGraph
from oasis.social_agent.agents_generator import (generate_agents,
                                                 generate_reddit_agent_graph,
                                                 generate_twitter_agent_graph)
from oasis.social_agent.relationships import (
    Relationship, RelationshipType, TwitterCsvRelationshipSource,
    normalize_and_validate_relationships)
from oasis.social_platform.channel import Channel
from oasis.social_platform.config import Neo4jConfig, UserInfo
from oasis.social_platform.platform import Platform


def _neo4j_vars_set() -> bool:
    return (
        os.getenv("NEO4J_URI") is not None
        and os.getenv("NEO4J_USERNAME") is not None
        and os.getenv("NEO4J_PASSWORD") is not None
    )


def _write_sample_twitter_csv(path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def test_twitter_csv_adapter_normalization_and_malformed_rows(caplog):
    df = pd.DataFrame(
        [
            {"following_agentid_list": "[1, 2, 2]"},
            {"following_agentid_list": "not_a_list"},
            {"following_agentid_list": "[0, 'bad', True]"},
            {"following_agentid_list": float("nan")},
            {"following_agentid_list": "[]"},
        ]
    )
    adapter = TwitterCsvRelationshipSource()
    with caplog.at_level(logging.WARNING):
        raw = adapter.extract_relationships(df)

    # Row 0 -> (0,1), (0,2), (0,2); Row 1 -> skipped; Row 2 -> (2,0)
    assert [(r.source_id, r.target_id) for r in raw] == [
        (0, 1),
        (0, 2),
        (0, 2),
        (2, 0),
    ]
    assert any("malformed" in rec.message for rec in caplog.records)
    assert any("non-integer" in rec.message for rec in caplog.records)


def test_twitter_csv_adapter_missing_column():
    df = pd.DataFrame([{"username": "alice"}])
    assert TwitterCsvRelationshipSource().extract_relationships(df) == []


def test_normalize_and_validate_relationships(caplog):
    raw = [
        Relationship(source_id=0, target_id=2),
        Relationship(source_id=0, target_id=2),  # duplicate
        Relationship(source_id=1, target_id=1),  # self-follow
        Relationship(source_id=0, target_id=99),  # unknown target
        Relationship(source_id=99, target_id=0),  # unknown source
    ]
    with caplog.at_level(logging.WARNING):
        normalized = normalize_and_validate_relationships(raw, {0, 1, 2})

    assert len(normalized) == 1
    assert normalized[0].source_id == 0
    assert normalized[0].target_id == 2
    assert normalized[0].rel_type == RelationshipType.FOLLOW
    assert normalized[0].weight == 1.0


def test_add_edge_raises_on_missing_nodes():
    graph = AgentGraph()
    agent_0 = SocialAgent(
        agent_id=0,
        user_info=UserInfo(name="a0"),
        channel=Channel(),
    )
    graph.add_agent(agent_0)
    with pytest.raises(KeyError):
        graph.add_edge(0, 99)


@pytest.mark.asyncio
async def test_generate_twitter_agent_graph_node_first_and_direction(tmp_path):
    csv_path = tmp_path / "twitter_users.csv"
    # Agent 0 follows agent 2 (forward ref), with duplicate & self-follow
    _write_sample_twitter_csv(
        csv_path,
        [
            {
                "username": "u0",
                "name": "User 0",
                "description": "bio 0",
                "user_char": "char 0",
                "following_agentid_list": "[2, 2, 0]",
                "previous_tweets": "[]",
            },
            {
                "username": "u1",
                "name": "User 1",
                "description": "bio 1",
                "user_char": "char 1",
                "following_agentid_list": "[0, 999]",
                "previous_tweets": "[]",
            },
            {
                "username": "u2",
                "name": "User 2",
                "description": "bio 2",
                "user_char": "char 2",
                "following_agentid_list": "[]",
                "previous_tweets": "[]",
            },
        ],
    )

    graph = await generate_twitter_agent_graph(str(csv_path))
    assert graph.get_num_nodes() == 3
    assert graph.get_num_edges() == 2
    assert set(graph.get_edges()) == {(0, 2), (1, 0)}

    # Runtime follow/unfollow compatibility
    agent_1 = graph.get_agent(1)
    agent_1.perform_agent_graph_action("follow", {"followee_id": 2})
    assert set(graph.get_edges()) == {(0, 2), (1, 0), (1, 2)}
    agent_1.perform_agent_graph_action("unfollow", {"followee_id": 0})
    assert set(graph.get_edges()) == {(0, 2), (1, 2)}


@pytest.mark.asyncio
async def test_generate_agents_graph_and_db_parity(tmp_path):
    csv_path = tmp_path / "twitter_db_users.csv"
    db_path = tmp_path / "test_parity.db"
    _write_sample_twitter_csv(
        csv_path,
        [
            {
                "username": "u0",
                "name": "User 0",
                "description": "bio 0",
                "user_char": "char 0",
                "following_agentid_list": "[2, 2, 0]",
                "previous_tweets": "[]",
            },
            {
                "username": "u1",
                "name": "User 1",
                "description": "bio 1",
                "user_char": "char 1",
                "following_agentid_list": "[0, 999]",
                "previous_tweets": "[]",
            },
            {
                "username": "u2",
                "name": "User 2",
                "description": "bio 2",
                "user_char": "char 2",
                "following_agentid_list": "[]",
                "previous_tweets": "[]",
            },
        ],
    )

    channel = Channel()
    platform = Platform(str(db_path), channel)
    task = asyncio.create_task(platform.running())
    os.environ["SANDBOX_TIME"] = "0"

    graph = await generate_agents(
        agent_info_path=str(csv_path),
        channel=channel,
        model=None,
        start_time=0,
        twitter=platform,
    )
    await channel.write_to_receive_queue((None, None, "exit"))
    await task

    assert graph.get_num_nodes() == 3
    assert set(graph.get_edges()) == {(0, 2), (1, 0)}

    conn = sqlite3.connect(str(db_path))
    try:
        follow_rows = set(
            conn.execute(
                "SELECT follower_id, followee_id FROM follow"
            ).fetchall()
        )
        assert follow_rows == {(0, 2), (1, 0)}

        counters = {
            row[0]: (row[1], row[2])
            for row in conn.execute(
                "SELECT user_id, num_followings, num_followers FROM user"
            ).fetchall()
        }
        assert counters == {
            0: (1, 1),
            1: (1, 0),
            2: (0, 1),
        }
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_pluggable_custom_source_for_reddit_graph(tmp_path):
    json_path = tmp_path / "reddit_users.json"
    json_path.write_text(
        json.dumps(
            [
                {
                    "username": "r0",
                    "bio": "b0",
                    "persona": "p0",
                    "mbti": "INTJ",
                    "gender": "M",
                    "age": 25,
                    "country": "US",
                },
                {
                    "username": "r1",
                    "bio": "b1",
                    "persona": "p1",
                    "mbti": "ENFP",
                    "gender": "F",
                    "age": 28,
                    "country": "UK",
                },
            ]
        )
    )

    # Default Reddit graph has no edges
    default_graph = await generate_reddit_agent_graph(str(json_path))
    assert default_graph.get_num_nodes() == 2
    assert default_graph.get_num_edges() == 0

    class CustomSource:
        def extract_relationships(self, records):
            return [
                Relationship(
                    source_id=0,
                    target_id=1,
                    weight=0.75,
                    attributes={"channel": "custom"},
                )
            ]

    custom_graph = await generate_reddit_agent_graph(
        str(json_path),
        relationship_source=CustomSource(),
    )
    assert custom_graph.get_num_edges() == 1
    assert custom_graph.get_edges() == [(0, 1)]


def test_neo4j_batched_relationship_loading_mocked():
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    with patch(
        "oasis.social_agent.agent_graph.GraphDatabase.driver",
        return_value=mock_driver,
    ):
        graph = AgentGraph(
            backend="neo4j",
            neo4j_config=Neo4jConfig(
                uri="bolt://localhost:7687",
                username="neo4j",
                password="password",
            ),
        )
        for idx in range(3):
            graph.add_agent(
                SocialAgent(
                    agent_id=idx,
                    user_info=UserInfo(name=f"u{idx}"),
                    channel=Channel(),
                )
            )
        mock_session.reset_mock()

        applied = graph.add_relationships(
            [
                Relationship(source_id=0, target_id=2),
                Relationship(source_id=0, target_id=2),  # duplicate
                Relationship(source_id=1, target_id=0),
            ]
        )
        assert applied == 2
        # Single batched write transaction for all unique edges
        assert mock_session.write_transaction.call_count == 1
        _, chunk_arg = mock_session.write_transaction.call_args[0]
        assert chunk_arg == [{"src": 0, "dst": 2}, {"src": 1, "dst": 0}]


@pytest.mark.skipif(
    not _neo4j_vars_set(),
    reason="One or more neo4j env variables are not set",
)
def test_neo4j_and_igraph_parity_live():
    config = Neo4jConfig(
        uri=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )
    ig_graph = AgentGraph(backend="igraph")
    neo_graph = AgentGraph(backend="neo4j", neo4j_config=config)
    neo_graph.reset()

    try:
        for idx in range(3):
            ig_graph.add_agent(
                SocialAgent(
                    agent_id=idx,
                    user_info=UserInfo(name=f"u{idx}"),
                    channel=Channel(),
                )
            )
            neo_graph.add_agent(
                SocialAgent(
                    agent_id=idx,
                    user_info=UserInfo(name=f"u{idx}"),
                    channel=Channel(),
                )
            )
        rels = normalize_and_validate_relationships(
            [
                Relationship(source_id=0, target_id=2),
                Relationship(source_id=0, target_id=2),
                Relationship(source_id=1, target_id=0),
            ],
            {0, 1, 2},
        )
        ig_graph.add_relationships(rels)
        neo_graph.add_relationships(rels)

        assert set(ig_graph.get_edges()) == set(neo_graph.get_edges())
        assert ig_graph.get_num_edges() == neo_graph.get_num_edges() == 2
    finally:
        neo_graph.reset()
        neo_graph.close()
