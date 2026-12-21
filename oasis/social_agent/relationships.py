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

import ast
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Protocol, runtime_checkable

import pandas as pd

relationship_log = logging.getLogger(name="social.relationships")


class RelationshipType(str, Enum):
    """Supported normalized relationship types."""

    FOLLOW = "FOLLOW"


@dataclass(frozen=True, slots=True)
class Relationship:
    """Backend-independent directed relationship between two agents.

    Direction convention: ``source_id`` (follower) -> ``target_id`` (followee).
    ``weight``, ``timestamp``, and ``attributes`` are reserved for downstream
    social-physics / influence mechanics and future extensions.
    """

    source_id: int
    target_id: int
    rel_type: RelationshipType = RelationshipType.FOLLOW
    weight: float = 1.0
    timestamp: Any = None
    attributes: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RelationshipSource(Protocol):
    """Pluggable adapter interface for extracting raw relationships."""

    def extract_relationships(self, records: Any) -> list[Relationship]:
        """Extract raw directed relationships from a source dataset."""
        ...


class EmptyRelationshipSource:
    """Default no-op relationship source for schemas without follow data."""

    def extract_relationships(self, records: Any) -> list[Relationship]:
        return []


class TwitterCsvRelationshipSource:
    """Adapter that extracts ``FOLLOW`` relationships from Twitter CSV data.

    Reads the ``following_agentid_list`` column from a ``pandas.DataFrame``
    whose row index (0..N-1) corresponds to each agent's ``agent_id``.
    """

    def __init__(self, column_name: str = "following_agentid_list") -> None:
        self.column_name = column_name

    def extract_relationships(self, records: Any) -> list[Relationship]:
        if not isinstance(records, pd.DataFrame):
            raise TypeError(
                "TwitterCsvRelationshipSource expects a pandas.DataFrame, "
                f"got {type(records).__name__}."
            )
        if self.column_name not in records.columns:
            return []

        relationships: list[Relationship] = []
        for agent_id in range(len(records)):
            raw_value = records[self.column_name].iloc[agent_id]
            if raw_value is None or (
                isinstance(raw_value, float) and pd.isna(raw_value)
            ):
                continue

            parsed: Any
            if isinstance(raw_value, str):
                stripped = raw_value.strip()
                if not stripped:
                    continue
                try:
                    parsed = ast.literal_eval(stripped)
                except (ValueError, SyntaxError) as exc:
                    relationship_log.warning(
                        "Skipping malformed %s for agent_id=%s: %s",
                        self.column_name,
                        agent_id,
                        exc,
                    )
                    continue
            else:
                parsed = raw_value

            if isinstance(parsed, (int, bool)):
                relationship_log.warning(
                    "Skipping non-iterable %s value %r for agent_id=%s.",
                    self.column_name,
                    parsed,
                    agent_id,
                )
                continue

            if not isinstance(parsed, (list, tuple, set)):
                relationship_log.warning(
                    "Skipping unsupported %s type %s for agent_id=%s.",
                    self.column_name,
                    type(parsed).__name__,
                    agent_id,
                )
                continue

            for target in parsed:
                if isinstance(target, bool) or not isinstance(target, int):
                    relationship_log.warning(
                        "Skipping non-integer target %r in %s "
                        "(agent_id=%s).",
                        target,
                        self.column_name,
                        agent_id,
                    )
                    continue
                relationships.append(
                    Relationship(
                        source_id=agent_id,
                        target_id=target,
                        rel_type=RelationshipType.FOLLOW,
                    )
                )

        return relationships


def normalize_and_validate_relationships(
    relationships: Iterable[Relationship],
    valid_agent_ids: set[int],
) -> list[Relationship]:
    """Validate against loaded agent IDs, reject self-follows, and deduplicate.

    Preserves first-seen order by ``(rel_type, source_id, target_id)``.
    """
    seen: set[tuple[RelationshipType, int, int]] = set()
    normalized: list[Relationship] = []

    for rel in relationships:
        if rel.source_id not in valid_agent_ids:
            relationship_log.warning(
                "Skipping relationship with unknown source_id=%s "
                "-> target_id=%s.",
                rel.source_id,
                rel.target_id,
            )
            continue
        if rel.target_id not in valid_agent_ids:
            relationship_log.warning(
                "Skipping relationship with unknown target_id=%s "
                "(source_id=%s).",
                rel.target_id,
                rel.source_id,
            )
            continue
        if rel.source_id == rel.target_id:
            relationship_log.warning(
                "Skipping self-follow relationship for agent_id=%s.",
                rel.source_id,
            )
            continue

        key = (rel.rel_type, rel.source_id, rel.target_id)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(rel)

    return normalized
