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

import oasis
from oasis import AgentGraph, DefaultPlatformType, Platform


@pytest.fixture
def platform():
    instance = Platform(":memory:", max_rec_post_len=2)
    db = instance.db
    db.executescript("""
        INSERT INTO user (user_id, agent_id) VALUES (4, 4), (17, 17);
        INSERT INTO post (post_id, user_id) VALUES (20, 4), (30, 17);
        INSERT INTO follow (follower_id, followee_id) VALUES (4, 17);
        INSERT INTO rec (user_id, post_id) VALUES (4, 20);
    """)
    yield instance
    db.close()


def cached(platform):
    return platform.db.execute("SELECT user_id, post_id FROM rec").fetchall()


@pytest.mark.asyncio
async def test_followed_posts_replace_previous_cache(platform):
    def recommend(cursor, limit):
        assert limit == 2
        assert cursor.execute("SELECT * FROM rec").fetchall() == [(4, 20)]
        posts = cursor.execute(
            "SELECT post_id FROM post JOIN follow ON user_id = followee_id "
            "WHERE follower_id = ? LIMIT ?", (4, limit))
        return {4: [pid for pid, in posts], 17: [20]}

    env = oasis.make(AgentGraph(), platform, custom_recsys=recommend)
    await env.step({})
    assert sorted(cached(platform)) == [(4, 30), (17, 20)]
    feed = await platform.refresh(4)
    assert [post["post_id"] for post in feed["posts"]] == [30]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(DefaultPlatformType))
async def test_callback_runs_each_step_on_default_platform(kind, tmp_path):
    results = iter([{0: [1]}, {}])
    env = oasis.make(AgentGraph(), kind, str(tmp_path / "simulation.db"),
                     custom_recsys=lambda cursor, limit: next(results))
    await env.reset()
    try:
        await env.platform.sign_up(0, ("alice", "Alice", ""))
        await env.platform.create_post(0, "Hello")
        await env.step({})
        assert cached(env.platform) == [(0, 1)]
        await env.step({})
        assert cached(env.platform) == []
    finally:
        await env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("result, error", [
    (None, TypeError),
    ({4: "20"}, TypeError),
    ({4: [False]}, TypeError),
    ({"4": [20]}, TypeError),
    ({99: [30]}, ValueError),
    ({4: [30], 17: [99]}, ValueError),
    ({4: [20, 20]}, ValueError),
    ({4: [20, 30, 40]}, ValueError),
])
async def test_invalid_result_preserves_cache(platform, result, error):
    env = oasis.make(AgentGraph(), platform,
                     custom_recsys=lambda cursor, limit: result)
    with pytest.raises(error):
        await env.step({})
    assert cached(platform) == [(4, 20)]
    assert not platform.db.in_transaction


@pytest.mark.asyncio
async def test_callback_error_preserves_outer_transaction(platform):
    def fail(cursor, limit):
        cursor.execute("DELETE FROM rec")
        raise RuntimeError("ranking failed")

    env = oasis.make(AgentGraph(), platform, custom_recsys=fail)
    platform.db.execute("INSERT INTO rec VALUES (17, 30)")
    with pytest.raises(RuntimeError, match="ranking failed"):
        await env.step({})
    assert sorted(cached(platform)) == [(4, 20), (17, 30)]
    platform.db.rollback()
    assert cached(platform) == [(4, 20)]


def test_non_callable_rejected_at_construction(platform):
    with pytest.raises(TypeError, match="custom_recsys"):
        oasis.make(AgentGraph(), platform, custom_recsys="reddit")


@pytest.mark.asyncio
async def test_builtin_random_without_override():
    platform = Platform(":memory:", recsys_type="random")
    try:
        env = oasis.make(AgentGraph(), platform)
        await platform.sign_up(0, ("alice", "Alice", ""))
        await platform.create_post(0, "Hello")
        await env.step({})
        assert cached(platform) == [(0, 1)]
    finally:
        platform.db.close()


def test_async_function_rejected_at_construction(platform):
    async def recommend(cursor, limit):
        return {}

    with pytest.raises(TypeError, match="synchronous"):
        oasis.make(AgentGraph(), platform, custom_recsys=recommend)


def test_reusing_a_platform_does_not_keep_the_previous_callback(platform):
    oasis.make(AgentGraph(), platform, custom_recsys=lambda cursor, limit: {})
    env = oasis.make(AgentGraph(), platform)
    assert env.platform.custom_recsys is None
