"""Real-server tests; opt in with AEROSPIKE_TEST_HOST."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import aerospike
import pytest
from aerospike import exception
from aerospike_helpers.operations import list_operations
from agents import Agent, Runner, TResponseInputItem
from agents.testing import ScriptedModel

from agents_aerospike import AerospikeSession
from tests.helpers import get_text_message

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client() -> Iterator[Any]:
    host = os.environ.get("AEROSPIKE_TEST_HOST")
    if not host:
        pytest.skip("Set AEROSPIKE_TEST_HOST to enable real Aerospike tests")
    config = {
        "hosts": [(host, int(os.environ.get("AEROSPIKE_TEST_PORT", "3000")))],
        "policies": {"max_retries": 3, "key": aerospike.POLICY_KEY_SEND},
    }
    connected = aerospike.client(config).connect()
    try:
        yield connected
    finally:
        connected.close()


@pytest.fixture
def make_session(client: Any) -> Iterator[Callable[..., AerospikeSession]]:
    keys: list[tuple[str, str, str]] = []

    def create(**kwargs: Any) -> AerospikeSession:
        namespace = os.environ.get("AEROSPIKE_TEST_NAMESPACE", "test")
        session = AerospikeSession(
            f"agents-test-{uuid4().hex}", client=client, namespace=namespace, **kwargs
        )
        keys.append(session._key)
        return session

    try:
        yield create
    finally:
        for key in keys:
            try:
                client.remove(key)
            except exception.RecordNotFound:
                pass


async def test_history_and_storage_compatibility(
    make_session: Callable[..., AerospikeSession], client: Any
) -> None:
    session = make_session(set_name="agents_tests", bin_name="history")
    assert await session.get_items() == []
    assert await session.pop_item() is None
    await session.clear_session()
    items: list[TResponseInputItem] = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    await session.add_items(items)
    assert await session.get_items() == items
    assert await session.get_items(limit=1) == items[-1:]
    assert await session.get_items(limit=100) == items
    assert await session.get_items(limit=0) == []
    _, meta, bins = client.get(session._key)
    assert bins == {"history": [json.dumps(item, separators=(",", ":")) for item in items]}
    assert meta["ttl"] == aerospike.TTL_NEVER_EXPIRE

    reopened = AerospikeSession(
        session.session_id,
        client=client,
        namespace=session._namespace,
        set_name="agents_tests",
        bin_name="history",
    )
    assert await reopened.get_items() == items
    assert await reopened.pop_item() == items[-1]
    assert await session.get_items() == items[:1]
    client.put(session._key, {"unrelated": "keep"})
    await reopened.clear_session()
    assert await session.get_items() == []
    assert await session.pop_item() is None
    assert client.get(session._key)[2] == {"history": [], "unrelated": "keep"}


async def test_ttl_and_client_ownership(
    make_session: Callable[..., AerospikeSession], client: Any
) -> None:
    session = make_session(ttl=120)
    await session.add_items([{"role": "user", "content": "expires"}])
    _, meta, _ = client.get(session._key)
    assert 0 < meta["ttl"] <= 120
    await session.close()
    assert await session.ping()
    assert client.is_connected()

    owned = await AerospikeSession.from_config(
        session.session_id,
        config={
            "hosts": [
                (
                    os.environ["AEROSPIKE_TEST_HOST"],
                    int(os.environ.get("AEROSPIKE_TEST_PORT", "3000")),
                )
            ]
        },
        namespace=session._namespace,
    )
    try:
        assert await owned.get_items() == [{"role": "user", "content": "expires"}]
    finally:
        await owned.close()
    with pytest.raises(RuntimeError, match="closed"):
        await owned.get_items()


async def test_corrupt_entries_do_not_hide_history(
    make_session: Callable[..., AerospikeSession], client: Any
) -> None:
    session = make_session()
    items: list[TResponseInputItem] = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    await session.add_items(items)
    malformed = ["{bad-json", "null", "1", "[]", b"\xff", None]
    client.operate(session._key, [list_operations.list_append_items("items", malformed)])
    assert await session.get_items() == items
    assert await session.get_items(limit=2) == items
    assert await session.pop_item() == items[-1]
    assert await session.pop_item() == items[0]
    assert await session.pop_item() is None


@pytest.mark.parametrize("method", ["pop_item", "clear_session"])
@pytest.mark.parametrize("has_empty_list", [False, True], ids=["missing-bin", "empty-list"])
async def test_empty_history_mutation_does_not_touch_record(
    make_session: Callable[..., AerospikeSession], client: Any, method: str, has_empty_list: bool
) -> None:
    session = make_session(ttl=120, bin_name="history")
    bins: dict[str, Any] = {"unrelated": "keep"}
    if has_empty_list:
        bins["history"] = []
    client.put(session._key, bins, {"ttl": 30})
    _, before, _ = client.get(session._key)

    assert await asyncio.wait_for(getattr(session, method)(), timeout=5) is None

    _, meta, stored = client.get(session._key)
    assert stored == bins
    assert meta["gen"] == before["gen"]
    assert 0 < meta["ttl"] <= 30


async def test_unlimited_read_uses_client_read_policy(
    make_session: Callable[..., AerospikeSession], client: Any
) -> None:
    session = make_session()
    item: TResponseInputItem = {"role": "user", "content": "use read policy"}
    await session.add_items([item])
    proxy = Mock(wraps=client)
    # The legacy client uses distinct defaults for reads and operate calls.
    proxy.operate.side_effect = AssertionError("unlimited read must not use the operate policy")
    session._client = proxy
    assert await session.get_items() == [item]


async def test_limited_reads_use_one_tail_request_or_one_fresh_snapshot(
    make_session: Callable[..., AerospikeSession], client: Any
) -> None:
    session = make_session()
    original: list[TResponseInputItem] = [
        {"role": "user", "content": "original"},
        {"role": "assistant", "content": "original reply"},
    ]
    await session.add_items(original)
    proxy = Mock(wraps=client)

    def read_tail(*args: Any, **kwargs: Any) -> Any:
        result = client.operate(*args, **kwargs)
        assert len(result[2]["items"]) == 1
        return result

    proxy.operate.side_effect = read_tail
    session._client = proxy
    assert await session.get_items(limit=1) == original[-1:]
    assert proxy.operate.call_count == 1

    client.operate(session._key, [list_operations.list_append_items("items", ["{bad-json"])])
    replacement: list[TResponseInputItem] = [
        {"role": "user", "content": "discard from result"},
        {"role": "assistant", "content": "replacement"},
        {"role": "user", "content": "newest"},
    ]

    def read_then_replace(*args: Any, **kwargs: Any) -> Any:
        result = client.operate(*args, **kwargs)
        if proxy.operate.call_count == 1:
            client.put(session._key, {"items": [json.dumps(item) for item in replacement]})
        return result

    proxy.operate.reset_mock()
    proxy.operate.side_effect = read_then_replace
    assert await session.get_items(limit=2) == replacement[-2:]
    assert proxy.operate.call_count == 2


async def test_history_operations_report_non_list_storage_bin(
    make_session: Callable[..., AerospikeSession], client: Any
) -> None:
    session = make_session()
    bins = {"items": "not a list", "unrelated": "keep"}
    client.put(session._key, bins)
    item: TResponseInputItem = {"role": "user", "content": "would be appended"}
    for operation in (
        session.get_items,
        lambda: session.get_items(limit=1),
        lambda: session.add_items([item]),
        session.pop_item,
        session.clear_session,
    ):
        with pytest.raises(TypeError, match="^Session bin 'items' must be a list$"):
            await operation()
    assert client.get(session._key)[2] == bins


async def test_async_serialization_hooks_and_custom_decoder_errors(
    make_session: Callable[..., AerospikeSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    session = make_session()
    serialize = session._serialize_item
    deserialize = session._deserialize_item

    async def encode(item: TResponseInputItem) -> str:
        return "custom:" + await serialize(item)

    async def decode(raw: str) -> TResponseInputItem:
        if raw == "decoder error":
            raise ValueError("synthetic decoder error")
        if not raw.startswith("custom:"):
            raise TypeError("invalid custom encoding")
        return await deserialize(raw.removeprefix("custom:"))

    monkeypatch.setattr(session, "_serialize_item", encode)
    monkeypatch.setattr(session, "_deserialize_item", decode)
    item: TResponseInputItem = {"role": "user", "content": "custom item"}
    await session.add_items([item])
    session._client.operate(
        session._key, [list_operations.list_append_items("items", ["invalid encoding"])]
    )
    assert await session.get_items() == [item]
    assert await session.get_items(limit=1) == [item]
    assert await session.pop_item() == item
    session._client.put(session._key, {"items": ["decoder error"]})
    with pytest.raises(ValueError, match="synthetic decoder error"):
        await session.get_items()
    with pytest.raises(ValueError, match="synthetic decoder error"):
        await session.pop_item()
    assert await session.get_items() == []


async def test_mutations_disable_retries_without_discarding_client_policy(
    make_session: Callable[..., AerospikeSession], client: Any
) -> None:
    session = make_session()
    proxy = Mock(wraps=client)
    session._client = proxy
    item: TResponseInputItem = {"role": "user", "content": "keep client policy"}
    await session.add_items([item, item])
    assert await session.pop_item() == item
    await session.clear_session()
    assert [call.kwargs["policy"] for call in proxy.operate.call_args_list] == [
        {"max_retries": 0},
        {"max_retries": 0},
        {"max_retries": 0},
    ]
    # The client's default POLICY_KEY_SEND is still inherited on append.
    assert client.get(session._key)[0][2] == session.session_id


async def test_concurrent_batches_are_atomic_and_isolated(
    make_session: Callable[..., AerospikeSession],
) -> None:
    session = make_session()
    other = make_session()

    async def append_batch(index: int) -> None:
        await session.add_items(
            [
                {"role": "user", "content": f"{index}:a"},
                {"role": "assistant", "content": f"{index}:b"},
            ]
        )

    await asyncio.gather(*(append_batch(index) for index in range(20)))
    items = await session.get_items()
    assert len(items) == 40
    contents = [item.get("content") for item in items]
    assert set(contents) == {f"{index}:{suffix}" for index in range(20) for suffix in ("a", "b")}
    for index in range(0, 40, 2):
        assert contents[index + 1] == str(contents[index]).replace(":a", ":b")
    assert await other.get_items() == []


async def test_failed_batch_preserves_prior_history(
    make_session: Callable[..., AerospikeSession],
    client: Any,
) -> None:
    session = make_session()
    original: list[TResponseInputItem] = [{"role": "user", "content": "keep"}]
    await session.add_items(original)
    config = client.info_all(f"get-config:context=namespace;id={session._namespace}")
    _, response = next(iter(config.values()))
    fields = dict(field.split("=", 1) for field in response.split(";") if "=" in field)
    maximum = int(fields["max-record-size"])
    with pytest.raises(exception.RecordTooBig, match="maximum record size.*No items were appended"):
        await session.add_items(
            [
                {"role": "assistant", "content": "must not be partially appended"},
                {"role": "user", "content": "x" * (maximum + 1024)},
            ]
        )
    assert await session.get_items() == original


async def test_runner_persists_and_reuses_history(
    make_session: Callable[..., AerospikeSession],
) -> None:
    session = make_session()
    model = ScriptedModel()
    agent = Agent(name="Synthetic test agent", model=model)
    model.enqueue([get_text_message("Paris")])
    first = await Runner.run(agent, "What is the capital of France?", session=session)
    assert first.final_output == "Paris"
    model.enqueue([get_text_message("France")])
    second = await Runner.run(agent, "What country is it in?", session=session)
    assert second.final_output == "France"
    assert len(model.calls[-1].input) == 3
    assert model.calls[-1].input[0].get("content") == "What is the capital of France?"
    assert len(await session.get_items()) == 4
