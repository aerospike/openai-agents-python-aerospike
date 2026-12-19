"""Retained session behavior tests using an in-process fake client."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from aerospike import OP_EXPR_READ
from aerospike.exception import RecordTooBig
from agents import Agent, RunConfig, Runner, SessionSettings, TResponseInputItem
from agents.testing import ScriptedModel

import agents_aerospike.session as aerospike_session_module
from agents_aerospike import AerospikeSession
from tests.helpers import get_text_message

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# In-memory fake aerospike client and CDT list-operation helpers
# ---------------------------------------------------------------------------


class FakeRecordNotFound(Exception):
    pass


class FakeOpNotApplicable(Exception):
    pass


class FakeBinIncompatibleType(Exception):
    pass


_FAKE_TTL_NEVER_EXPIRE = 4294967295
_FAKE_LIST_RETURN_NONE = 0
_FAKE_LIST_RETURN_VALUE = 7


def _fake_list_append_items(bin_name: str, values: list[str]) -> dict[str, Any]:
    return {"op": "list_append_items", "bin": bin_name, "values": values}


def _fake_list_pop_range(bin_name: str, index: int, count: int) -> dict[str, Any]:
    return {"op": "list_pop_range", "bin": bin_name, "index": index, "count": count}


def _fake_list_clear(bin_name: str) -> dict[str, Any]:
    return {"op": "list_clear", "bin": bin_name}


def _fake_list_get_by_index_range(bin_name: str, index: int, return_type: int) -> dict[str, Any]:
    assert return_type == _FAKE_LIST_RETURN_VALUE
    return {"op": "list_get_by_index_range", "bin": bin_name, "index": index}


def _fake_list_get_by_index(bin_name: str, index: int, return_type: int) -> dict[str, Any]:
    assert return_type == _FAKE_LIST_RETURN_NONE
    return {"op": "list_get_by_index", "bin": bin_name, "index": index}


class FakeAerospikeClient:
    """In-memory substitute for aerospike.Client, one record per key."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config
        self._records: dict[Any, dict[str, Any]] = {}
        self._last_write_meta: dict[str, Any] | None = None
        self._closed = False

    def connect(self) -> FakeAerospikeClient:
        return self

    def get(self, key: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        if key not in self._records:
            raise FakeRecordNotFound("record not found")
        return key, {"ttl": _FAKE_TTL_NEVER_EXPIRE, "gen": 1}, dict(self._records[key])

    def select(self, key: Any, bin_names: list[str]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        key, meta, bins = self.get(key)
        return key, meta, {name: bins[name] for name in bin_names if name in bins}

    def operate(
        self,
        key: Any,
        ops: list[dict[str, Any]],
        meta: dict[str, Any] | None = None,
        policy: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        *checks, op = ops
        kind = op["op"]
        bin_name = op["bin"]
        result_bins: dict[str, Any] = {}
        self._last_write_meta = meta

        if kind == "list_append_items":
            record = self._records.setdefault(key, {})
            record.setdefault(bin_name, [])
        if key not in self._records:
            raise FakeRecordNotFound("record not found")
        record = self._records[key]
        if bin_name not in record and any(check["op"] == OP_EXPR_READ for check in checks):
            raise FakeOpNotApplicable("bin not found")
        if bin_name in record:
            values = record[bin_name]
            if not isinstance(values, list):
                raise FakeBinIncompatibleType("bin is not a list")
            for check in checks:
                if check["op"] == OP_EXPR_READ:
                    continue
                assert check["op"] == "list_get_by_index" and check["bin"] == bin_name
                if not -len(values) <= check["index"] < len(values):
                    raise FakeOpNotApplicable("list index out of range")
            if kind == "list_append_items":
                values.extend(op["values"])
                result_bins[bin_name] = len(values)
            elif kind == "list_get_by_index_range":
                result_bins[bin_name] = values[op["index"] :]
            elif kind == "list_pop_range":
                index = op["index"]
                start = index if index >= 0 else max(0, len(values) + index)
                end = start + op["count"]
                result_bins[bin_name] = values[start:end]
                del values[start:end]
            elif kind == "list_clear":
                values.clear()
            else:  # pragma: no cover - defensive
                raise AssertionError(f"unhandled fake op: {kind}")

        return key, {"ttl": _FAKE_TTL_NEVER_EXPIRE, "gen": 1}, result_bins

    def remove(self, key: Any) -> None:
        if key not in self._records:
            raise FakeRecordNotFound("record not found")
        del self._records[key]

    def close(self) -> None:
        self._closed = True

    def is_connected(self) -> bool:
        return not self._closed


@pytest.fixture(autouse=True)
def fake_aerospike(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch only this module's dependencies, restoring them after each test."""
    monkeypatch.setattr(
        aerospike_session_module,
        "aerospike",
        SimpleNamespace(
            client=FakeAerospikeClient,
            LIST_RETURN_NONE=_FAKE_LIST_RETURN_NONE,
            LIST_RETURN_VALUE=_FAKE_LIST_RETURN_VALUE,
            TTL_NEVER_EXPIRE=_FAKE_TTL_NEVER_EXPIRE,
        ),
    )
    monkeypatch.setattr(
        aerospike_session_module,
        "aerospike_exception",
        SimpleNamespace(
            RecordNotFound=FakeRecordNotFound,
            OpNotApplicable=FakeOpNotApplicable,
            BinIncompatibleType=FakeBinIncompatibleType,
            RecordTooBig=RecordTooBig,
        ),
    )
    monkeypatch.setattr(
        aerospike_session_module,
        "list_operations",
        SimpleNamespace(
            list_append_items=_fake_list_append_items,
            list_pop_range=_fake_list_pop_range,
            list_clear=_fake_list_clear,
            list_get_by_index=_fake_list_get_by_index,
            list_get_by_index_range=_fake_list_get_by_index_range,
        ),
    )


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_session(session_id: str = "test-session", **kwargs: Any) -> AerospikeSession:
    client = FakeAerospikeClient()
    return AerospikeSession(
        session_id,
        client=client,
        namespace="test",
        **kwargs,
    )


@pytest.fixture
def session() -> AerospikeSession:
    return _make_session()


@pytest.fixture
def agent() -> Agent:
    return Agent(name="test", model=ScriptedModel())


# ---------------------------------------------------------------------------
# Core CRUD tests
# ---------------------------------------------------------------------------


async def test_add_and_get_items(session: AerospikeSession) -> None:
    """Items added to the session are retrievable in insertion order."""
    items: list[TResponseInputItem] = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    await session.add_items(items)

    retrieved = await session.get_items()
    assert len(retrieved) == 2
    assert retrieved[0].get("content") == "Hello"
    assert retrieved[1].get("content") == "Hi there!"


async def test_add_empty_list_is_noop(session: AerospikeSession) -> None:
    """Adding an empty list must not create a record."""
    await session.add_items([])
    assert await session.get_items() == []
    assert session._key not in session._client._records


async def test_get_items_empty_session(session: AerospikeSession) -> None:
    """Retrieving items from a brand-new session returns an empty list."""
    assert await session.get_items() == []


async def test_pop_item_returns_last(session: AerospikeSession) -> None:
    """pop_item must return and remove the most recently added item."""
    items: list[TResponseInputItem] = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    await session.add_items(items)

    popped = await session.pop_item()
    assert popped is not None
    assert popped.get("content") == "second"

    remaining = await session.get_items()
    assert len(remaining) == 1
    assert remaining[0].get("content") == "first"


async def test_pop_item_empty_session(session: AerospikeSession) -> None:
    """pop_item on a session with no record must return None."""
    assert await session.pop_item() is None


async def test_pop_item_empty_list_after_clear(session: AerospikeSession) -> None:
    """pop_item on an existing but empty list (post-clear) must return None."""
    await session.add_items([{"role": "user", "content": "x"}])
    await session.clear_session()
    assert await session.pop_item() is None


async def test_clear_session(session: AerospikeSession) -> None:
    """clear_session empties the list bin without erroring on a fresh session."""
    await session.add_items([{"role": "user", "content": "x"}])
    await session.clear_session()

    assert await session.get_items() == []

    await session.add_items([{"role": "user", "content": "after clear"}])
    assert len(await session.get_items()) == 1


async def test_clear_session_on_missing_record_is_noop(session: AerospikeSession) -> None:
    """clear_session on a session with no record must not raise."""
    await session.clear_session()
    assert await session.get_items() == []


async def test_multiple_add_calls_accumulate(session: AerospikeSession) -> None:
    """Multiple add_items calls must append rather than overwrite."""
    await session.add_items([{"role": "user", "content": "1"}])
    await session.add_items([{"role": "user", "content": "2"}])
    await session.add_items([{"role": "user", "content": "3"}])

    items = await session.get_items()
    assert [item.get("content") for item in items] == ["1", "2", "3"]


# ---------------------------------------------------------------------------
# Limit handling
# ---------------------------------------------------------------------------


async def test_get_items_with_explicit_limit(session: AerospikeSession) -> None:
    """An explicit limit returns only the latest N items, in order."""
    for i in range(5):
        await session.add_items([{"role": "user", "content": str(i)}])

    items = await session.get_items(limit=2)
    assert [item.get("content") for item in items] == ["3", "4"]


async def test_get_items_limit_zero(session: AerospikeSession) -> None:
    """A limit of zero must return an empty list without touching the server."""
    await session.add_items([{"role": "user", "content": "x"}])
    assert await session.get_items(limit=0) == []


async def test_get_items_limit_exceeds_count(session: AerospikeSession) -> None:
    """A limit larger than the stored history returns everything available."""
    await session.add_items([{"role": "user", "content": "only"}])
    items = await session.get_items(limit=10)
    assert len(items) == 1


async def test_session_settings_limit_used_as_default() -> None:
    """SessionSettings.limit applies when no explicit limit is passed."""
    settings = SessionSettings(limit=2)
    session = _make_session(session_settings=settings)
    assert session.session_settings is settings
    for i in range(4):
        await session.add_items([{"role": "user", "content": str(i)}])

    items = await session.get_items()
    assert [item.get("content") for item in items] == ["2", "3"]


async def test_explicit_limit_overrides_session_settings() -> None:
    """An explicit get_items(limit=...) overrides SessionSettings.limit."""
    session = _make_session(session_settings=SessionSettings(limit=2))
    for i in range(4):
        await session.add_items([{"role": "user", "content": str(i)}])

    items = await session.get_items(limit=1)
    assert [item.get("content") for item in items] == ["3"]


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


async def test_sessions_are_isolated() -> None:
    """Two sessions on the same client must not see each other's history."""
    client = FakeAerospikeClient()
    s1 = AerospikeSession("a", client=client, namespace="test")
    s2 = AerospikeSession("b", client=client, namespace="test")

    await s1.add_items([{"role": "user", "content": "s1"}])
    await s2.add_items([{"role": "user", "content": "s2"}])

    assert [i.get("content") for i in await s1.get_items()] == ["s1"]
    assert [i.get("content") for i in await s2.get_items()] == ["s2"]


async def test_clear_does_not_affect_other_sessions() -> None:
    """Clearing one session must not remove another session's history."""
    client = FakeAerospikeClient()
    s1 = AerospikeSession("a", client=client, namespace="test")
    s2 = AerospikeSession("b", client=client, namespace="test")

    await s1.add_items([{"role": "user", "content": "keep"}])
    await s2.add_items([{"role": "user", "content": "drop"}])

    await s2.clear_session()

    assert [i.get("content") for i in await s1.get_items()] == ["keep"]
    assert await s2.get_items() == []


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


async def test_unicode_content_roundtrip(session: AerospikeSession) -> None:
    """Non-ASCII content must survive a full add/get roundtrip."""
    content = "\u3053\u3093\u306b\u3061\u306f \U0001f389"
    await session.add_items([{"role": "user", "content": content}])
    items = await session.get_items()
    assert items[0].get("content") == content


async def test_json_special_characters(session: AerospikeSession) -> None:
    """Characters requiring JSON escaping must round-trip correctly."""
    content = 'quote"backslash\\newline\ntab\t'
    await session.add_items([{"role": "user", "content": content}])
    items = await session.get_items()
    assert items[0].get("content") == content


async def test_corrupted_item_is_skipped_in_get_items(session: AerospikeSession) -> None:
    """A malformed JSON entry in the list bin must be skipped, not raised."""
    await session.add_items([{"role": "user", "content": "good"}])
    session._client._records[session._key][session._bin_name].append("{not valid json")
    await session.add_items([{"role": "user", "content": "also good"}])

    items = await session.get_items()
    assert [i.get("content") for i in items] == ["good", "also good"]


async def test_pop_item_skips_corrupt_most_recent(session: AerospikeSession) -> None:
    """pop_item must discard a corrupt tail entry and return the next-most-recent item."""
    await session.add_items([{"role": "user", "content": "real"}])
    session._client._records[session._key][session._bin_name].append("{not valid json")

    popped = await session.pop_item()
    assert popped is not None
    assert popped.get("content") == "real"
    assert await session.get_items() == []


async def test_pop_item_returns_none_when_only_corrupt_items_remain(
    session: AerospikeSession,
) -> None:
    """pop_item must return None, not raise, if every remaining entry is corrupt."""
    session._client._records.setdefault(session._key, {})[session._bin_name] = [
        "{bad",
        "{also bad",
    ]
    assert await session.pop_item() is None


async def test_pop_item_uses_overridden_deserialize_item(session: AerospikeSession) -> None:
    """pop_item must route through the overridable _deserialize_item, like get_items."""
    calls: list[str] = []
    original_deserialize = session._deserialize_item

    async def _tracking_deserialize(raw: str) -> Any:
        calls.append(raw)
        return await original_deserialize(raw)

    session._deserialize_item = _tracking_deserialize  # type: ignore[method-assign]

    await session.add_items([{"role": "user", "content": "hi"}])
    popped = await session.pop_item()

    assert popped is not None and popped.get("content") == "hi"
    assert calls == ['{"role":"user","content":"hi"}']


# ---------------------------------------------------------------------------
# TTL
# ---------------------------------------------------------------------------


async def test_default_ttl_never_expires(session: AerospikeSession) -> None:
    """Without an explicit ttl, writes must use TTL_NEVER_EXPIRE."""
    await session.add_items([{"role": "user", "content": "x"}])
    fake_client: FakeAerospikeClient = session._client
    assert fake_client._last_write_meta == {"ttl": _FAKE_TTL_NEVER_EXPIRE}


async def test_explicit_ttl_is_forwarded() -> None:
    """An explicit ttl= must be forwarded on every write."""
    session = _make_session(ttl=3600)
    await session.add_items([{"role": "user", "content": "x"}])
    fake_client: FakeAerospikeClient = session._client
    assert fake_client._last_write_meta == {"ttl": 3600}


async def test_explicit_ttl_is_forwarded_on_pop_item() -> None:
    """pop_item() must forward ttl= like add_items(), not fall back to the default."""
    session = _make_session(ttl=3600)
    await session.add_items([{"role": "user", "content": "x"}])
    await session.pop_item()
    fake_client: FakeAerospikeClient = session._client
    assert fake_client._last_write_meta == {"ttl": 3600}


async def test_explicit_ttl_is_forwarded_on_clear_session() -> None:
    """clear_session() must forward ttl= like add_items(), not fall back to the default."""
    session = _make_session(ttl=3600)
    await session.add_items([{"role": "user", "content": "x"}])
    await session.clear_session()
    fake_client: FakeAerospikeClient = session._client
    assert fake_client._last_write_meta == {"ttl": 3600}


# ---------------------------------------------------------------------------
# Connectivity and lifecycle
# ---------------------------------------------------------------------------


async def test_ping_success(session: AerospikeSession) -> None:
    """ping() must return True for a connected client."""
    assert await session.ping() is True


async def test_ping_failure(session: AerospikeSession) -> None:
    """ping() must return False when checking connectivity raises."""
    session._client.is_connected = lambda: (_ for _ in ()).throw(ConnectionError("down"))
    assert await session.ping() is False


async def test_close_external_client_not_closed() -> None:
    """close() must NOT close a client that was injected externally."""
    client = FakeAerospikeClient()
    s = AerospikeSession("x", client=client, namespace="test")
    assert s._owns_client is False

    await s.close()
    assert not client._closed


async def test_close_owned_client_is_closed() -> None:
    """close() must close a client created by from_config."""
    fake_client = FakeAerospikeClient()
    with patch.object(
        aerospike_session_module.aerospike,  # type: ignore[attr-defined]
        "client",
        return_value=fake_client,
    ):
        s = await AerospikeSession.from_config("owned", config={"hosts": []}, namespace="test")
        assert s._owns_client is True

        await s.close()
        assert fake_client._closed


async def _make_owned_session(session_id: str = "owned") -> AerospikeSession:
    with patch.object(
        aerospike_session_module.aerospike,  # type: ignore[attr-defined]
        "client",
        return_value=FakeAerospikeClient(),
    ):
        return await AerospikeSession.from_config(
            session_id, config={"hosts": []}, namespace="test"
        )


async def test_closed_operations_raise_runtime_error() -> None:
    """Operations on a closed session must fail instead of running against a released client."""
    session = await _make_owned_session()
    await session.add_items([{"role": "user", "content": "hi"}])
    await session.close()

    with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
        await session.get_items()
    with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
        await session.add_items([{"role": "user", "content": "after close"}])
    with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
        await session.pop_item()
    with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
        await session.clear_session()
    with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
        await session.ping()


async def test_closed_rejects_empty_add_items() -> None:
    """add_items([]) must not bypass the closed check through the empty-list fast path."""
    session = await _make_owned_session()
    await session.close()

    with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
        await session.add_items([])


async def test_repeated_close_remains_safe() -> None:
    """Repeated close() calls must remain safe for callers."""
    session = await _make_owned_session()

    await session.close()
    await session.close()

    with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
        await session.get_items()


async def test_external_client_session_stays_usable_after_close() -> None:
    """An injected client is the caller's to manage, so close() must not be terminal."""
    session = _make_session()
    assert session._owns_client is False

    await session.close()

    await session.add_items([{"role": "user", "content": "still works"}])
    assert len(await session.get_items()) == 1


async def test_from_config_forwards_config_and_kwargs() -> None:
    """from_config must build the client from the given config and thread through kwargs."""
    captured: dict[str, Any] = {}

    def _fake_client_factory(config: dict[str, Any]) -> FakeAerospikeClient:
        captured["config"] = config
        return FakeAerospikeClient(config)

    with patch.object(
        aerospike_session_module.aerospike,  # type: ignore[attr-defined]
        "client",
        side_effect=_fake_client_factory,
    ):
        session = await AerospikeSession.from_config(
            "owned",
            config={"hosts": [("127.0.0.1", 3000)]},
            namespace="test",
            set_name="custom_set",
        )

    assert captured["config"] == {"hosts": [("127.0.0.1", 3000)]}
    assert session._set_name == "custom_set"


@pytest.mark.parametrize("operation", ["add", "pop", "clear"])
@pytest.mark.parametrize("fail", [False, True])
async def test_mutation_cancellation_waits_for_authoritative_outcome(
    operation: str,
    fail: bool,
) -> None:
    """Repeated cancellation cannot abandon a pending write or mask its settlement."""
    session = _make_session()
    await session.add_items([{"role": "user", "content": "before"}])
    real_operate = session._client.operate
    started = asyncio.Event()
    release = threading.Event()
    settled = threading.Event()
    loop = asyncio.get_running_loop()

    def _slow_operate(*args: Any, **kwargs: Any) -> Any:
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=5):
                raise TimeoutError("Test did not release the write")
            if fail:
                raise ConnectionError("Synthetic write failure")
            return real_operate(*args, **kwargs)
        finally:
            settled.set()

    with patch.object(session._client, "operate", side_effect=_slow_operate):
        if operation == "add":
            mutation = session.add_items([{"role": "user", "content": "after"}])
        elif operation == "pop":
            mutation = session.pop_item()
        else:
            mutation = session.clear_session()
        task = asyncio.ensure_future(mutation)
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            assert not settled.is_set()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert settled.is_set()

    expected = ["before"] if fail else ["before", "after"] if operation == "add" else []
    assert [item.get("content") for item in await session.get_items()] == expected


# ---------------------------------------------------------------------------
# Runner integration
# ---------------------------------------------------------------------------


async def test_runner_integration(agent: Agent) -> None:
    """AerospikeSession must supply conversation history to the Runner."""
    session = _make_session("runner-test")

    assert isinstance(agent.model, ScriptedModel)
    agent.model.enqueue([get_text_message("San Francisco")])
    result1 = await Runner.run(agent, "Where is the Golden Gate Bridge?", session=session)
    assert result1.final_output == "San Francisco"

    agent.model.enqueue([get_text_message("California")])
    result2 = await Runner.run(agent, "What state is it in?", session=session)
    assert result2.final_output == "California"

    last_input = agent.model.calls[-1].input
    assert len(last_input) > 1
    assert any("Golden Gate Bridge" in str(item.get("content", "")) for item in last_input)


async def test_runner_session_isolation(agent: Agent) -> None:
    """Two independent sessions must not bleed history into each other."""
    client = FakeAerospikeClient()
    s1 = AerospikeSession("user-a", client=client, namespace="test")
    s2 = AerospikeSession("user-b", client=client, namespace="test")

    assert isinstance(agent.model, ScriptedModel)
    agent.model.enqueue([get_text_message("I like cats.")])
    await Runner.run(agent, "I like cats.", session=s1)

    agent.model.enqueue([get_text_message("I like dogs.")])
    await Runner.run(agent, "I like dogs.", session=s2)

    agent.model.enqueue([get_text_message("You said you like cats.")])
    result = await Runner.run(agent, "What animal did I mention?", session=s1)
    assert "cats" in result.final_output.lower()
    assert "dogs" not in result.final_output.lower()


async def test_runner_with_session_settings_limit(agent: Agent) -> None:
    """RunConfig.session_settings.limit must cap the history sent to the model."""
    session = _make_session("limited")

    assert isinstance(agent.model, ScriptedModel)
    for i in range(4):
        agent.model.enqueue([get_text_message(f"reply {i}")])
        await Runner.run(agent, f"message {i}", session=session)

    agent.model.enqueue([get_text_message("final")])
    await Runner.run(
        agent,
        "final message",
        session=session,
        run_config=RunConfig(session_settings=SessionSettings(limit=2)),
    )
    last_input = agent.model.calls[-1].input
    # 2 history items (limit) + the new user message.
    assert len(last_input) == 3


async def test_settings_dict_and_custom_storage_names() -> None:
    session = _make_session(
        set_name="custom_set", bin_name="history", session_settings={"limit": 1}
    )
    await session.add_items(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "last"},
        ]
    )
    assert session._key == ("test", "custom_set", "test-session")
    assert "history" in session._client._records[session._key]
    assert [item.get("content") for item in await session.get_items()] == ["last"]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (42, "session must be a SessionSettings instance or a dict, got int"),
        ("limit=10", "session must be a SessionSettings instance or a dict, got str"),
        ([], "session must be a SessionSettings instance or a dict, got list"),
        ({"limti": 2}, "Unknown session settings: limti"),
    ],
)
async def test_session_settings_reject_invalid_inputs(settings: Any, message: str) -> None:
    with pytest.raises(TypeError, match=f"^{message}$"):
        _make_session(session_settings=settings)
