"""Exercise the owned-client lifecycle with controlled worker threads."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from agents import TResponseInputItem

import agents_aerospike.session as session_module
from agents_aerospike import AerospikeSession

_TIMEOUT = 5


async def _check_cancellation_message(awaitable: Awaitable[object], message: str) -> None:
    try:
        await awaitable
    except asyncio.CancelledError as exc:
        # On Python 3.10, awaiting the task can raise a new CancelledError with empty args.
        assert exc.args == (message,)
        raise


class _ThreadGate:
    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.loop.call_soon_threadsafe(self.started.set)
        if not self.release.wait(_TIMEOUT):
            raise TimeoutError("Test did not release the client worker")


class _Client:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.connect_gate: _ThreadGate | None = None
        self.read_gate: _ThreadGate | None = None
        self.close_gate: _ThreadGate | None = None
        self.close_error: Exception | None = None

    def connect(self) -> _Client:
        if self.connect_gate is not None:
            self.connect_gate.wait()
        self.events.append("connected")
        return self

    def get(self, key: Any) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        self.events.append("read started")
        if self.read_gate is not None:
            self.read_gate.wait()
        self.events.append("read finished")
        return key, {}, {"items": ['{"role":"user","content":"synthetic history"}']}

    def select(self, key: Any, _bins: list[str]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        return self.get(key)

    def operate(
        self, key: Any, *_args: Any, **_kwargs: Any
    ) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        return self.get(key)

    def is_connected(self) -> bool:
        return "closed" not in self.events

    def close(self) -> None:
        if self.close_gate is not None:
            self.close_gate.wait()
        self.events.append("closed")
        if self.close_error is not None:
            raise self.close_error


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> _Client:
    client = _Client()
    monkeypatch.setattr(session_module.aerospike, "client", lambda _config: client)
    return client


async def test_from_config_closes_connected_client_on_constructor_failure(client: _Client) -> None:
    client.close_error = RuntimeError("Synthetic cleanup failure")

    with pytest.raises(TypeError, match="^Unknown session settings: unknown$"):
        await AerospikeSession.from_config(
            "constructor-error",
            config={},
            namespace="test",
            session_settings={"unknown": True},
        )

    assert client.events == ["connected", "closed"]


async def test_from_config_propagates_cancellation_during_constructor_failure_cleanup(
    client: _Client,
) -> None:
    gate = client.close_gate = _ThreadGate()
    client.close_error = RuntimeError("Synthetic cleanup failure")
    task = asyncio.create_task(
        _check_cancellation_message(
            AerospikeSession.from_config(
                "cancel-rejected",
                config={},
                namespace="test",
                session_settings={"unknown": True},
            ),
            "cleanup cancellation",
        )
    )
    try:
        await asyncio.wait_for(gate.started.wait(), _TIMEOUT)
        task.cancel("cleanup cancellation")
        await asyncio.sleep(0)  # Deliver cancellation while close is still blocked.
        assert not task.done()
        gate.release.set()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.events == ["connected", "closed"]
    finally:
        gate.release.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_from_config_closes_eventual_connection_after_cancellation(client: _Client) -> None:
    connect_gate = client.connect_gate = _ThreadGate()
    close_gate = client.close_gate = _ThreadGate()
    task = asyncio.create_task(
        _check_cancellation_message(
            AerospikeSession.from_config("cancel-connect", config={}, namespace="test"),
            "first cancellation",
        )
    )
    try:
        await asyncio.wait_for(connect_gate.started.wait(), _TIMEOUT)
        task.cancel("first cancellation")
        await asyncio.sleep(0)  # Deliver the first cancellation while connect is still blocked.
        task.cancel("second cancellation")
        connect_gate.release.set()

        await asyncio.wait_for(close_gate.started.wait(), _TIMEOUT)
        task.cancel("cleanup cancellation")
        await asyncio.sleep(0)
        assert not task.done()
        close_gate.release.set()

        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.events == ["connected", "closed"]
    finally:
        connect_gate.release.set()
        close_gate.release.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_owned_close_drains_cancelled_read_and_dispatches_once(
    client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = await AerospikeSession.from_config("close-read", config={}, namespace="test")
    gate = client.read_gate = _ThreadGate()
    close_dispatches = 0
    to_thread = asyncio.to_thread

    async def observed_to_thread(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        # Observe dispatch before the executor schedules the native close.
        nonlocal close_dispatches
        if func == client.close:
            close_dispatches += 1
        return await to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", observed_to_thread)

    async def close_session(started: asyncio.Event) -> None:
        started.set()
        await session.close()

    read = asyncio.create_task(session.get_items())
    tasks: list[asyncio.Task[Any]] = [read]
    try:
        await asyncio.wait_for(gate.started.wait(), _TIMEOUT)
        # A blocked read must not serialize unrelated calls on the client.
        assert await asyncio.wait_for(session.ping(), _TIMEOUT)
        read.cancel()
        done, _ = await asyncio.wait({read}, timeout=_TIMEOUT)
        assert read in done
        with pytest.raises(asyncio.CancelledError):
            await read

        first_started, second_started = asyncio.Event(), asyncio.Event()
        first = asyncio.create_task(
            _check_cancellation_message(close_session(first_started), "close waiter cancelled")
        )
        second = asyncio.create_task(close_session(second_started))
        tasks.extend((first, second))
        await asyncio.wait_for(first_started.wait(), _TIMEOUT)
        await asyncio.wait_for(second_started.wait(), _TIMEOUT)

        with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
            await session.ping()
        assert close_dispatches == 0
        assert not second.done()

        first.cancel("close waiter cancelled")
        await asyncio.sleep(0)  # Deliver cancellation before releasing the admitted worker.
        gate.release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        await second
        await session.close()

        assert close_dispatches == 1
        assert client.events == ["connected", "read started", "read finished", "closed"]
    finally:
        gate.release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_add_items_rechecks_admission_after_async_serialization(client: _Client) -> None:
    serializing, release_serializer = asyncio.Event(), asyncio.Event()

    class _SlowSerializer(AerospikeSession):
        async def _serialize_item(self, item: TResponseInputItem) -> str:
            serializing.set()
            await release_serializer.wait()
            return await super()._serialize_item(item)

    session = await _SlowSerializer.from_config("serialize-close", config={}, namespace="test")
    write = asyncio.create_task(session.add_items([{"role": "user", "content": "synthetic write"}]))
    try:
        await asyncio.wait_for(serializing.wait(), _TIMEOUT)
        await asyncio.wait_for(session.close(), _TIMEOUT)
        release_serializer.set()

        with pytest.raises(RuntimeError, match="^AerospikeSession is closed$"):
            await write
        assert client.events == ["connected", "closed"]
    finally:
        release_serializer.set()
        await asyncio.gather(write, return_exceptions=True)
