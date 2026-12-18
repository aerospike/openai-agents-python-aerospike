"""Aerospike-powered Session backend.

Install this companion package from its repository alongside the OpenAI Agents SDK::

    pip install "git+https://github.com/aerospike/openai-agents-python-aerospike.git"

Usage::

    from agents_aerospike import AerospikeSession

    # Create from a client config dict
    session = await AerospikeSession.from_config(
        session_id="user-123",
        config={"hosts": [("127.0.0.1", 3000)]},
        namespace="test",
    )

    # Or pass an existing, already-connected client that your application
    # already manages
    import aerospike

    client = aerospike.client({"hosts": [("127.0.0.1", 3000)]}).connect()
    session = AerospikeSession(
        session_id="user-123",
        client=client,
        namespace="test",
    )

    await Runner.run(agent, "Hello", session=session)
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import fields
from typing import Any, TypeVar

import aerospike
from aerospike import exception as aerospike_exception
from aerospike_helpers import expressions as exp
from aerospike_helpers.operations import expression_operations, list_operations
from agents import SessionSettings, TResponseInputItem

_T = TypeVar("_T")


async def _await_settled(task: asyncio.Task[_T]) -> _T:
    """Wait for a dispatched worker to finish before propagating cancellation."""
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc

    if cancellation is not None:
        if not task.cancelled():
            task.exception()
        raise cancellation from None
    return task.result()


async def _close_unclaimed_client(client: Any, acquisition_error: BaseException) -> None:
    """Dispose of a connection that could not be handed to a session."""
    try:
        await _await_settled(asyncio.create_task(asyncio.to_thread(client.close)))
    except asyncio.CancelledError:
        # A new cancellation takes precedence unless acquisition was already cancelled.
        if not isinstance(acquisition_error, asyncio.CancelledError):
            raise
    except Exception:
        # A native close failure must not replace the acquisition outcome.
        pass


class AerospikeSession:
    """Aerospike implementation of [`Session`][agents.memory.session.Session].

    Conversation history for a session is stored in a single Aerospike record,
    keyed by ``session_id``, in a List CDT bin. Each storage call is atomic on
    that one record. A limited read may fetch the full bin if its tail contains
    malformed entries, and a pop may make additional calls to discard them.

    The underlying ``aerospike`` client is a synchronous C extension with no
    native asyncio support, so every call is dispatched through
    ``asyncio.to_thread``. Mutating calls are additionally wrapped in
    a package-local cancellation helper so that a cancelled caller waits for
    the client call to finish. A client timeout may leave the server outcome
    unknown. This class implements the SDK's public ``Session`` protocol
    without depending on its internal session base classes or private helpers.
    """

    session_settings: SessionSettings | None = None

    def __init__(
        self,
        session_id: str,
        *,
        client: Any,
        namespace: str,
        set_name: str = "agent_sessions",
        bin_name: str = "items",
        ttl: int | None = None,
        session_settings: SessionSettings | dict[str, Any] | None = None,
    ) -> None:
        """Initialize a new AerospikeSession.

        Args:
            session_id: Unique identifier for the conversation.
            client: A pre-configured, already-connected ``aerospike.Client``.
            namespace: Aerospike namespace to store session records in.
            set_name: Aerospike set name for session records. Defaults to
                ``"agent_sessions"``.
            bin_name: Name of the List CDT bin that holds the serialized
                conversation items. Defaults to ``"items"``. Aerospike bin
                names are capped at 14 bytes.
            ttl: Time-to-live in seconds for the session record. If ``None``,
                the record never expires. Positive TTLs require the namespace
                to have ``nsup-period`` enabled. Writes refresh the TTL.
            session_settings: Optional session configuration. When ``None`` a
                default [`SessionSettings`][agents.memory.session_settings.SessionSettings]
                is used (no item limit).

        Raises:
            TypeError: If session_settings is neither a SessionSettings instance
                nor a dictionary, or contains unknown settings.
        """
        self.session_id = session_id
        if session_settings is None:
            self.session_settings = SessionSettings()
        elif isinstance(session_settings, SessionSettings):
            self.session_settings = session_settings
        elif isinstance(session_settings, dict):
            field_names = {field.name for field in fields(SessionSettings) if field.init}
            unknown_fields = sorted(
                str(name) for name in session_settings if name not in field_names
            )
            if unknown_fields:
                raise TypeError(f"Unknown session settings: {', '.join(unknown_fields)}")
            self.session_settings = SessionSettings(**session_settings)
        else:
            raise TypeError(
                "session must be a SessionSettings instance or a dict, "
                f"got {type(session_settings).__name__}"
            )
        self._client = client
        self._namespace = namespace
        self._set_name = set_name
        self._bin_name = bin_name
        self._ttl = ttl
        self._owns_client = False
        self._closed = False
        self._pending_calls: set[asyncio.Task[Any]] = set()
        self._close_task: asyncio.Task[None] | None = None

        self._key = (namespace, set_name, session_id)

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    async def from_config(
        cls,
        session_id: str,
        *,
        config: dict[str, Any],
        namespace: str,
        session_settings: SessionSettings | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AerospikeSession:
        """Create a session from an Aerospike client config dict.

        The blocking cluster connection is performed in a worker thread so the
        event loop is not stalled while the client connects. If cancelled, wait
        for the attempt to finish so any resulting connection can be closed.

        Args:
            session_id: Conversation ID.
            config: Client config forwarded to ``aerospike.client()``, e.g.
                ``{"hosts": [("127.0.0.1", 3000)]}``.
            namespace: Aerospike namespace to store session records in.
            session_settings: Optional session configuration settings.
            **kwargs: Additional keyword arguments forwarded to the main
                constructor (e.g. ``set_name``, ``bin_name``, ``ttl``).

        Returns:
            An AerospikeSession connected to the specified Aerospike cluster.
        """
        connect_task = asyncio.create_task(
            asyncio.to_thread(lambda: aerospike.client(config).connect())
        )
        try:
            client = await _await_settled(connect_task)
        except asyncio.CancelledError as exc:
            if not connect_task.cancelled() and connect_task.exception() is None:
                await _close_unclaimed_client(connect_task.result(), exc)
            raise

        try:
            session = cls(
                session_id,
                client=client,
                namespace=namespace,
                session_settings=session_settings,
                **kwargs,
            )
            session._owns_client = True
        except BaseException as exc:
            await _close_unclaimed_client(client, exc)
            raise
        return session

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    async def _serialize_item(self, item: TResponseInputItem) -> str:
        """Serialize an item to a JSON string. Can be overridden by subclasses."""
        return json.dumps(item, separators=(",", ":"))

    async def _deserialize_item(self, raw: str) -> TResponseInputItem:
        """Deserialize a JSON string to an item. Can be overridden by subclasses.

        ``json.JSONDecodeError`` and ``TypeError`` mark malformed entries to skip.
        Other errors propagate. When called by ``pop_item``, the entry has already
        been removed from storage.
        """
        return json.loads(raw)  # type: ignore[no-any-return]

    async def _decode_item(self, raw: Any) -> TResponseInputItem | None:
        """Skip malformed stored values and apply the deserializer's error contract."""
        if isinstance(raw, (bytes, bytearray)):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError:
                return None
        if not isinstance(raw, str):
            return None
        try:
            item = await self._deserialize_item(raw)
        except (json.JSONDecodeError, TypeError):
            return None
        return item if isinstance(item, dict) else None

    def _check_not_closed(self) -> None:
        """Raise if the session has already been closed."""
        if self._closed:
            raise RuntimeError("AerospikeSession is closed")

    async def _run_client_call(self, operation: Callable[[], _T], *, mutation: bool = False) -> _T:
        # The check and registration do not yield. Close can therefore drain
        # exactly the calls admitted before it stopped accepting new work.
        self._check_not_closed()
        if not self._owns_client and not mutation:
            return await asyncio.to_thread(operation)

        task = asyncio.create_task(asyncio.to_thread(operation))
        if self._owns_client:
            self._pending_calls.add(task)
            task.add_done_callback(self._retire_client_call)
        if mutation:
            return await _await_settled(task)
        # A cancelled read caller can leave while its native worker is active.
        return await asyncio.shield(task)

    def _retire_client_call(self, task: asyncio.Task[Any]) -> None:
        self._pending_calls.discard(task)
        if not task.cancelled():
            # A cancelled read may no longer have a waiter to observe errors.
            task.exception()

    def _write_meta(self) -> dict[str, Any]:
        """Per-call write metadata, mapping ``ttl=None`` to "never expires"."""
        return {"ttl": aerospike.TTL_NEVER_EXPIRE if self._ttl is None else self._ttl}

    def _non_list_bin_error(self) -> TypeError:
        return TypeError(f"Session bin {self._bin_name!r} must be a list")

    def _operate_mutation(self, operations: list[dict[str, Any]]) -> dict[str, Any]:
        # The client overlays this field on its configured operate policy.
        # A retry after an ambiguous failure could apply the mutation again.
        meta = self._write_meta()
        bins: dict[str, Any]
        try:
            _, _, bins = self._client.operate(
                self._key, operations, meta, policy={"max_retries": 0}
            )
        except aerospike_exception.BinIncompatibleType:
            raise self._non_list_bin_error() from None
        return bins

    def _mutate_nonempty_list(self, operation: dict[str, Any]) -> dict[str, Any]:
        # The strict index check rejects an empty list and preserves type errors,
        # but skips a missing bin. The expression aborts that case before the write.
        bin_name = self._bin_name
        exists = exp.Cond(exp.BinExists(bin_name), 1, exp.Unknown()).compile()
        try:
            return self._operate_mutation(
                [
                    list_operations.list_get_by_index(bin_name, -1, aerospike.LIST_RETURN_NONE),
                    expression_operations.expression_read(bin_name, exists),
                    operation,
                ]
            )
        except (aerospike_exception.RecordNotFound, aerospike_exception.OpNotApplicable):
            return {}

    # ------------------------------------------------------------------
    # Session protocol implementation
    # ------------------------------------------------------------------

    async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
        """Retrieve the conversation history for this session.

        Args:
            limit: Maximum number of valid items to retrieve. When ``None``, the
                effective limit is taken from :attr:`session_settings`.
                If that is also ``None``, all items are returned.
                The returned list is always in chronological (oldest-first)
                order.

        Returns:
            List of input items representing the conversation history.
        """
        self._check_not_closed()
        session_limit = (
            limit
            if limit is not None
            else self.session_settings.limit
            if self.session_settings is not None
            else None
        )

        if session_limit is not None and session_limit <= 0:
            return []

        def _read_raw_items(index: int | None) -> list[Any]:
            bins: dict[str, Any]
            try:
                if index is None:
                    # Unlimited reads use the client's read policy, which may
                    # differ from its operate policy (e.g. read-touch TTL).
                    _, _, bins = self._client.select(self._key, [self._bin_name])
                else:
                    ops = [
                        list_operations.list_get_by_index_range(
                            self._bin_name, index, aerospike.LIST_RETURN_VALUE
                        )
                    ]
                    _, _, bins = self._client.operate(self._key, ops)
            except aerospike_exception.RecordNotFound:
                return []
            except aerospike_exception.BinIncompatibleType:
                raise self._non_list_bin_error() from None
            raw_items = bins.get(self._bin_name, [])
            if not isinstance(raw_items, list):
                raise self._non_list_bin_error()
            return raw_items

        async def _decode_items(raw_items: list[Any]) -> list[TResponseInputItem]:
            items: list[TResponseInputItem] = []
            for raw in raw_items:
                item = await self._decode_item(raw)
                if item is not None:
                    items.append(item)
            return items

        raw_items = await self._run_client_call(
            lambda: _read_raw_items(None if session_limit is None else -session_limit)
        )
        items = await _decode_items(raw_items)
        if session_limit is not None and len(items) < session_limit == len(raw_items):
            # More history may exist. Take one full-bin snapshot rather than
            # combining reads that may observe different versions of the list.
            raw_items = await self._run_client_call(lambda: _read_raw_items(0))
            items = (await _decode_items(raw_items))[-session_limit:]
        return items

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        """Append a batch of items and wait for the client call to finish.

        Raises:
            aerospike.exception.RecordTooBig: If the batch would exceed the namespace's
                maximum record size. No items are appended.
        """
        self._check_not_closed()
        if not items:
            return
        serialized_items = [await self._serialize_item(item) for item in items]

        def _add_items_sync() -> None:
            try:
                self._operate_mutation(
                    [list_operations.list_append_items(self._bin_name, serialized_items)]
                )
            except aerospike_exception.RecordTooBig as exc:
                message = (
                    "The Aerospike session would exceed the namespace's maximum record size. "
                    "No items were appended. Reduce the size of the items or trim the session "
                    f"history before retrying. ({exc.msg})"
                )
                # Preserve the native error type, code, and other diagnostic fields.
                exc.msg = message
                exc.args = (*exc.args[:1], message, *exc.args[2:])
                raise

        await self._run_client_call(_add_items_sync, mutation=True)

    async def pop_item(self) -> TResponseInputItem | None:
        """Remove and return the most recent valid item.

        Returns:
            The most recent item if it exists, ``None`` if the session is
            empty. Corrupted entries are silently discarded and the
            next-most-recent item is popped instead, so one bad record
            cannot make a non-empty session look empty.
        """
        self._check_not_closed()

        def _pop_raw_sync() -> list[Any]:
            # A scalar pop can omit the result bin for both a missing list
            # and a popped null. A range pop distinguishes [] from [None].
            bins = self._mutate_nonempty_list(list_operations.list_pop_range(self._bin_name, -1, 1))
            result: list[Any] = bins.get(self._bin_name, [])
            return result

        while True:
            raw_items = await self._run_client_call(_pop_raw_sync, mutation=True)
            if not raw_items:
                return None
            item = await self._decode_item(raw_items[0])
            if item is not None:
                return item

    async def clear_session(self) -> None:
        """Clear the history list without deleting the record or touching an empty session."""
        self._check_not_closed()

        def _clear_session_sync() -> None:
            self._mutate_nonempty_list(list_operations.list_clear(self._bin_name))

        await self._run_client_call(_clear_session_sync, mutation=True)

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying Aerospike connection.

        Only closes the client if this session owns it (i.e. it was created
        via :meth:`from_config`). If the client was injected externally the
        caller is responsible for managing its lifecycle and this is a no-op.
        For an owned client, stop admitting new calls and wait for pending
        client calls before closing the connection.
        """
        if not self._owns_client:
            return
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._drain_and_close())
        await _await_settled(self._close_task)

    async def _drain_and_close(self) -> None:
        if self._pending_calls:
            await asyncio.wait(self._pending_calls)
        await asyncio.to_thread(self._client.close)

    async def ping(self) -> bool:
        """Test Aerospike connectivity.

        Returns:
            ``True`` if the client reports an active cluster connection,
            ``False`` otherwise.
        """
        self._check_not_closed()
        try:
            return bool(await self._run_client_call(self._client.is_connected))
        except Exception:
            return False
