# Aerospike Sessions for OpenAI Agents

An optional, standalone [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) session backend. Install it only in applications that use Aerospike. It works with the standard SDK through its `Session` protocol; no SDK fork, patches, or plugin registration are required.

## Install

Requires Python 3.10+, `openai-agents>=0.23.1,<1`, `aerospike>=15,<20`, and a reachable Aerospike namespace. The package declares both Python runtime dependencies.

Install from this checkout:

```bash
python -m pip install .
```

Or install directly from the repository:

```bash
python -m pip install "git+https://github.com/aerospike/openai-agents-python-aerospike.git"
```

The distribution is named `openai-agents-aerospike`; the import package is `agents_aerospike`. These instructions do not assume a PyPI release exists.

## Usage

Create one connected client per application process and share it across sessions:

```python
import asyncio

import aerospike
from agents import Agent, Runner
from agents_aerospike import AerospikeSession


async def main():
    client = await asyncio.to_thread(
        lambda: aerospike.client({"hosts": [("127.0.0.1", 3000)]}).connect()
    )
    try:
        session = AerospikeSession("user-123", client=client, namespace="test")
        agent = Agent(name="Assistant", instructions="Answer briefly.")

        first = await Runner.run(agent, "My favorite city is Paris.", session=session)
        print(first.final_output)
        second = await Runner.run(agent, "What city did I mention?", session=session)
        print(second.final_output)
    finally:
        await asyncio.to_thread(client.close)


asyncio.run(main())
```

`Runner.run` uses the normal OpenAI configuration, including `OPENAI_API_KEY`. The storage backend itself makes no model API calls.

For a session that owns its connection, use the async convenience constructor and close it when finished:

```python
session = await AerospikeSession.from_config(
    "user-123",
    config={"hosts": [("127.0.0.1", 3000)]},
    namespace="test",
    ttl=3600,
)
try:
    await session.add_items([{"role": "user", "content": "Hello"}])
    print(await session.get_items(limit=10))
    print(await session.pop_item())
    await session.clear_session()
finally:
    await session.close()
```

For sessions created by `from_config`, shutdown rejects new I/O, waits for already-admitted worker operations to finish, and then closes the client. Concurrent calls to `close()` share one shutdown. If a caller cancels `close()`, the method waits for cleanup to finish before propagating cancellation. For injected clients, `session.close()` is a no-op: the session remains usable, and the application manages the client's lifetime.

## Configuration And Storage

| Argument           | Default             | Meaning                                                                                    |
| ------------------ | ------------------- | ------------------------------------------------------------------------------------------ |
| `session_id`       | Required            | Record key identifying a conversation                                                      |
| `client`           | Required            | Connected synchronous `aerospike.Client`                                                   |
| `namespace`        | Required            | Existing Aerospike namespace                                                               |
| `set_name`         | `"agent_sessions"`  | Set containing session records                                                             |
| `bin_name`         | `"items"`           | List CDT bin; use a bin name of at most 14 bytes                                           |
| `ttl`              | `None`              | Never expires; positive seconds refresh on writes and require namespace expiration support |
| `session_settings` | `SessionSettings()` | SDK `SessionSettings` or equivalent dictionary, such as `{"limit": 20}`                    |

Each session stores its history in one record, in an Aerospike List CDT of JSON strings. The list preserves insertion order. Each batch append, list pop, or list clear uses an atomic server-side operation on that record.

`get_items(limit=N)` returns up to `N` of the most recent valid JSON-object entries, in chronological (oldest-first) order. An explicit limit overrides `session_settings.limit`; neither setting trims stored history. Unlimited reads use the client's read policy. Limited reads use the client's operate policy to fetch the tail of the list. If invalid entries in the tail may hide older valid items, the backend uses the same operate policy to read a fresh snapshot of the full bin.

Reads skip entries with invalid UTF-8 or malformed JSON, as well as values that are not JSON objects. `pop_item()` removes invalid entries it encounters while looking for the most recent valid item. If the record or history bin is missing, `get_items()` returns `[]` and `pop_item()` returns `None`. A storage operation that encounters a history bin with a non-list value raises `TypeError` rather than treating the bin as empty.

`clear_session()` empties only the history list, leaving other bins untouched. By design, the record can remain even when its history is empty. Under the default TTL, the retained record has no expiration. If the history bin is missing or already empty, neither `clear_session()` nor `pop_item()` refreshes the TTL.

Each session must fit within the namespace's maximum record size. There is no automatic chunking, history retention cap, or multi-record transaction. Oversized writes raise `aerospike.exception.RecordTooBig` without appending any items. Reduce the size of the items or trim the stored history before retrying. TTL follows Aerospike write semantics: `None` disables expiration, `0` uses the namespace default, and positive values reset expiration on each mutation. Reads follow the cluster's read-touch policies. Configure positive TTLs only on namespaces with `nsup-period` enabled.

The backend runs the synchronous Aerospike C client in worker threads. If the caller cancels a mutation while a client call is in progress, the backend waits for that call to settle before propagating cancellation. A client timeout does not tell you whether the server applied the mutation. The backend disables automatic client retries for mutations to avoid replaying a write whose outcome is unknown.

All clients must be able to reach every advertised cluster node. Pass authentication, TLS, timeouts, and other connection policies through the existing client or `from_config(config=...)`; the library does not read environment variables.

## Migrate From The SDK Fork

Replace:

```python
from agents.extensions.memory import AerospikeSession
```

With:

```python
from agents_aerospike import AerospikeSession
```

Install this package instead of relying on the fork's `openai-agents[aerospike]` extra. The backend uses the same record key (namespace, set, and session ID), history bin name, and List CDT JSON-string format. Keep those settings to address the same stored history. This package retains the original `aerospike` C client API, not the separate `aerospike-sdk` API.

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
uv build
```

Local unit tests require neither an Aerospike server nor OpenAI credentials. Local integration tests skip unless explicitly enabled; configured but unreachable servers cause failures. CI runs the integration suite on Python 3.12 only, using the same pinned Aerospike server image as the quickstart below.

For a local disposable server, the included configuration enables expiration and uses memory storage:

```bash
docker run -d --name agents-aerospike-tests \
  --ulimit nofile=20000:20000 -p 127.0.0.1:3000:3000 \
  -v "$PWD/tests/aerospike.conf:/etc/aerospike/aerospike.conf:ro" \
  --entrypoint asd \
  aerospike/aerospike-server:8.2.0.2@sha256:efc554e47965cc8a27f89398f2316d736e7c28ca9c8abb009b891e905f84f75c \
  --config-file /etc/aerospike/aerospike.conf --fgdaemon
```

After the server is ready, run:

```bash
AEROSPIKE_TEST_HOST=127.0.0.1 uv run pytest -m integration
```

`AEROSPIKE_TEST_PORT` defaults to `3000`; `AEROSPIKE_TEST_NAMESPACE` defaults to `test`. Use a test namespace with expiration enabled and no record compression for the oversized-write regression. Tests use unique synthetic keys and remove only their own records. The server suite includes a scripted two-turn `Runner.run` test; it does not call OpenAI.

To run the live model example, set `OPENAI_API_KEY` and run `uv run python examples/session.py`. Optional example settings are `AEROSPIKE_HOST`, `AEROSPIKE_PORT`, and `AEROSPIKE_NAMESPACE`.

## Contributing, Security, And License

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). This project uses Apache-2.0; extracted OpenAI SDK portions retain their MIT license. See [NOTICE](NOTICE), [LICENSE](LICENSE), and [LICENSE-OpenAI](LICENSE-OpenAI).
