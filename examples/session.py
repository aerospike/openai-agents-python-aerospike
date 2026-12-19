"""Persist two agent turns using Aerospike and a single shared client."""

import asyncio
import os
from uuid import uuid4

import aerospike
from agents import Agent, Runner

from agents_aerospike import AerospikeSession


async def main() -> None:
    config = {
        "hosts": [
            (
                os.environ.get("AEROSPIKE_HOST", "127.0.0.1"),
                int(os.environ.get("AEROSPIKE_PORT", "3000")),
            )
        ]
    }
    client = await asyncio.to_thread(lambda: aerospike.client(config).connect())
    try:
        session = AerospikeSession(
            f"example-{uuid4().hex}",
            client=client,
            namespace=os.environ.get("AEROSPIKE_NAMESPACE", "test"),
        )
        agent = Agent(name="Assistant", instructions="Answer briefly.")
        first = await Runner.run(
            agent, "The Golden Gate Bridge is in San Francisco.", session=session
        )
        print(first.final_output)
        second = await Runner.run(agent, "What city did I mention?", session=session)
        print(second.final_output)
        print(f"Persisted {len(await session.get_items())} conversation items.")
    finally:
        await asyncio.to_thread(client.close)


if __name__ == "__main__":
    asyncio.run(main())
