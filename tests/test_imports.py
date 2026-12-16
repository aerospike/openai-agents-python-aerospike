import subprocess
import sys

from agents.memory import Session

import agents_aerospike
from agents_aerospike import AerospikeSession
from agents_aerospike.session import AerospikeSession as ModuleSession


def test_public_exports_and_session_protocol() -> None:
    assert agents_aerospike.__all__ == ["AerospikeSession"]
    assert AerospikeSession is ModuleSession
    session = AerospikeSession("synthetic", client=object(), namespace="test")
    assert isinstance(session, Session)


def test_import_does_not_connect_or_patch_sdk() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import aerospike
import agents
import agents.extensions.memory
import sys

def forbidden(*args, **kwargs):
    raise AssertionError("Import tried to connect")

aerospike.client = forbidden
import agents_aerospike

assert not hasattr(agents, "AerospikeSession")
assert not hasattr(agents.extensions.memory, "AerospikeSession")
assert "agents.extensions.memory.aerospike_session" not in sys.modules
assert agents_aerospike.AerospikeSession.__module__ == "agents_aerospike.session"
""",
        ],
        check=True,
        timeout=30,
    )
