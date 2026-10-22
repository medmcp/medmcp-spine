"""The start-up budget, and the invariant that protects the protocol stream."""

from __future__ import annotations

import subprocess
import sys
import time

#: The core gives a stack's discovery entry point 10 s and the agent gives the
#: server only a few seconds to answer tools/list. Importing torch alone costs
#: several, so this is the margin that keeps the stack from loading with no
#: tools and nothing saying why.
MAX_IMPORT_SEC = 3.0

#: Modules whose absence from the server process is the point. torch, SPINEPS
#: and TPTBox are slow to import *and* chatty on stdout -- MONAI's warning
#: handler prints a full traceback for an einops SyntaxWarning on a plain
#: `import spineps`. stdout is the JSON-RPC frame, and mcp 1.x does not shield
#: fd 1, so any of these in the parent is a corrupted session waiting to happen.
FORBIDDEN = ("torch", "spineps", "TPTBox", "nnunetv2", "monai", "nibabel", "numpy")


def test_importing_the_server_pulls_in_nothing_heavy() -> None:
    """Also covers the discovery entry point, which imports this module."""
    code = (
        "import sys, json; import medmcp_spine.server as s; s.server_config(); "
        f"print(json.dumps([m for m in {FORBIDDEN!r} if m in sys.modules]))"
    )
    started = time.monotonic()
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    elapsed = time.monotonic() - started
    assert completed.returncode == 0, completed.stderr
    leaked = completed.stdout.strip().splitlines()[-1]
    assert leaked == "[]", f"heavy modules imported by the server: {leaked}"
    assert elapsed < MAX_IMPORT_SEC, f"importing the server took {elapsed:.1f} s"


def test_the_discovery_invocation_prints_clean_json() -> None:
    """Mirrors how the core discovers a uv-tool install, 10 s budget and all.

    If the entry point ever grows a heavy import, this fails loudly instead of
    the stack being skipped with a warning nobody reads.
    """
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from medmcp_spine.server import server_config; "
            "print(json.dumps(server_config()))",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    import json

    config = json.loads(completed.stdout)
    assert config["name"] == "medmcp-spine"
    assert config["command"] == "medmcp-spine"
