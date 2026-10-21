"""The protocol stream must carry JSON and nothing else.

``mcp<2`` serves the protocol straight on fd 1 (mcp 2.x claimed it and pointed
it at stderr, but it also moved FastMCP, so the ecosystem is pinned below it).
The only thing keeping SPINEPS's output off the wire is therefore that inference
runs in a captured subprocess. This drives a probe server over real stdio and
checks that every byte on stdout parses as JSON while the noise still happened.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.noisy_probe import CHILD_STDOUT, PYTHON_PRINT, RAW_FD1_WRITE

MARKERS = (PYTHON_PRINT, RAW_FD1_WRITE, CHILD_STDOUT)

_REQUESTS: tuple[dict[str, Any], ...] = (
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    },
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
)


@dataclass(frozen=True)
class ProbeResult:
    """One run of the probe server."""

    stdout: str
    stderr: str
    returncode: int
    result_file: Path


@pytest.fixture(scope="module")
def probe_run(tmp_path_factory: pytest.TempPathFactory) -> ProbeResult:
    """Drive the probe through initialize, tools/list and a noisy tools/call.

    stdin is held open until the call's response arrives: closing it earlier
    tears the stdio transport down mid-call and the response is simply lost.
    """
    tmp_path = tmp_path_factory.mktemp("probe")
    result_file = tmp_path / "child-ran.txt"
    requests: list[dict[str, Any]] = [
        *_REQUESTS,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "be_noisy", "arguments": {"result_path": str(result_file)}},
        },
    ]
    repo_root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(repo_root)

    with subprocess.Popen(
        [sys.executable, "-m", "tests.noisy_probe"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=repo_root,
        env=environment,
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        for request in requests:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()

        lines: list[str] = []
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            line = process.stdout.readline()
            if not line:
                break
            lines.append(line)
            if '"id":3' in line.replace(" ", ""):
                break
        # communicate() closes stdin for us -- closing it by hand first makes it
        # raise on the already-closed pipe.
        try:
            remaining, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:  # pragma: no cover - only on a hang
            process.kill()
            remaining, stderr = process.communicate()
        stdout = "".join(lines) + (remaining or "")
        returncode = process.returncode or 0

    return ProbeResult(stdout, stderr, returncode, result_file)


def test_stdout_carries_only_json(probe_run: ProbeResult) -> None:
    """Every line on the wire must be a JSON-RPC message."""
    for line in probe_run.stdout.splitlines():
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError:  # pragma: no cover - the failure is the message
            pytest.fail(f"non-JSON line on the protocol stream: {line[:200]!r}")


def test_the_tool_call_actually_ran(probe_run: ProbeResult) -> None:
    """A clean stream proves nothing if the noisy work never happened."""
    assert probe_run.result_file.exists(), probe_run.stderr[-2000:]
    responses = [
        json.loads(line) for line in probe_run.stdout.splitlines() if line.strip().startswith("{")
    ]
    call = next(message for message in responses if message.get("id") == 3)
    assert "error" not in call, call


@pytest.mark.parametrize("marker", MARKERS)
def test_every_kind_of_stray_output_stays_off_the_wire(marker: str, probe_run: ProbeResult) -> None:
    """A Python print, a raw fd-1 write and a grandchild's stdout.

    All three are things SPINEPS, nnU-Net and ANTs really do. Each must land in
    the subprocess's captured output, and none may appear anywhere on the
    protocol stream -- not even inside a JSON string.
    """
    assert marker not in probe_run.stdout, f"{marker} reached the protocol stream"
    captured = probe_run.result_file.with_suffix(probe_run.result_file.suffix + ".captured")
    assert marker in captured.read_text(), f"{marker} was never produced"
