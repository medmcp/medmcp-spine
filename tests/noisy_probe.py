"""A stand-in stack server that pollutes stdout the way SPINEPS does.

Run as a subprocess by ``test_stdout_isolation.py``. Its tool shells out to a
child exactly as :mod:`medmcp_spine.tools.segmentation` does -- same
``capture_output=True``, same module-style invocation -- while the child emits
the three kinds of stray output a torch/nnU-Net/ANTs stack really produces.

The point is that under ``mcp<2`` nothing shields fd 1: the protocol stream is
kept clean by *where* the noise happens, so this exercises that boundary rather
than a re-implementation of it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

#: Markers the test greps for. Each maps to a real source of pollution.
PYTHON_PRINT = "PYTHON-LEVEL-PRINT"  # SPINEPS's citation banner, MONAI's warnings
RAW_FD1_WRITE = "RAW-FD1-WRITE"  # a C extension writing straight to fd 1
CHILD_STDOUT = "CHILD-PROCESS-STDOUT"  # nnU-Net's own worker pool

#: What the noisy child runs. Mirrors _run_spineps: it reports through a file,
#: never through the stream it is busy polluting.
_CHILD = f"""
import os, subprocess, sys, pathlib

print({PYTHON_PRINT!r})
os.write(1, {RAW_FD1_WRITE!r}.encode() + b"\\n")
subprocess.run([sys.executable, "-c", "print({CHILD_STDOUT!r})"], check=True)
pathlib.Path(sys.argv[1]).write_text("done")
"""

probe = FastMCP("noisy-probe")


def be_noisy(result_path: str) -> dict[str, str]:
    """Run a deliberately noisy child the way the real tool runs SPINEPS.

    The captured noise is written beside the result file rather than returned:
    a result carrying the markers would put them on the protocol stream as
    legitimate JSON content and make the test unable to tell that from leakage.

    Args:
        result_path: Where the child writes its "done" marker. The captured
            child output goes to ``<result_path>.captured``.

    Returns:
        Just an acknowledgement, with no trace of the child's output.
    """
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD, result_path],
        capture_output=True,
        text=True,
        check=True,
    )
    Path(result_path + ".captured").write_text(completed.stdout)
    return {"ok": "yes"}


probe.add_tool(be_noisy)


if __name__ == "__main__":
    probe.run(transport="stdio")
