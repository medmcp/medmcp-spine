"""medmcp-spine — whole-spine segmentation for the medmcp ecosystem (SPINEPS).

Deliberately import-light: the MedMCP core discovers a uv-tool-installed stack by
calling the ``medmcp.stacks`` entry point out-of-process with a 10 s timeout, and
any exception there is swallowed into a "stack skipped" warning. The entry point
is :func:`medmcp_spine.server.server_config`, so importing :mod:`medmcp_spine.server`
must stay cheap too — which is why SPINEPS and torch are confined to
:mod:`medmcp_spine.tools._run_spineps`, a module only the inference subprocess loads.
"""

__version__ = "0.1.0"
