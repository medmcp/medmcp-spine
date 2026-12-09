"""MCP server entrypoint for medmcp-spine."""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_spine import __version__
from medmcp_spine.effects import tool_effect
from medmcp_spine.tools.catalog import list_spine_labels, list_spine_models
from medmcp_spine.tools.segmentation import SUBPROCESS_TIMEOUT_SEC, segment_spine

mcp = FastMCP("medmcp-spine")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

# Writes the masks and <stem>_desc-spineps/ (SPINEPS's derivatives tree) beside the
# input, tables and snapshot to results/medmcp/spine/ (or all into a given output_dir);
# re-runs replace its own files there.
mcp.add_tool(segment_spine, **tool_effect("writes_new"))
mcp.add_tool(list_spine_models, **tool_effect("read_only"))
mcp.add_tool(list_spine_labels, **tool_effect("read_only"))


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-spine",
        "command": "medmcp-spine",
        "skills_path": str(_pkg_files("medmcp_spine") / "skills"),
        # A whole-spine run is minutes on a GPU and up to an hour on CPU. Keep in
        # step with segmentation.SUBPROCESS_TIMEOUT_SEC and the Dockerfile label.
        "tool_timeout_sec": SUBPROCESS_TIMEOUT_SEC,
        # No startup budget is declared on purpose: inference happens in a
        # subprocess, so this module imports neither torch nor SPINEPS and
        # answers tools/list immediately.
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    mcp.run(transport="stdio")
