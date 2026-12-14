"""Model Context Protocol (MCP) JSON-RPC 2.0 server subpackage.

Uses PEP 562 lazy ``__getattr__`` so importing zero-dependency leaves like
``mcp_server.tool_specs`` never eagerly initializes ``server.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .handlers_similarity import compute_time_series_similarity
    from .server import McpServer, main
    from .tool_specs import MCP_PROTOCOL_VERSION, RESOURCE_COUNT, TOOL_COUNT

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "RESOURCE_COUNT",
    "TOOL_COUNT",
    "McpServer",
    "compute_time_series_similarity",
    "main",
]


def __getattr__(name: str) -> Any:
    """Resolve MCP server exports lazily on first attribute access."""
    if name in ("MCP_PROTOCOL_VERSION", "RESOURCE_COUNT", "TOOL_COUNT"):
        from . import tool_specs

        return getattr(tool_specs, name)
    if name in ("McpServer", "main"):
        from . import server

        return getattr(server, name)
    if name == "compute_time_series_similarity":
        from .handlers_similarity import compute_time_series_similarity

        return compute_time_series_similarity
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
