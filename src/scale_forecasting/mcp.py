"""Backward-compatible facade for the built-in ``scale-forecasting`` MCP server.

Re-exports ``MCP_PROTOCOL_VERSION``, ``McpServer``,
``compute_time_series_similarity``, ``main``, and ``_parse_run_config_input``
from ``scale_forecasting.mcp_server`` so existing imports and
``python -m scale_forecasting.mcp`` continue working unchanged.
"""

from __future__ import annotations

from .mcp_server.handlers_similarity import compute_time_series_similarity
from .mcp_server.server import McpServer, main
from .mcp_server.tool_specs import MCP_PROTOCOL_VERSION
from .mcp_server.validation import parse_run_config_input as _parse_run_config_input

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "McpServer",
    "_parse_run_config_input",
    "compute_time_series_similarity",
    "main",
]

if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
