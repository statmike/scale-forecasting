"""JSON-RPC 2.0 Model Context Protocol (MCP) server and stdio CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, BinaryIO

from ..errors import ConfigError, MissingExtraError, package_version
from ..surfaces.env_probe import probe_environment
from .catalogs import read_mcp_resource
from .framing import (
    configure_stderr_logging,
    dumps_json,
    read_stdio_frame,
    redirect_stdout_to_stderr,
    write_stdio_frame,
)
from .handlers_auto import handle_auto_tool
from .handlers_bq_agent import handle_bq_agent_tool
from .handlers_catalog import handle_catalog_tool
from .handlers_planning import handle_planning_tool
from .handlers_playground import handle_playground_tool
from .handlers_registry import handle_registry_tool
from .handlers_similarity import handle_similarity_tool
from .handlers_workbench import handle_workbench_tool
from .tool_specs import MCP_PROTOCOL_VERSION, build_resource_specs, build_tool_specs
from .validation import validate_tool_arguments

logger = logging.getLogger(__name__)

_CATALOG_TOOLS: frozenset[str] = frozenset(
    {"probe_environment", "list_catalog", "inspect_config_schema", "validate_and_dry_run"}
)
_REGISTRY_TOOLS: frozenset[str] = frozenset(
    {"inspect_registry", "review_run", "launch_or_repair_run"}
)
_AUTO_TOOLS: frozenset[str] = frozenset({"build_auto_config", "run_auto_forecast", "auto_forecast"})
_SIMILARITY_TOOLS: frozenset[str] = frozenset(
    {"compute_time_series_similarity", "sf_compute_time_series_similarity"}
)
_WORKBENCH_TOOLS: frozenset[str] = frozenset(
    {
        "promo_elasticity",
        "simulate_scenarios",
        "allocate_target",
        "allocate_forecast_target",
        "temporal_reconcile",
        "optimize_inventory",
        "sf_optimize_inventory",
        "optimize_inventory_df",
        "optimize_scenario",
        "sf_optimize_scenario",
        "optimize_inventory_clearance",
        "sf_optimize_inventory_clearance",
        "optimize_clearance",
        "optimize_contract_volume",
        "optimize_assortment",
        "optimize_prepacks",
        "optimize_rebalancing",
    }
)


def _default_repo_root() -> Path:
    """Return the source checkout root for editable installs, or cwd for wheel installs.

    Wheel installs place ``server.py`` under ``site-packages/scale_forecasting/mcp_server/``;
    blindly using ``parents[3]`` would expose the interpreter's ``lib/pythonX.Y`` directory as
    an allowed MCP workspace root instead of the caller's working directory.
    """
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
        return candidate
    return Path.cwd().resolve()


class McpServer:
    """JSON-RPC 2.0 Model Context Protocol server for ``scale-forecasting``."""

    def __init__(self, *, allow_launch: bool = False, repo_root: Path | None = None) -> None:
        self.allow_launch = allow_launch
        self.repo_root = repo_root if repo_root is not None else _default_repo_root()
        self._tool_schema_map: dict[str, dict[str, Any]] | None = None

    def list_resources(self) -> list[dict[str, str]]:
        """Return the 7 MCP resources exposed by this server."""
        return build_resource_specs()

    def read_resource(self, uri: str) -> dict[str, Any]:
        """Read one MCP resource by URI."""
        return read_mcp_resource(uri, repo_root=self.repo_root)

    def list_tools(self) -> list[dict[str, Any]]:
        """Return the 14 MCP tools exposed by this server."""
        return build_tool_specs()

    def _schema_for_tool(self, name: str) -> dict[str, Any] | None:
        if self._tool_schema_map is None:
            self._tool_schema_map = {
                str(spec["name"]): spec["inputSchema"]
                for spec in build_tool_specs()
                if isinstance(spec.get("inputSchema"), dict)
            }
        return self._tool_schema_map.get(name)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one MCP tool and return an MCP ``content`` envelope."""
        try:
            args = validate_tool_arguments(name, arguments, self._schema_for_tool(name))
            payload = self._dispatch_tool(name, args)
            return {
                "content": [{"type": "text", "text": dumps_json(payload)}],
                "isError": False,
            }
        except MissingExtraError as exc:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": dumps_json({"error": "MissingExtraError", "message": str(exc)}),
                    }
                ],
                "isError": True,
            }
        except Exception as exc:
            logger.exception("Error executing MCP tool %s", name)
            return {
                "content": [
                    {
                        "type": "text",
                        "text": dumps_json({"error": type(exc).__name__, "message": str(exc)}),
                    }
                ],
                "isError": True,
            }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name in _CATALOG_TOOLS:
            return handle_catalog_tool(name, args, repo_root=self.repo_root)
        if name == "run_playground":
            return handle_playground_tool(name, args, repo_root=self.repo_root)
        if name == "plan_execution":
            return handle_planning_tool(
                name, args, allow_launch=self.allow_launch, repo_root=self.repo_root
            )
        if name in _REGISTRY_TOOLS:
            return handle_registry_tool(
                name, args, allow_launch=self.allow_launch, repo_root=self.repo_root
            )
        if name in _AUTO_TOOLS:
            return handle_auto_tool(
                name, args, allow_launch=self.allow_launch, repo_root=self.repo_root
            )
        if name in _SIMILARITY_TOOLS:
            return handle_similarity_tool(name, args, repo_root=self.repo_root)
        if name in _WORKBENCH_TOOLS:
            return handle_workbench_tool(name, args, repo_root=self.repo_root)
        if name == "ask_forecast_registry":
            return handle_bq_agent_tool(
                name, args, allow_launch=self.allow_launch, repo_root=self.repo_root
            )
        raise ValueError(f"Unknown tool: {name!r}")

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request or notification."""
        if not isinstance(message, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected a JSON object."},
            }

        # JSON-RPC 2.0: a notification omits "id" completely (note "id": null IS a request).
        if "id" not in message:
            return None

        method = message.get("method", "")
        msg_id = message.get("id")
        raw_params = message.get("params")
        if raw_params is not None and not isinstance(raw_params, dict):
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": "Invalid params: expected a JSON object."},
            }
        params: dict[str, Any] = raw_params or {}

        try:
            if method == "initialize":
                client_version = params.get("protocolVersion") or MCP_PROTOCOL_VERSION
                result: dict[str, Any] = {
                    "protocolVersion": client_version,
                    "capabilities": {
                        "resources": {"subscribe": False, "listChanged": False},
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": "scale-forecasting",
                        "version": package_version(),
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "resources/list":
                result = {"resources": self.list_resources()}
            elif method == "resources/read":
                uri = str(params.get("uri", ""))
                result = self.read_resource(uri)
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = params.get("arguments") or {}
                result = self.call_tool(tool_name, tool_args)
            elif method == "prompts/list":
                result = {"prompts": []}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method not found: {method}",
                    },
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except (ValueError, KeyError, TypeError, ConfigError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32602,
                    "message": str(exc),
                },
            }
        except Exception as exc:
            logger.exception("Unhandled internal error in JSON-RPC method %s", method)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32603,
                    "message": f"Internal error: {exc}",
                },
            }

    def serve_stdio(
        self,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
    ) -> None:
        """Serve MCP JSON-RPC 2.0 requests over stdio with stdout isolation."""
        in_stream: BinaryIO = stdin if stdin is not None else sys.stdin.buffer
        out_stream: BinaryIO = stdout if stdout is not None else sys.stdout.buffer

        while True:
            use_content_length = False
            try:
                frame = read_stdio_frame(in_stream)
            except EOFError:
                break
            except ValueError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                write_stdio_frame(out_stream, err_resp, use_content_length=False)
                continue
            if frame is None:
                break
            body_bytes, use_content_length = frame

            try:
                request = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                write_stdio_frame(out_stream, err_resp, use_content_length=use_content_length)
                continue

            with redirect_stdout_to_stderr():
                response = self.handle_message(request)
            if response is not None:
                write_stdio_frame(out_stream, response, use_content_length=use_content_length)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m scale_forecasting.mcp``."""
    configure_stderr_logging()
    parser = argparse.ArgumentParser(
        prog="scale_forecasting.mcp",
        description="Run the scale-forecasting Model Context Protocol (MCP) server over stdio.",
    )
    parser.add_argument(
        "--allow-launch",
        action="store_true",
        help=(
            "Unlock cloud job submission and mutating registry repair tools "
            "(`launch_or_repair_run`, `stage_only`, `ask_forecast_registry(mode='ensure')`)."
        ),
    )
    parser.add_argument(
        "--probe-env",
        action="store_true",
        help="Print the environment readiness JSON report to stdout and exit.",
    )
    args = parser.parse_args(argv)

    if args.probe_env:
        print(dumps_json(probe_environment()))
        return 0

    server = McpServer(allow_launch=args.allow_launch)
    server.serve_stdio()
    return 0
