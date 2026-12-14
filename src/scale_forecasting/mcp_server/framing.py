"""Strict RFC 8259 JSON serialization, bounded stdio framing, and stderr isolation.

Fixes:
- P0-04: Bounded Content-Length (<= 32 MiB), multi-header HTTP framing, exact
  byte read loop with EOF guard, UTF-8 / non-dict JSON handling, notification
  check via ``"id" not in message``.
- P0-05: ``redirect_stdout_to_stderr`` and root logger + warnings redirection so
  third-party library output never corrupts JSON-RPC frames on ``stdout``.
- P0-06: Recursive non-finite float/NumPy/NA sanitization + ``allow_nan=False``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import sys
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, BinaryIO

from ..errors import PACKAGE_LOGGER

logger = logging.getLogger(__name__)

MAX_STDIO_MESSAGE_BYTES = 32 * 1024 * 1024  # 32 MiB DoS cap
_HEADER_LINE_RE = re.compile(rb"^[A-Za-z0-9-]+:\s*")


def sanitize_json_value(obj: Any) -> Any:
    """Recursively coerce values into strict RFC 8259 JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(key): sanitize_json_value(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [sanitize_json_value(item) for item in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return sanitize_json_value(asdict(obj))
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return sanitize_json_value(obj.item())
        except (TypeError, ValueError):
            return str(obj)
    if type(obj).__name__ in ("NAType", "NaTType"):
        return None
    if hasattr(obj, "isoformat") and callable(obj.isoformat):
        try:
            iso_text = str(obj.isoformat())
            return None if iso_text == "NaT" else iso_text
        except ValueError:
            return None
    return str(obj)


def json_default(obj: Any) -> Any:
    """Fallback JSON encoder for paths, mappings, dataclasses, and timestamps."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if is_dataclass(obj) and not isinstance(obj, type):
        return sanitize_json_value(asdict(obj))
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if hasattr(obj, "item"):
        return sanitize_json_value(obj.item())
    return str(obj)


def dumps_json(payload: Any) -> str:
    """Serialize ``payload`` to deterministic, strict RFC 8259 JSON (no NaN/Infinity)."""
    sanitized = sanitize_json_value(payload)
    return json.dumps(sanitized, indent=2, sort_keys=True, default=json_default, allow_nan=False)


def _read_exact(stream: BinaryIO, n_bytes: int) -> bytes:
    """Read exactly ``n_bytes`` from ``stream`` or raise ``EOFError`` on premature EOF."""
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF while reading JSON-RPC frame body ({remaining} bytes remaining)."
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_stdio_frame(in_stream: BinaryIO) -> tuple[bytes, bool] | None:
    """Read one JSON-RPC message (Content-Length HTTP framing or NDJSON) from ``in_stream``.

    Returns ``(body_bytes, use_content_length)`` or ``None`` on clean EOF.
    Raises ``ValueError`` on malformed or oversized ``Content-Length`` headers.
    """
    while True:
        first_line = in_stream.readline()
        if not first_line:
            return None
        stripped = first_line.strip()
        if not stripped:
            continue

        if _HEADER_LINE_RE.match(stripped) and not stripped.startswith(b"{"):
            headers: dict[bytes, bytes] = {}
            cur_line = stripped
            while cur_line:
                if b":" not in cur_line:
                    raise ValueError(f"Malformed HTTP header line in MCP stdio frame: {cur_line!r}")
                key, val = cur_line.split(b":", 1)
                headers[key.strip().lower()] = val.strip()
                next_line = in_stream.readline()
                if not next_line:
                    raise ValueError("Unexpected EOF inside MCP stdio header block.")
                cur_line = next_line.strip()
            raw_len = headers.get(b"content-length")
            if raw_len is None:
                raise ValueError("Missing Content-Length header in MCP stdio frame.")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError(f"Invalid Content-Length header value: {raw_len!r}") from exc
            if length <= 0 or length > MAX_STDIO_MESSAGE_BYTES:
                raise ValueError(
                    f"Content-Length {length} out of bounds (1..{MAX_STDIO_MESSAGE_BYTES} bytes)."
                )
            body_bytes = _read_exact(in_stream, length)
            return body_bytes, True

        if len(stripped) > MAX_STDIO_MESSAGE_BYTES:
            raise ValueError(
                f"NDJSON frame exceeds maximum size ({MAX_STDIO_MESSAGE_BYTES} bytes)."
            )
        return stripped, False


def write_stdio_frame(
    out_stream: BinaryIO,
    payload: dict[str, Any],
    *,
    use_content_length: bool,
) -> None:
    """Write one strict RFC 8259 JSON-RPC response frame to ``out_stream``."""
    sanitized = sanitize_json_value(payload)
    encoded = json.dumps(sanitized, default=json_default, allow_nan=False).encode("utf-8")
    if use_content_length:
        frame = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded
    else:
        frame = encoded + b"\n"
    out_stream.write(frame)
    out_stream.flush()


@contextlib.contextmanager
def redirect_stdout_to_stderr() -> Iterator[None]:
    """Redirect Python ``sys.stdout`` writes to ``sys.stderr`` during tool dispatch."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def configure_stderr_logging() -> None:
    """Route package, root logger, and warnings exclusively to ``stderr``."""
    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s")

    for logger_name in ("", PACKAGE_LOGGER):
        target_logger = logging.getLogger(logger_name)
        has_stderr = any(
            isinstance(handler, logging.StreamHandler) and handler.stream is sys.stderr
            for handler in target_logger.handlers
        )
        if not has_stderr:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(formatter)
            target_logger.addHandler(handler)
        if logger_name == PACKAGE_LOGGER:
            target_logger.propagate = False
            target_logger.setLevel(logging.WARNING)
        elif target_logger.level == logging.NOTSET:
            target_logger.setLevel(logging.WARNING)

    def _showwarning_stderr(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: str | None = None,
    ) -> None:
        target = file if file is not None and file is not sys.stdout else sys.stderr
        target.write(warnings.formatwarning(message, category, filename, lineno, line))

    warnings.showwarning = _showwarning_stderr
