"""Draft 2020-12 JSON Schema builder and Pydantic field formatters (Layer-1 leaf)."""

from __future__ import annotations

import json
from typing import Any, get_args, get_origin

from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from ..config import RUN_CONFIG_SCHEMA_URI, RunConfig


def build_run_config_json_schema() -> dict[str, Any]:
    """Generate the canonical Draft 2020-12 JSON Schema for ``RunConfig``."""
    raw = RunConfig.model_json_schema()
    props = dict(raw.get("properties", {}))
    props["$schema"] = {
        "description": "Optional JSON Schema URI for editor autocomplete and static validation.",
        "title": "$Schema",
        "type": "string",
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": RUN_CONFIG_SCHEMA_URI,
        **raw,
        "properties": props,
    }


def render_run_config_json_schema() -> str:
    """Serialize ``build_run_config_json_schema`` deterministically as formatted JSON."""
    return json.dumps(build_run_config_json_schema(), indent=2, sort_keys=True) + "\n"


def format_type_annotation(annotation: Any) -> str:
    """Render a Python/Pydantic field annotation as a concise, table-safe string."""
    if annotation is None or annotation is type(None):
        return "None"
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is not None:
        origin_name = getattr(origin, "__name__", str(origin))
        if origin_name == "Literal":
            return " \\| ".join(repr(arg) for arg in args)
        if origin_name in ("Union", "UnionType") or "Union" in str(origin):
            return " \\| ".join(format_type_annotation(arg) for arg in args)
        if origin in (list, tuple, set, frozenset):
            inner = ", ".join(format_type_annotation(arg) for arg in args) if args else "Any"
            return f"{origin_name}[{inner}]"
        if origin is dict:
            if len(args) == 2:
                return f"dict[{format_type_annotation(args[0])}, {format_type_annotation(args[1])}]"
            return "dict"
        if args:
            inner = ", ".join(format_type_annotation(arg) for arg in args)
            if origin_name == "Annotated":
                return format_type_annotation(args[0])
            return f"{origin_name}[{inner}]"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("typing.", "").replace("|", "\\|")


def format_default(field: FieldInfo) -> str:
    """Render a Pydantic ``FieldInfo`` default value for a Markdown table cell."""
    if field.is_required():
        return "**required**"
    if field.default_factory is not None:
        factory_name = getattr(field.default_factory, "__name__", "")
        if factory_name in ("list", "dict"):
            return "`[]`" if factory_name == "list" else "`{}`"
        return f"`{factory_name}()`"
    if field.default is PydanticUndefined:
        return "**required**"
    return f"`{json.dumps(field.default, default=str)}`"


def format_constraints(field: FieldInfo) -> str:
    """Extract numeric, length, and pattern constraints from Pydantic metadata."""
    parts: list[str] = []
    for meta in field.metadata:
        for attr, symbol in (
            ("gt", ">"),
            ("ge", ">="),
            ("lt", "<"),
            ("le", "<="),
            ("min_length", "min_len="),
            ("max_length", "max_len="),
            ("multiple_of", "multiple_of="),
            ("pattern", "pattern="),
        ):
            val = getattr(meta, attr, None)
            if val is not None:
                parts.append(f"`{symbol} {val}`")
    return ", ".join(parts) if parts else "—"
