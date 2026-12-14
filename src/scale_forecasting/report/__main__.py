"""Module entrypoint for ``python -m scale_forecasting.report``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
