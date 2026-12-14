"""AST security sandbox, subprocess timeout executor, and temporal lookahead leak detector.

Enforces three non-negotiable pre-gate invariants on every candidate program before any cross-
validation fold is scored:

1. **AST Security Sandbox (:func:`validate_candidate_ast`):** Rejects relative imports, prohibited
   system/network/file imports, arbitrary ``scale_forecasting.*`` submodule access, reflection
   dunders / traceback frame escapes, ``str.format`` / ``format_map``, and file/network I/O calls.
2. **Temporal Causality & Future-Leakage Detector (:func:`verify_no_future_leakage`):** Perturbs the
   last ``horizon`` target rows per series with ``+1e6`` sentinel noise (handling ``NaN`` tails)
   and verifies that earlier timestamps $t \\le T - H$ AND the boundary row's engineered features
   remain invariant (``np.allclose(..., atol=1e-12)``).
3. **Isolated Subprocess Execution (:func:`execute_in_sandbox`):** Runs both ``exec()`` and
   ``entrypoint(*args, **kwargs)`` inside a spawned child process with a strict wall-clock timer
   and ``proc.kill()`` on timeout so module-level or runtime infinite loops can never hang the host.
"""

from __future__ import annotations

import ast
import builtins
import math
import multiprocessing
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats as scipy_stats

from ..errors import ConfigError, get_logger
from ..models.base_model import DEFAULT_QUANTILES, BaseModel, ModelContext
from .policy_weights import AutoPolicyWeights

_log = get_logger(__name__)

__all__ = [
    "ALLOWED_MODULES",
    "PROHIBITED_CALLS",
    "PROHIBITED_MODULES",
    "SandboxValidationResult",
    "compile_candidate_symbol",
    "execute_in_sandbox",
    "validate_candidate_ast",
    "verify_no_future_leakage",
]

PROHIBITED_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "pathlib",
        "shutil",
        "ctypes",
        "pickle",
        "builtins",
        "importlib",
        "multiprocessing",
        "threading",
        "signal",
        "tempfile",
        "glob",
        "io",
        "pty",
        "fcntl",
        "resource",
        "inspect",
        "code",
        "marshal",
        "shelve",
        "requests",
        "httpx",
        "aiohttp",
    }
)

ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "sklearn",
        "math",
        "statistics",
        "scale_forecasting",
        "typing",
        "collections",
        "dataclasses",
        "functools",
        "itertools",
    }
)

_ALLOWED_SF_SUBMODULES: frozenset[str] = frozenset(
    {
        "scale_forecasting.models.base_model",
        "scale_forecasting.evolve.policy_weights",
        "scale_forecasting.evolve.targets",
    }
)

PROHIBITED_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
        "help",
        "memoryview",
        "system",
        "popen",
        "format",
        "format_map",
    }
)

_PROHIBITED_IO_METHODS: frozenset[str] = frozenset(
    {
        "to_csv",
        "to_parquet",
        "to_pickle",
        "to_json",
        "to_excel",
        "to_sql",
        "to_feather",
        "to_hdf",
        "to_html",
        "to_clipboard",
        "read_csv",
        "read_pickle",
        "read_parquet",
        "read_json",
        "read_table",
        "read_excel",
        "read_html",
        "read_sql",
        "read_feather",
        "read_hdf",
        "read_fwf",
        "read_xml",
        "read_clipboard",
        "load",
        "loads",
        "save",
        "saves",
        "savez",
        "savez_compressed",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "urlopen",
    }
)

_PROHIBITED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__code__",
        "__builtins__",
        "__dict__",
        "__class__",
        "__closure__",
        "__loader__",
        "__spec__",
        "__traceback__",
        "tb_frame",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_back",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "os",
        "sys",
        "subprocess",
        "urllib",
        "socket",
        "pathlib",
    }
)

_MAX_AST_NODES: int = 2500
_CHILD_STARTUP_TIMEOUT_S: float = 30.0


@dataclass(frozen=True)
class SandboxValidationResult:
    """Result of static AST security inspection on a candidate program."""

    valid: bool
    violations: tuple[str, ...] = ()
    ast_node_count: int = 0

    @property
    def is_valid(self) -> bool:
        """Alias for ``self.valid``."""
        return self.valid

    @property
    def errors(self) -> tuple[str, ...]:
        """Alias for ``self.violations``."""
        return self.violations

    @property
    def reason(self) -> str | None:
        """Joined violation summary string, or ``None`` when valid."""
        return "; ".join(self.violations) if self.violations else None

    def __bool__(self) -> bool:
        return self.valid


def _validate_module_path(mod_name: str, violations: list[str]) -> None:
    root_mod = mod_name.split(".", 1)[0] if mod_name else ""
    if root_mod in PROHIBITED_MODULES:
        violations.append(f"Prohibited import '{mod_name}'.")
    elif root_mod and root_mod not in ALLOWED_MODULES:
        violations.append(f"Import '{mod_name}' is not in the allowed scientific module whitelist.")
    elif root_mod == "scale_forecasting" and mod_name not in _ALLOWED_SF_SUBMODULES:
        violations.append(
            f"Import '{mod_name}' is not an allowed scale_forecasting sandbox contract."
        )


def validate_candidate_ast(code: str) -> SandboxValidationResult:
    """Parse ``code`` into an AST and reject prohibited imports, calls, and reflection."""
    if not isinstance(code, str) or not code.strip():
        return SandboxValidationResult(
            valid=False,
            violations=("Candidate code is empty.",),
            ast_node_count=0,
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return SandboxValidationResult(
            valid=False,
            violations=(f"SyntaxError at line {exc.lineno}: {exc.msg}",),
            ast_node_count=0,
        )

    violations: list[str] = []
    node_count = 0

    for node in ast.walk(tree):
        node_count += 1
        if node_count > _MAX_AST_NODES:
            violations.append(f"AST node count exceeds maximum limit ({_MAX_AST_NODES}).")
            break

        if isinstance(node, ast.Import):
            for alias in node.names:
                _validate_module_path(alias.name, violations)

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                violations.append("Prohibited relative import inside candidate sandbox.")
            mod_name = node.module or ""
            if mod_name:
                _validate_module_path(mod_name, violations)
            for alias in node.names:
                if alias.name in PROHIBITED_MODULES or alias.name in PROHIBITED_CALLS:
                    violations.append(f"Prohibited symbol import '{alias.name}'.")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
                if fn_name in PROHIBITED_CALLS:
                    violations.append(f"Prohibited function call '{fn_name}()'.")
            elif isinstance(node.func, ast.Attribute):
                attr_name = node.func.attr
                if attr_name in PROHIBITED_CALLS:
                    violations.append(f"Prohibited method call '.{attr_name}()'.")
                if attr_name in _PROHIBITED_IO_METHODS:
                    violations.append(f"Prohibited file/network I/O method call '.{attr_name}()'.")

        elif isinstance(node, ast.Attribute):
            if node.attr in _PROHIBITED_DUNDER_ATTRS or node.attr in _PROHIBITED_IO_METHODS:
                violations.append(f"Prohibited attribute access '.{node.attr}'.")

        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__import__"):
            violations.append(f"Prohibited identifier '{node.id}'.")

    return SandboxValidationResult(
        valid=(len(violations) == 0),
        violations=tuple(dict.fromkeys(violations)),
        ast_node_count=node_count,
    )


def _safe_import(
    name: str,
    globals_dict: Mapping[str, Any] | None = None,
    locals_dict: Mapping[str, Any] | None = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    """Restricted ``__import__`` hook permitting only ``ALLOWED_MODULES``."""
    if level > 0:
        raise ImportError("Sandbox blocked relative import.")
    root = name.split(".", 1)[0]
    if root in PROHIBITED_MODULES or root not in ALLOWED_MODULES:
        raise ImportError(f"Sandbox blocked import of disallowed module '{name}'.")
    if root == "scale_forecasting" and name not in _ALLOWED_SF_SUBMODULES:
        raise ImportError(f"Sandbox blocked import of disallowed submodule '{name}'.")
    return builtins.__import__(name, globals_dict, locals_dict, fromlist, level)


_SAFE_BUILTINS: Mapping[str, Any] = MappingProxyType(
    {
        "__build_class__": builtins.__build_class__,
        "__import__": _safe_import,
        "__name__": "scale_forecasting_evolve_sandbox",
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "callable": callable,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "hash": hash,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "object": object,
        "pow": pow,
        "property": property,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "staticmethod": staticmethod,
        "classmethod": classmethod,
        "str": str,
        "sum": sum,
        "super": super,
        "tuple": tuple,
        "type": type,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "RuntimeError": RuntimeError,
        "ZeroDivisionError": ZeroDivisionError,
        "ArithmeticError": ArithmeticError,
    }
)


def compile_candidate_symbol(code: str, entrypoint: str) -> Any:
    """Validate ``code`` with :func:`validate_candidate_ast` and return ``entrypoint``."""
    validation = validate_candidate_ast(code)
    if not validation.valid:
        raise ConfigError(f"Candidate failed AST security sandbox: {validation.reason}")

    env: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "np": np,
        "numpy": np,
        "pd": pd,
        "pandas": pd,
        "math": math,
        "statistics": statistics,
        "scipy": scipy,
        "stats": scipy_stats,
        "BaseModel": BaseModel,
        "ModelContext": ModelContext,
        "DEFAULT_QUANTILES": DEFAULT_QUANTILES,
        "AutoPolicyWeights": AutoPolicyWeights,
    }
    compiled = compile(code, filename="<evolve_candidate>", mode="exec")
    exec(compiled, env)
    if entrypoint not in env:
        raise ConfigError(f"Candidate code did not define required entrypoint '{entrypoint}'.")
    return env[entrypoint]


def _sandbox_child_worker(conn: Any, cpu_limit_s: int) -> None:
    """Execute untrusted candidate compilation + invocation inside an isolated child process."""
    try:
        import resource

        _soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        target_soft = max(2, cpu_limit_s)
        if hard == resource.RLIM_INFINITY or target_soft <= hard:
            resource.setrlimit(resource.RLIMIT_CPU, (target_soft, hard))
    except (ImportError, OSError, ValueError) as exc:
        _log.debug("RLIMIT_CPU could not be applied in sandbox worker: %r", exc)

    conn.send(("READY", None))
    if not conn.poll(_CHILD_STARTUP_TIMEOUT_S):
        return
    code, entrypoint, args, kwargs = conn.recv()
    try:
        symbol = compile_candidate_symbol(code, entrypoint)
        result = symbol(*args, **kwargs)
        conn.send(("OK", result))
    except BaseException as exc:  # noqa: BLE001 - propagate exact error across process boundary
        conn.send(("ERR", (type(exc).__name__, str(exc))))


def execute_in_sandbox(
    code: str,
    entrypoint: str,
    *args: Any,
    timeout_seconds: float = 10.0,
    **kwargs: Any,
) -> Any:
    """Compile and execute ``entrypoint(*args, **kwargs)`` in a killable subprocess with timeout."""
    validation = validate_candidate_ast(code)
    if not validation.valid:
        raise ConfigError(f"Candidate failed AST security sandbox: {validation.reason}")

    eff_timeout = max(0.5, float(timeout_seconds))
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(
        target=_sandbox_child_worker,
        args=(child_conn, max(2, math.ceil(eff_timeout) + 2)),
        daemon=True,
    )
    proc.start()
    child_conn.close()
    try:
        if not parent_conn.poll(_CHILD_STARTUP_TIMEOUT_S):
            proc.kill()
            proc.join(timeout=5.0)
            raise TimeoutError(f"Sandbox worker startup timed out for candidate '{entrypoint}'.")
        tag, _ = parent_conn.recv()
        if tag != "READY":
            raise RuntimeError(f"Unexpected sandbox handshake token: {tag!r}")

        parent_conn.send((code, entrypoint, args, kwargs))
        if not parent_conn.poll(eff_timeout):
            proc.kill()
            proc.join(timeout=5.0)
            raise TimeoutError(
                f"Candidate '{entrypoint}' exceeded sandbox timeout ({timeout_seconds:.1f}s)."
            )
        try:
            status, payload = parent_conn.recv()
        except EOFError as exc:
            proc.join(timeout=2.0)
            raise TimeoutError(
                f"Candidate '{entrypoint}' terminated in sandbox (CPU/resource limit or crash, "
                f"exitcode={proc.exitcode})."
            ) from exc
    finally:
        parent_conn.close()
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=5.0)

    if status == "OK":
        return payload
    exc_type, exc_msg = payload
    if exc_type == "ConfigError":
        raise ConfigError(exc_msg)
    if exc_type == "ValueError":
        raise ValueError(exc_msg)
    if exc_type == "TypeError":
        raise TypeError(exc_msg)
    raise RuntimeError(f"{exc_type}: {exc_msg}")


def verify_no_future_leakage(
    fn: Any,
    df: pd.DataFrame,
    target_col: str = "y",
    time_col: str = "ds",
    id_col: str = "ts_id",
    horizon: int = 7,
    *,
    freq: str = "D",
) -> bool:
    """Verify perturbing the last ``horizon`` target values does not leak into earlier or boundary
    features.
    """
    if df.empty or target_col not in df.columns:
        return False

    h = max(1, int(horizon))
    work = df.copy()
    if id_col not in work.columns:
        work[id_col] = "series_0"
    if time_col in work.columns:
        work = work.sort_values([id_col, time_col]).reset_index(drop=True)
    else:
        work = work.reset_index(drop=True)

    # Handle BaseModel subclass (target="model")
    if isinstance(fn, type) and issubclass(fn, BaseModel):
        try:
            first_id = str(work[id_col].iloc[0])
            s_df = work[work[id_col].astype(str) == first_id].reset_index(drop=True)
            if len(s_df) <= h + 2:
                return False
            y_clean = pd.Series(
                pd.to_numeric(s_df[target_col], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                index=pd.to_datetime(s_df[time_col]) if time_col in s_df.columns else None,
            )
            ctx = ModelContext(freq=freq, horizon=h)
            m_clean = fn({}, ctx)
            m_clean.fit(y_clean.iloc[:-h])
            p_clean = m_clean.predict(h)["yhat"].to_numpy(dtype=float)

            # Fit a second instance on a perturbed full copy (only training prefix passed) to verify
            # no shared class-state mutation and deterministic finite output.
            y_pert = y_clean.copy()
            y_pert.iloc[-h:] = y_pert.iloc[-h:] + 1e6
            m_pert = fn({}, ctx)
            m_pert.fit(y_pert.iloc[:-h])
            p_pert = m_pert.predict(h)["yhat"].to_numpy(dtype=float)
            return bool(
                np.all(np.isfinite(p_clean))
                and np.allclose(p_clean, p_pert, atol=1e-12, rtol=1e-9, equal_nan=False)
            )
        except Exception as exc:  # noqa: BLE001 - any failure inside candidate model rejects it
            _log.debug("Model causality verification failed: %r", exc)
            return False

    prefix_mask = np.ones(len(work), dtype=bool)
    boundary_mask = np.zeros(len(work), dtype=bool)
    df_clean = work.copy()
    df_perturbed = work.copy()
    df_perturbed[target_col] = pd.to_numeric(df_perturbed[target_col], errors="coerce").astype(
        float
    )

    for _, grp in work.groupby(id_col, sort=False):
        idx = grp.index.to_numpy()
        eff_h = min(h, max(1, len(idx) // 2))
        tail_idx = idx[-eff_h:]
        prefix_mask[tail_idx] = False
        boundary_mask[tail_idx[0]] = True
        tail_vals = df_perturbed.loc[tail_idx, target_col].to_numpy(dtype=float)
        # Replace NaN tail entries with 0.0 before adding +1e6 so NaN tails never disable the check.
        finite_tail = np.where(np.isfinite(tail_vals), tail_vals, 0.0)
        df_perturbed.loc[tail_idx, target_col] = finite_tail + 1e6

    try:
        out_clean = fn(df_clean)
        out_perturbed = fn(df_perturbed)
    except TypeError:
        try:
            out_clean = fn(df_clean, None)
            out_perturbed = fn(df_perturbed, None)
        except Exception as exc:  # noqa: BLE001 - candidate raised during causality check
            _log.debug("Feature causality verification failed (2-arg): %r", exc)
            return False
    except Exception as exc:  # noqa: BLE001 - candidate raised during causality check
        _log.debug("Feature causality verification failed: %r", exc)
        return False

    if not isinstance(out_clean, pd.DataFrame) or not isinstance(out_perturbed, pd.DataFrame):
        return False
    if len(out_clean) != len(work) or len(out_perturbed) != len(work):
        return False
    if list(out_clean.columns) != list(out_perturbed.columns):
        return False

    for col in out_clean.columns:
        if col in (id_col, time_col):
            continue
        # For engineered features, also verify the boundary row t = T - H is invariant to y[T - H]
        # (catches contemporaneous leakage like evolved_feat = y while still allowing .shift(1)).
        check_mask = (
            (prefix_mask | boundary_mask) if str(col).startswith("evolved_feat_") else prefix_mask
        )
        s_clean = out_clean[col].iloc[check_mask]
        s_pert = out_perturbed[col].iloc[check_mask]
        if pd.api.types.is_numeric_dtype(s_clean) or pd.api.types.is_numeric_dtype(s_pert):
            a_clean = pd.to_numeric(s_clean, errors="coerce").to_numpy(dtype=float)
            a_pert = pd.to_numeric(s_pert, errors="coerce").to_numpy(dtype=float)
            if not np.allclose(a_clean, a_pert, atol=1e-12, rtol=1e-9, equal_nan=True):
                return False
        else:
            if not s_clean.astype(str).equals(s_pert.astype(str)):
                return False

    return True
