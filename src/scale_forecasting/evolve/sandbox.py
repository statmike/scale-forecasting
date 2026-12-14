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
import contextlib
import io
import math
import multiprocessing
import os
import pickle
import statistics
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, NoReturn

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
    "evaluate_model_candidate_in_sandbox",
    "execute_in_sandbox",
    "validate_candidate_ast",
    "verify_candidate_in_sandbox",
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

_ALLOWED_DUNDER_ATTRS: frozenset[str] = frozenset({"__init__"})
_MAX_AST_NODES: int = 2500
_CHILD_STARTUP_TIMEOUT_S: float = 30.0
_SAFE_CHILD_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
    }
)
_FORKSERVER_PRELOAD: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "scale_forecasting.evolve.sandbox",
)

_forkserver_lock = threading.Lock()
_forkserver_ctx: Any = None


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
            is_blocked_dunder = (
                node.attr.startswith("__")
                and node.attr.endswith("__")
                and node.attr not in _ALLOWED_DUNDER_ATTRS
            )
            if (
                is_blocked_dunder
                or node.attr in _PROHIBITED_DUNDER_ATTRS
                or node.attr in _PROHIBITED_IO_METHODS
            ):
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


def _scrub_child_environment() -> None:
    """Strip secrets and cloud credentials from ``os.environ`` inside sandbox child workers."""
    for key in tuple(os.environ):
        if key not in _SAFE_CHILD_ENV_KEYS:
            os.environ.pop(key, None)


def _build_stripped_env() -> dict[str, str]:
    """Build a minimal non-secret environment mapping for subprocess sandbox fallbacks."""
    return {k: v for k, v in os.environ.items() if k in _SAFE_CHILD_ENV_KEYS}


def _apply_child_rlimits(cpu_limit_s: int) -> None:
    """Apply ``RLIMIT_CPU`` and ``RLIMIT_FSIZE=0`` inside isolated sandbox child workers."""
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        used_cpu = math.ceil(usage.ru_utime + usage.ru_stime)
        _soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        target_soft = used_cpu + max(2, int(cpu_limit_s))
        if hard == resource.RLIM_INFINITY or target_soft <= hard:
            resource.setrlimit(resource.RLIMIT_CPU, (target_soft, hard))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except (ImportError, OSError, ValueError) as exc:
        _log.debug("Resource limits could not be applied in sandbox worker: %r", exc)


def _execute_sandbox_action(action: str, payload: Any) -> tuple[str, Any]:
    """Run one sandboxed compile/verify/evaluate action inside an already-isolated child."""
    if action == "call":
        code, entrypoint, args, kwargs = payload
        try:
            symbol = compile_candidate_symbol(code, entrypoint)
            return "OK", symbol(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - propagate exact error across process boundary
            _log.debug("Sandbox child worker caught error: %s: %s", type(exc).__name__, exc)
            return "ERR", (type(exc).__name__, str(exc))

    if action == "verify":
        code, entrypoint, target, df, target_col, time_col, id_col, horizon, freq = payload
        try:
            symbol = compile_candidate_symbol(code, entrypoint)
        except BaseException as exc:  # noqa: BLE001 - report compile failures explicitly
            _log.debug("Sandbox verify compile error: %s: %s", type(exc).__name__, exc)
            return "COMPILE_ERR", (type(exc).__name__, str(exc))
        try:
            causal_ok = True
            if target in ("features", "model"):
                causal_ok = verify_no_future_leakage(
                    symbol,
                    df,
                    target_col=target_col,
                    time_col=time_col,
                    id_col=id_col,
                    horizon=horizon,
                    freq=freq,
                )
            return "OK", bool(causal_ok)
        except BaseException as exc:  # noqa: BLE001 - propagate runtime errors across boundary
            _log.debug("Sandbox verify causality error: %s: %s", type(exc).__name__, exc)
            return "ERR", (type(exc).__name__, str(exc))

    if action == "model_eval":
        code, entrypoint, series_tasks, freq, horizon = payload
        try:
            model_cls = compile_candidate_symbol(code, entrypoint)
            ctx = ModelContext(freq=freq, horizon=horizon)
            preds: list[np.ndarray] = []
            for y_tr, eff_h in series_tasks:
                inst = model_cls({}, ctx)
                inst.fit(y_tr)
                pred_df = inst.predict(eff_h)
                yh = pd.to_numeric(pred_df["yhat"], errors="coerce").to_numpy(dtype=float)[:eff_h]
                preds.append(yh)
            return "OK", preds
        except BaseException as exc:  # noqa: BLE001 - propagate model errors across boundary
            _log.debug("Sandbox model-eval worker error: %s: %s", type(exc).__name__, exc)
            return "ERR", (type(exc).__name__, str(exc))

    return "ERR", ("ValueError", f"Unknown sandbox action: {action!r}")


def _sandbox_dispatch_worker(conn: Any, cpu_limit_s: int) -> None:
    """Child entrypoint for multiprocessing-isolated candidate execution."""
    conn.send(("READY", None))
    if not conn.poll(_CHILD_STARTUP_TIMEOUT_S):
        return
    action, payload = conn.recv()
    _scrub_child_environment()
    _apply_child_rlimits(cpu_limit_s)
    with contextlib.redirect_stdout(io.StringIO()):
        status, result = _execute_sandbox_action(action, payload)
    conn.send((status, result))


def _run_stdio_worker() -> None:
    """Child entrypoint for the ``subprocess.Popen`` fallback (e.g. ``<stdin>`` hosts)."""
    out_stream = sys.stdout.buffer
    action, cpu_limit_s, payload = pickle.loads(sys.stdin.buffer.read())
    _scrub_child_environment()
    _apply_child_rlimits(cpu_limit_s)
    with contextlib.redirect_stdout(io.StringIO()):
        status, result = _execute_sandbox_action(action, payload)
    out_stream.write(pickle.dumps((status, result), protocol=pickle.HIGHEST_PROTOCOL))
    out_stream.flush()


def _get_sandbox_mp_context() -> Any | None:
    """Return a pre-warmed ``forkserver`` (or ``spawn``) context when ``__main__`` is import-safe.

    Returns ``None`` when ``__main__.__file__`` is a non-file pseudo-path (such as ``<stdin>``)
    so the caller routes through the ``subprocess.Popen`` fallback without crashing on re-import.
    """
    global _forkserver_ctx
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if isinstance(main_file, str) and not os.path.isfile(main_file):
        return None
    available = multiprocessing.get_all_start_methods()
    if "forkserver" in available:
        with _forkserver_lock:
            if _forkserver_ctx is None:
                ctx = multiprocessing.get_context("forkserver")
                ctx.set_forkserver_preload(list(_FORKSERVER_PRELOAD))
                _forkserver_ctx = ctx
            return _forkserver_ctx
    return multiprocessing.get_context("spawn")


def _run_in_subprocess_fallback(
    action: str,
    payload: Any,
    entrypoint: str,
    timeout_seconds: float,
) -> tuple[str, Any]:
    """Execute a sandbox action in a fresh stripped-env subprocess (for ``<stdin>`` callers)."""
    eff_timeout = max(0.5, float(timeout_seconds))
    cpu_limit_s = max(2, math.ceil(eff_timeout) + 2)
    blob = pickle.dumps((action, cpu_limit_s, payload), protocol=pickle.HIGHEST_PROTOCOL)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from scale_forecasting.evolve.sandbox import _run_stdio_worker; _run_stdio_worker()",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_build_stripped_env(),
        close_fds=True,
    )
    try:
        stdout_bytes, _stderr_bytes = proc.communicate(
            input=blob, timeout=eff_timeout + _CHILD_STARTUP_TIMEOUT_S
        )
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        proc.communicate()
        raise TimeoutError(
            f"Candidate '{entrypoint}' exceeded sandbox timeout ({timeout_seconds:.1f}s)."
        ) from exc
    if not stdout_bytes:
        raise TimeoutError(
            f"Candidate '{entrypoint}' terminated in sandbox (exitcode={proc.returncode})."
        )
    status, res_payload = pickle.loads(stdout_bytes)
    return str(status), res_payload


def _run_in_sandbox_process(
    action: str,
    payload: Any,
    *,
    entrypoint: str,
    timeout_seconds: float,
) -> tuple[str, Any]:
    """Execute ``action`` inside a killable OS child process with stripped env and CPU/file caps."""
    eff_timeout = max(0.5, float(timeout_seconds))
    ctx = _get_sandbox_mp_context()
    if ctx is None:
        return _run_in_subprocess_fallback(action, payload, entrypoint, eff_timeout)

    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(
        target=_sandbox_dispatch_worker,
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
        try:
            tag, _ = parent_conn.recv()
        except EOFError as exc:
            proc.join(timeout=2.0)
            raise RuntimeError(
                f"Sandbox worker exited during startup for '{entrypoint}' "
                f"(exitcode={proc.exitcode})."
            ) from exc
        if tag != "READY":
            raise RuntimeError(f"Unexpected sandbox handshake token: {tag!r}")

        parent_conn.send((action, payload))
        if not parent_conn.poll(eff_timeout):
            proc.kill()
            proc.join(timeout=5.0)
            raise TimeoutError(
                f"Candidate '{entrypoint}' exceeded sandbox timeout ({timeout_seconds:.1f}s)."
            )
        try:
            status, res_payload = parent_conn.recv()
        except EOFError as exc:
            proc.join(timeout=2.0)
            raise TimeoutError(
                f"Candidate '{entrypoint}' terminated in sandbox (CPU/resource limit or crash, "
                f"exitcode={proc.exitcode})."
            ) from exc
        return str(status), res_payload
    finally:
        parent_conn.close()
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=5.0)


def _raise_sandbox_error(payload: Any) -> NoReturn:
    """Re-raise serialized child-worker exceptions using standard Python error types."""
    exc_type, exc_msg = payload
    if exc_type == "ConfigError":
        raise ConfigError(exc_msg)
    if exc_type == "ValueError":
        raise ValueError(exc_msg)
    if exc_type == "TypeError":
        raise TypeError(exc_msg)
    raise RuntimeError(f"{exc_type}: {exc_msg}")


def verify_candidate_in_sandbox(
    code: str,
    entrypoint: str,
    target: str,
    df: pd.DataFrame,
    *,
    target_col: str = "y",
    time_col: str = "ds",
    id_col: str = "ts_id",
    horizon: int = 7,
    freq: str = "D",
    timeout_seconds: float = 10.0,
) -> tuple[str, Any]:
    """Compile and run Pre-Gate causality checks inside a killable isolated subprocess.

    Returns ``("OK", causal_ok)`` or ``("COMPILE_ERR", reason)``. Raises
    ``TimeoutError`` if compilation or causality checks exceed ``timeout_seconds``.
    """
    validation = validate_candidate_ast(code)
    if not validation.valid:
        raise ConfigError(f"Candidate failed AST security sandbox: {validation.reason}")

    status, payload = _run_in_sandbox_process(
        "verify",
        (code, entrypoint, target, df, target_col, time_col, id_col, horizon, freq),
        entrypoint=entrypoint,
        timeout_seconds=timeout_seconds,
    )
    if status == "OK":
        return "OK", bool(payload)
    if status == "COMPILE_ERR":
        exc_type, exc_msg = payload
        return "COMPILE_ERR", f"{exc_type}: {exc_msg}"
    exc_type, exc_msg = payload
    raise RuntimeError(f"{exc_type}: {exc_msg}")


def evaluate_model_candidate_in_sandbox(
    code: str,
    entrypoint: str,
    series_tasks: list[tuple[pd.Series, int]],
    *,
    freq: str,
    horizon: int,
    timeout_seconds: float = 10.0,
) -> list[np.ndarray]:
    """Compile and evaluate a ``BaseModel`` candidate inside a killable isolated subprocess."""
    validation = validate_candidate_ast(code)
    if not validation.valid:
        raise ConfigError(f"Candidate failed AST security sandbox: {validation.reason}")

    status, payload = _run_in_sandbox_process(
        "model_eval",
        (code, entrypoint, series_tasks, freq, horizon),
        entrypoint=entrypoint,
        timeout_seconds=timeout_seconds,
    )
    if status == "OK":
        return list(payload)
    _raise_sandbox_error(payload)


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

    status, payload = _run_in_sandbox_process(
        "call",
        (code, entrypoint, args, kwargs),
        entrypoint=entrypoint,
        timeout_seconds=timeout_seconds,
    )
    if status == "OK":
        return payload
    _raise_sandbox_error(payload)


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
            idx_dt = pd.to_datetime(s_df[time_col]) if time_col in s_df.columns else None
            y_raw = pd.to_numeric(s_df[target_col], errors="coerce").to_numpy(dtype=float)
            y_clean = pd.Series(np.where(np.isfinite(y_raw), y_raw, 0.0), index=idx_dt)

            # Build covariate matrix (existing numeric covariates or synthetic probe) to test
            # future-X causal step isolation alongside class-level state contamination.
            num_cov_cols = [
                col
                for col in s_df.columns
                if col not in (id_col, time_col, target_col)
                and pd.api.types.is_numeric_dtype(s_df[col])
            ]
            if num_cov_cols:
                x_full = (
                    s_df[num_cov_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .set_axis(idx_dt if idx_dt is not None else s_df.index, axis=0)
                )
            else:
                x_full = pd.DataFrame(
                    {"_probe_x": np.arange(len(s_df), dtype=float)},
                    index=idx_dt if idx_dt is not None else s_df.index,
                )
            x_tr = x_full.iloc[:-h].copy()
            x_fut_clean = x_full.iloc[-h:].copy()
            y_tr_clean = y_clean.iloc[:-h].copy()
            y_tr_snapshot = y_tr_clean.to_numpy(dtype=float).copy()

            ctx = ModelContext(freq=freq, horizon=h)
            m_clean = fn({}, ctx)
            accepts_x = True
            try:
                m_clean.fit(y_tr_clean, X=x_tr)
                p_clean = m_clean.predict(h, X=x_fut_clean)["yhat"].to_numpy(dtype=float)
            except TypeError:
                accepts_x = False
                m_clean = fn({}, ctx)
                m_clean.fit(y_tr_clean)
                p_clean = m_clean.predict(h)["yhat"].to_numpy(dtype=float)

            if len(p_clean) != h or not np.all(np.isfinite(p_clean)):
                return False
            if not np.array_equal(y_tr_clean.to_numpy(dtype=float), y_tr_snapshot):
                return False

            # 1. Future-covariate lookahead probe: perturbing X[t+h] must not shift yhat[0..h-2].
            if accepts_x and h >= 2:
                x_fut_pert = x_fut_clean.copy()
                x_fut_pert.iloc[-1, :] = x_fut_pert.iloc[-1, :] + 1e6
                p_fut_pert = m_clean.predict(h, X=x_fut_pert)["yhat"].to_numpy(dtype=float)
                if len(p_fut_pert) != h or not np.all(np.isfinite(p_fut_pert)):
                    return False
                if not np.allclose(
                    p_clean[:-1], p_fut_pert[:-1], atol=1e-12, rtol=1e-9, equal_nan=False
                ):
                    return False

            # 2. Adversary future-contaminated fit on a perturbed full series (distinct y values)
            # followed by a fresh clean instance to catch class-level mutable state leakage.
            y_adv = y_clean.copy()
            y_adv.iloc[-h:] = y_adv.iloc[-h:] + 1e6
            m_adv = fn({}, ctx)
            if accepts_x:
                m_adv.fit(y_adv, X=x_full.copy())
            else:
                m_adv.fit(y_adv)

            m_repeat = fn({}, ctx)
            if accepts_x:
                m_repeat.fit(y_clean.iloc[:-h].copy(), X=x_tr.copy())
                p_repeat = m_repeat.predict(h, X=x_fut_clean.copy())["yhat"].to_numpy(dtype=float)
            else:
                m_repeat.fit(y_clean.iloc[:-h].copy())
                p_repeat = m_repeat.predict(h)["yhat"].to_numpy(dtype=float)
            return bool(
                len(p_repeat) == h
                and np.all(np.isfinite(p_repeat))
                and np.allclose(p_clean, p_repeat, atol=1e-12, rtol=1e-9, equal_nan=False)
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
