"""Isolated subprocess timeout executor and temporal lookahead leak detector.

Re-exports the static AST security policy from :mod:`.sandbox_ast` and pairs it
with two runtime enforcement layers before any cross-validation fold is scored:

1. **Isolated Subprocess Execution (:func:`execute_in_sandbox`):** Runs both
   ``exec()`` and ``entrypoint(*args, **kwargs)`` inside a spawned child process
   with stripped environment variables, ``RLIMIT_CPU`` / ``RLIMIT_FSIZE=0``, a
   child-only ``sys.addaudithook`` guard, and a strict wall-clock timer with
   ``proc.kill()`` on timeout.
2. **Temporal Causality & Future-Leakage Detector (:func:`verify_no_future_leakage`):**
   Perturbs suffix target windows across the forecast tail with ``+1e6`` sentinel
   noise (handling ``NaN`` tails) and verifies that all non-target columns remain
   strictly causal across every tail offset.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import io
import math
import multiprocessing
import os
import pickle
import statistics
import subprocess
import sys
import threading
import types
from typing import Any, NoReturn

import numpy as np
import pandas as pd
import scipy
from scipy import stats as scipy_stats

from ..errors import ConfigError, get_logger
from ..models.base_model import DEFAULT_QUANTILES, BaseModel, ModelContext
from ._sandbox_wire import dumps_safe_wire, loads_safe_wire
from .policy_weights import AutoPolicyWeights
from .sandbox_ast import (
    ALLOWED_MODULES,
    PROHIBITED_CALLS,
    PROHIBITED_MODULES,
    SAFE_BUILTINS,
    SandboxValidationResult,
    compile_sandbox_code,
    validate_candidate_ast,
    wrap_safe_module,
)
from .sandbox_policy import SANDBOX_MODULE_NAME, is_dataclass_codegen_active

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
_BLOCKED_AUDIT_PREFIXES: tuple[str, ...] = (
    "pickle.find_class",
    "code.__new__",
    "ctypes.",
    "subprocess.",
    "socket.",
    "urllib.",
    "http.",
    "os.system",
    "os.popen",
    "os.exec",
    "os.spawn",
    "os.fork",
    "os.posix_spawn",
    "os.open",
    "os.remove",
    "os.unlink",
    "os.rename",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.utime",
    "os.truncate",
    "os.symlink",
    "os.link",
    "os.chroot",
    "os.kill",
    "os.putenv",
    "os.unsetenv",
    "os.walk",
    "shutil.",
    "glob.",
    "gc.",
    "sys._current_frames",
    "sys.settrace",
    "sys.setprofile",
    "sys.addaudithook",
)
_BLOCKED_AUDIT_IMPORT_MODULES: frozenset[str] = frozenset(
    {
        "pyarrow.fs",
        "pyarrow._fs",
        "pyarrow.filesystem",
        "pickle",
        "_pickle",
        "marshal",
        "shelve",
        "ctypes",
        "_ctypes",
        "socket",
        "_socket",
        "urllib",
        "http",
        "subprocess",
        "_posixsubprocess",
    }
)
_PATH_RESTRICTED_AUDIT_EVENTS: frozenset[str] = frozenset(
    {"os.listdir", "os.scandir", "os.stat", "os.lstat"}
)
_SAFE_GETFRAME_STDLIB_NAMES: frozenset[str] = frozenset(
    {"typing.py", "warnings.py", "dataclasses.py"}
)

_forkserver_lock = threading.Lock()
_forkserver_ctx: Any = None
_child_audit_armed: bool = False
_child_compile_locked: bool = False
_child_exec_locked: bool = False
_allowed_exec_code: Any = None


def compile_candidate_symbol(code: str, entrypoint: str) -> Any:
    """Validate ``code`` with :func:`validate_candidate_ast` and return ``entrypoint``."""
    global _allowed_exec_code, _child_compile_locked, _child_exec_locked
    validation, compiled = compile_sandbox_code(code)
    if not validation.valid or compiled is None:
        raise ConfigError(f"Candidate failed AST security sandbox: {validation.reason}")

    safe_np = wrap_safe_module(np)
    safe_pd = wrap_safe_module(pd)
    sandbox_mod = types.ModuleType(SANDBOX_MODULE_NAME)
    env: dict[str, Any] = sandbox_mod.__dict__
    env.update(
        {
            "__name__": SANDBOX_MODULE_NAME,
            "__builtins__": dict(SAFE_BUILTINS),
            "np": safe_np,
            "numpy": safe_np,
            "pd": safe_pd,
            "pandas": safe_pd,
            "math": wrap_safe_module(math),
            "statistics": wrap_safe_module(statistics),
            "scipy": wrap_safe_module(scipy),
            "stats": wrap_safe_module(scipy_stats),
            "BaseModel": BaseModel,
            "ModelContext": ModelContext,
            "DEFAULT_QUANTILES": DEFAULT_QUANTILES,
            "AutoPolicyWeights": AutoPolicyWeights,
        }
    )
    prev_mod = sys.modules.get(SANDBOX_MODULE_NAME)
    sys.modules[SANDBOX_MODULE_NAME] = sandbox_mod
    if _child_audit_armed:
        _child_compile_locked = True
        _allowed_exec_code = compiled
    try:
        exec(compiled, env)
    finally:
        if _child_audit_armed:
            _allowed_exec_code = None
            _child_exec_locked = True
        if prev_mod is None:
            sys.modules.pop(SANDBOX_MODULE_NAME, None)
        else:
            sys.modules[SANDBOX_MODULE_NAME] = prev_mod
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


def _preimport_validated_modules(code: str) -> None:
    """Pre-import AST-validated candidate modules before arming the permanent audit hook."""
    validation = validate_candidate_ast(code)
    if not validation.valid:
        return
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    modules_to_load: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules_to_load.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules_to_load.append(node.module)
    for mod_name in dict.fromkeys(modules_to_load):
        if mod_name == "__future__" or mod_name in sys.modules:
            continue
        try:
            importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001 - candidate exec reports missing imports cleanly
            _log.debug("Pre-import of validated sandbox module %r skipped: %r", mod_name, exc)


def _install_child_audit_hook() -> None:
    """Install a permanent child-only ``sys.addaudithook`` blocking escapes irrevocably."""
    global _child_audit_armed
    allowed_prefixes = tuple(
        os.path.realpath(p)
        for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(__file__))
        if p
    )

    stdlib_prefixes = tuple(
        os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix) if p
    )
    safe_pkg_roots: list[str] = []
    for _pkg in (np, pd, scipy):
        _pkg_file = getattr(_pkg, "__file__", None)
        if isinstance(_pkg_file, str):
            safe_pkg_roots.append(os.path.realpath(os.path.dirname(_pkg_file)) + os.sep)
    for _pkg_name in ("sklearn", "statsmodels"):
        _pkg_mod = sys.modules.get(_pkg_name)
        _pkg_file = getattr(_pkg_mod, "__file__", None) if _pkg_mod is not None else None
        if isinstance(_pkg_file, str):
            safe_pkg_roots.append(os.path.realpath(os.path.dirname(_pkg_file)) + os.sep)
    safe_pkg_roots_tuple = tuple(dict.fromkeys(safe_pkg_roots))
    disallowed_lazy_segments = (
        f"{os.sep}formula{os.sep}",
        f"{os.sep}patsy{os.sep}",
        f"{os.sep}testing{os.sep}",
        f"{os.sep}io{os.sep}",
        f"{os.sep}datasets{os.sep}",
    )

    def _is_allowed_lazy_module_exec(args: tuple[Any, ...]) -> bool:
        if not args or not isinstance(args[0], types.CodeType):
            return False
        code_obj = args[0]
        filename = getattr(code_obj, "co_filename", None)
        if (
            code_obj.co_name != "<module>"
            or not isinstance(filename, str)
            or not filename.endswith(".py")
        ):
            return False
        norm_path = os.path.normpath(os.path.abspath(filename))
        if any(seg in norm_path for seg in disallowed_lazy_segments):
            return False
        return any(norm_path.startswith(root) for root in safe_pkg_roots_tuple)

    def _is_allowed_path(path_arg: Any) -> bool:
        if not isinstance(path_arg, (str, bytes, os.PathLike)):
            return False
        resolved = os.path.realpath(os.fsdecode(path_arg))
        return any(
            resolved == root or resolved.startswith(root + os.sep) for root in allowed_prefixes
        )

    def _is_blocked_import(mod_arg: Any) -> bool:
        if not isinstance(mod_arg, str) or not mod_arg:
            return False
        for blocked in _BLOCKED_AUDIT_IMPORT_MODULES:
            if mod_arg == blocked or mod_arg.startswith(blocked + "."):
                return True
        return False

    def _is_safe_stdlib_getframe(args: tuple[Any, ...]) -> bool:
        if not args:
            return False
        frame = args[0]
        code_obj = getattr(frame, "f_code", None)
        filename = getattr(code_obj, "co_filename", None)
        if (
            not isinstance(filename, str)
            or os.path.basename(filename) not in _SAFE_GETFRAME_STDLIB_NAMES
        ):
            return False
        resolved = os.path.realpath(filename)
        return any(resolved.startswith(root + os.sep) for root in stdlib_prefixes)

    def _is_allowed_dataclass_compile(args: tuple[Any, ...]) -> bool:
        if not is_dataclass_codegen_active() or len(args) < 2 or args[1] != "<string>":
            return False
        src = args[0]
        if isinstance(src, bytes):
            text = src.decode("utf-8", errors="ignore")
        elif isinstance(src, str):
            text = src
        else:
            return False
        if not text.startswith("def __create_fn__("):
            return False
        return not any(tok in text for tok in ("__import__", "eval(", "exec(", "open("))

    def _is_allowed_dataclass_exec(args: tuple[Any, ...]) -> bool:
        if not is_dataclass_codegen_active() or not args or not isinstance(args[0], types.CodeType):
            return False
        code_obj = args[0]
        return (
            code_obj.co_name == "<module>"
            and code_obj.co_filename == "<string>"
            and "__create_fn__" in code_obj.co_names
        )

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event.startswith(_BLOCKED_AUDIT_PREFIXES):
            raise PermissionError(f"Sandbox audit hook blocked '{event}'.")
        if event == "compile" and _child_compile_locked and not _is_allowed_dataclass_compile(args):
            raise PermissionError("Sandbox audit hook blocked 'compile' after candidate setup.")
        if event == "exec":
            if _child_exec_locked:
                if not (_is_allowed_lazy_module_exec(args) or _is_allowed_dataclass_exec(args)):
                    raise PermissionError(
                        "Sandbox audit hook blocked 'exec' after candidate setup."
                    )
            elif _allowed_exec_code is not None and (
                not args
                or (
                    args[0] is not _allowed_exec_code
                    and not _is_allowed_lazy_module_exec(args)
                    and not _is_allowed_dataclass_exec(args)
                )
            ):
                raise PermissionError(
                    "Sandbox audit hook blocked unexpected 'exec' during candidate setup."
                )
        if event == "import" and args and _is_blocked_import(args[0]):
            raise PermissionError(f"Sandbox audit hook blocked import of '{args[0]}'.")
        if event == "sys._getframe" and not _is_safe_stdlib_getframe(args):
            raise PermissionError("Sandbox audit hook blocked 'sys._getframe'.")
        if event in _PATH_RESTRICTED_AUDIT_EVENTS:
            path_arg = args[0] if args else None
            if not _is_allowed_path(path_arg):
                raise PermissionError(f"Sandbox audit hook blocked '{event}' outside runtime root.")
        if event == "open" and args:
            path_arg = args[0]
            mode_arg = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
            if any(flag in mode_arg for flag in ("w", "a", "x", "+")):
                raise PermissionError(f"Sandbox audit hook blocked write open ({mode_arg!r}).")
            if isinstance(path_arg, int) or not _is_allowed_path(path_arg):
                raise PermissionError("Sandbox audit hook blocked host file read.")

    _child_audit_armed = True
    sys.addaudithook(_audit_hook)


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


def _extract_payload_code(action: str, payload: Any) -> str | None:
    """Return candidate source code from ``payload`` when available."""
    if action in ("call", "verify", "model_eval") and isinstance(payload, tuple) and payload:
        first = payload[0]
        if isinstance(first, str):
            return first
    return None


def _pack_child_response(status: str, result: Any) -> bytes:
    """Encode a child response into passive wire bytes, rejecting disallowed return types."""
    try:
        return dumps_safe_wire((status, result))
    except BaseException as exc:  # noqa: BLE001 - reject disallowed objects cleanly inside child
        _log.debug(
            "Sandbox child wire serialization rejected result: %s: %s", type(exc).__name__, exc
        )
        return dumps_safe_wire(("ERR", (type(exc).__name__, str(exc))))


def _sandbox_dispatch_worker(conn: Any, cpu_limit_s: int) -> None:
    """Child entrypoint for multiprocessing-isolated candidate execution."""
    conn.send_bytes(b"READY")
    if not conn.poll(_CHILD_STARTUP_TIMEOUT_S):
        return
    action, payload = conn.recv()
    _scrub_child_environment()
    _apply_child_rlimits(cpu_limit_s)
    candidate_code = _extract_payload_code(action, payload)
    if candidate_code:
        _preimport_validated_modules(candidate_code)
    _install_child_audit_hook()
    with contextlib.redirect_stdout(io.StringIO()):
        status, result = _execute_sandbox_action(action, payload)
    conn.send_bytes(_pack_child_response(status, result))


def _run_stdio_worker() -> None:
    """Child entrypoint for the ``subprocess.Popen`` fallback (e.g. ``<stdin>`` hosts)."""
    out_stream = sys.stdout.buffer
    action, cpu_limit_s, payload = pickle.loads(sys.stdin.buffer.read())
    _scrub_child_environment()
    _apply_child_rlimits(cpu_limit_s)
    candidate_code = _extract_payload_code(action, payload)
    if candidate_code:
        _preimport_validated_modules(candidate_code)
    _install_child_audit_hook()
    with contextlib.redirect_stdout(io.StringIO()):
        status, result = _execute_sandbox_action(action, payload)
    out_stream.write(_pack_child_response(status, result))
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
    status, res_payload = loads_safe_wire(stdout_bytes)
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
            ready_token = parent_conn.recv_bytes()
        except EOFError as exc:
            proc.join(timeout=2.0)
            raise RuntimeError(
                f"Sandbox worker exited during startup for '{entrypoint}' "
                f"(exitcode={proc.exitcode})."
            ) from exc
        if ready_token != b"READY":
            raise RuntimeError(f"Unexpected sandbox handshake token: {ready_token!r}")

        parent_conn.send((action, payload))
        if not parent_conn.poll(eff_timeout):
            proc.kill()
            proc.join(timeout=5.0)
            raise TimeoutError(
                f"Candidate '{entrypoint}' exceeded sandbox timeout ({timeout_seconds:.1f}s)."
            )
        try:
            raw_reply = parent_conn.recv_bytes()
        except EOFError as exc:
            proc.join(timeout=2.0)
            raise TimeoutError(
                f"Candidate '{entrypoint}' terminated in sandbox (CPU/resource limit or crash, "
                f"exitcode={proc.exitcode})."
            ) from exc
        status, res_payload = loads_safe_wire(raw_reply)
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
    """Verify perturbing tail target windows never leaks into earlier or same-step features."""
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

    series_spans: list[tuple[np.ndarray, int]] = []
    for _, grp in work.groupby(id_col, sort=False):
        idx = grp.index.to_numpy()
        if len(idx) >= 2:
            eff_h = min(h, max(1, len(idx) // 2))
            series_spans.append((idx, eff_h))
    if not series_spans:
        return False

    def _invoke_feature(frame: pd.DataFrame) -> pd.DataFrame | None:
        try:
            res = fn(frame)
        except TypeError:
            try:
                res = fn(frame, None)
            except Exception as exc:  # noqa: BLE001 - candidate raised during causality check
                _log.debug("Feature causality verification failed (2-arg): %r", exc)
                return None
        except Exception as exc:  # noqa: BLE001 - candidate raised during causality check
            _log.debug("Feature causality verification failed: %r", exc)
            return None
        return res if isinstance(res, pd.DataFrame) else None

    out_clean = _invoke_feature(work.copy())
    if out_clean is None or len(out_clean) != len(work):
        return False

    max_eff_h = max(eff_h for _, eff_h in series_spans)
    if max_eff_h <= 16:
        offsets: tuple[int, ...] = tuple(range(max_eff_h))
    else:
        sampled = {0, 1, max_eff_h - 1}
        sampled.update(int(x) for x in np.linspace(0, max_eff_h - 1, 16, dtype=int))
        offsets = tuple(sorted(sampled))

    for offset in offsets:
        prefix_mask = np.ones(len(work), dtype=bool)
        boundary_mask = np.zeros(len(work), dtype=bool)
        df_perturbed = work.copy()
        df_perturbed[target_col] = pd.to_numeric(df_perturbed[target_col], errors="coerce").astype(
            float
        )
        for idx, eff_h in series_spans:
            if offset >= eff_h:
                continue
            tail_idx = idx[-eff_h + offset :]
            prefix_mask[tail_idx] = False
            boundary_mask[tail_idx[0]] = True
            tail_vals = df_perturbed.loc[tail_idx, target_col].to_numpy(dtype=float)
            finite_tail = np.where(np.isfinite(tail_vals), tail_vals, 0.0)
            df_perturbed.loc[tail_idx, target_col] = finite_tail + 1e6

        out_perturbed = _invoke_feature(df_perturbed)
        if out_perturbed is None or len(out_perturbed) != len(work):
            return False
        if list(out_clean.columns) != list(out_perturbed.columns):
            return False

        for col in out_clean.columns:
            if col in (id_col, time_col):
                continue
            check_mask = prefix_mask if col == target_col else (prefix_mask | boundary_mask)
            s_clean = out_clean[col].iloc[check_mask]
            s_pert = out_perturbed[col].iloc[check_mask]
            if pd.api.types.is_numeric_dtype(s_clean) or pd.api.types.is_numeric_dtype(s_pert):
                a_clean = pd.to_numeric(s_clean, errors="coerce").to_numpy(dtype=float)
                a_pert = pd.to_numeric(s_pert, errors="coerce").to_numpy(dtype=float)
                if not np.allclose(a_clean, a_pert, atol=1e-12, rtol=1e-9, equal_nan=True):
                    return False
            elif not s_clean.astype(str).equals(s_pert.astype(str)):
                return False

    return True
