"""Static AST security policy and safe symbol compiler for evolutionary code synthesis.

Enforces an exact allowlist of safe scientific modules and ``scale_forecasting``
contracts, blocks all file/network/native-library I/O and reflection dunders,
and restricts single-underscore attribute access strictly to verified
``BaseModel`` subclass ``self._*`` state and ``super().__init__``.
"""

from __future__ import annotations

import ast
import builtins
import functools
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "ALLOWED_MODULES",
    "PROHIBITED_CALLS",
    "PROHIBITED_MODULES",
    "SAFE_BUILTINS",
    "SandboxValidationResult",
    "validate_candidate_ast",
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
        "operator",
        "types",
        "gc",
        "traceback",
        "linecache",
        "weakref",
        "contextlib",
        "warnings",
        "runpy",
        "site",
        "sysconfig",
        "platform",
        "pkgutil",
        "zipimport",
        "posix",
        "nt",
        "codecs",
        "atexit",
        "faulthandler",
        "mmap",
        "bdb",
        "pdb",
        "dis",
        "ast",
        "pydoc",
        "shlex",
        "logging",
        "ssl",
        "sqlite3",
        "zipfile",
        "tarfile",
        "gzip",
        "bz2",
        "lzma",
        "csv",
        "concurrent",
        "asyncio",
        "select",
        "selectors",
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

_ALLOWED_EXACT_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "math",
        "statistics",
        "typing",
        "collections",
        "collections.abc",
        "dataclasses",
        "functools",
        "itertools",
        "numpy",
        "numpy.linalg",
        "numpy.fft",
        "numpy.random",
        "numpy.polynomial",
        "pandas",
        "pandas.api",
        "pandas.api.types",
        "pandas.tseries",
        "pandas.tseries.offsets",
        "scipy",
        "scipy.stats",
        "scipy.optimize",
        "scipy.linalg",
        "scipy.signal",
        "scipy.interpolate",
        "scipy.special",
        "scipy.spatial",
        "scipy.spatial.distance",
        "scipy.fft",
        "scipy.ndimage",
        "scipy.sparse",
        "statsmodels",
        "statsmodels.api",
        "statsmodels.tsa",
        "statsmodels.tsa.holtwinters",
        "statsmodels.tsa.seasonal",
        "statsmodels.tsa.stattools",
        "statsmodels.tsa.statespace",
        "statsmodels.tsa.statespace.sarimax",
        "statsmodels.tsa.ar_model",
        "statsmodels.tsa.arima.model",
        "statsmodels.regression.linear_model",
        "sklearn",
        "sklearn.base",
        "sklearn.cluster",
        "sklearn.decomposition",
        "sklearn.ensemble",
        "sklearn.gaussian_process",
        "sklearn.isotonic",
        "sklearn.linear_model",
        "sklearn.metrics",
        "sklearn.neighbors",
        "sklearn.pipeline",
        "sklearn.preprocessing",
        "sklearn.svm",
        "sklearn.tree",
        "scale_forecasting.models.base_model",
        "scale_forecasting.evolve.policy_weights",
        "scale_forecasting.evolve.targets",
    }
)

_ALLOWED_SF_SYMBOLS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "scale_forecasting.models.base_model": frozenset(
            {"BaseModel", "ModelContext", "DEFAULT_QUANTILES"}
        ),
        "scale_forecasting.evolve.policy_weights": frozenset({"AutoPolicyWeights"}),
        "scale_forecasting.evolve.targets": frozenset({"AutoPolicyWeights"}),
    }
)

_ALLOWED_STDLIB_SYMBOLS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "__future__": frozenset({"annotations"}),
        "typing": frozenset(
            {
                "Annotated",
                "Any",
                "Callable",
                "ClassVar",
                "Dict",
                "Final",
                "Generic",
                "Iterable",
                "Iterator",
                "List",
                "Literal",
                "Mapping",
                "MutableMapping",
                "MutableSequence",
                "Optional",
                "Protocol",
                "Sequence",
                "Set",
                "Tuple",
                "Type",
                "TypedDict",
                "TypeVar",
                "Union",
                "cast",
                "overload",
            }
        ),
        "collections": frozenset({"Counter", "OrderedDict", "defaultdict", "deque"}),
        "collections.abc": frozenset(
            {
                "Callable",
                "Collection",
                "Iterable",
                "Iterator",
                "Mapping",
                "MutableMapping",
                "MutableSequence",
                "MutableSet",
                "Sequence",
                "Set",
            }
        ),
        "dataclasses": frozenset(
            {"asdict", "astuple", "dataclass", "field", "fields", "is_dataclass", "replace"}
        ),
        "functools": frozenset({"lru_cache", "partial", "reduce", "wraps"}),
        "itertools": frozenset(
            {
                "accumulate",
                "chain",
                "combinations",
                "combinations_with_replacement",
                "compress",
                "count",
                "cycle",
                "dropwhile",
                "filterfalse",
                "groupby",
                "islice",
                "pairwise",
                "permutations",
                "product",
                "repeat",
                "starmap",
                "takewhile",
                "tee",
                "zip_longest",
            }
        ),
    }
)

_PROHIBITED_PRIVATE_ATTRS: frozenset[str] = frozenset(
    {
        "_abc_impl",
        "_builtins",
        "_ctypes",
        "_current_frames",
        "_frozen_importlib",
        "_frozen_importlib_external",
        "_getframe",
        "_imp",
        "_io",
        "_libs",
        "_modules",
        "_os",
        "_posixsubprocess",
        "_sys",
        "_thread",
    }
)

_ALLOWED_BASEMODEL_PROTECTED_ATTRS: frozenset[str] = frozenset(
    {
        "_assemble_frame",
        "_forecast_exog",
        "_forecast_index",
        "_forecast_steps",
        "_future_index",
        "_set_residuals",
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
        "attrgetter",
        "methodcaller",
        "itemgetter",
        "addaudithook",
        "audit",
        "settrace",
        "setprofile",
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
        "to_gbq",
        "to_orc",
        "to_stata",
        "to_xml",
        "read_csv",
        "read_pickle",
        "read_parquet",
        "read_json",
        "read_table",
        "read_excel",
        "read_html",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_feather",
        "read_hdf",
        "read_fwf",
        "read_xml",
        "read_clipboard",
        "read_orc",
        "read_stata",
        "read_sas",
        "read_spss",
        "read_gbq",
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
        "fromregex",
        "urlopen",
        "urlretrieve",
        "load_library",
        "as_ctypes",
        "ndpointer",
        "get_handle",
        "TextFileReader",
        "query",
    }
)

_PROHIBITED_SUBMODULE_ATTRS: frozenset[str] = frozenset(
    {
        "ctypeslib",
        "f2py",
        "distutils",
        "testing",
        "io",
        "iolib",
        "datasets",
        "externals",
        "compat",
        "lib",
        "core",
        "util",
        "utils",
        "_abc_impl",
        "operator",
        "gc",
        "inspect",
        "builtins",
        "importlib",
        "ctypes",
        "shutil",
        "tempfile",
        "glob",
        "pickle",
        "marshal",
        "codecs",
        "runpy",
        "traceback",
        "linecache",
        "code",
        "modules",
        "exc_info",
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

_PROHIBITED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__file__",
        "eval",
        "exec",
        "open",
        "compile",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
    }
)

_ALLOWED_DUNDER_ATTRS: frozenset[str] = frozenset({"__init__"})
_MAX_AST_NODES: int = 2500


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


def _validate_module_path(
    mod_name: str, violations: list[str], *, allow_sf_module: bool = True
) -> None:
    root_mod = mod_name.split(".", 1)[0] if mod_name else ""
    if root_mod in PROHIBITED_MODULES:
        violations.append(f"Prohibited import '{mod_name}'.")
    elif root_mod == "scale_forecasting" and (
        not allow_sf_module or mod_name not in _ALLOWED_SF_SYMBOLS
    ):
        violations.append(
            f"Import '{mod_name}' is not an allowed scale_forecasting sandbox contract."
        )
    elif mod_name and mod_name not in _ALLOWED_EXACT_MODULES:
        violations.append(f"Import '{mod_name}' is not in the allowed scientific module whitelist.")


def _method_rebinds_self(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if ``self`` is assigned, deleted, or overwritten in ``fn_node``."""
    return any(
        isinstance(sub, ast.Name) and sub.id == "self" and isinstance(sub.ctx, (ast.Store, ast.Del))
        for sub in ast.walk(fn_node)
    )


def _is_basemodel_subclass(class_node: ast.ClassDef) -> bool:
    """Return True when ``class_node`` inherits from ``BaseModel`` without metaclasses."""
    if class_node.keywords:
        return False
    return any(isinstance(base, ast.Name) and base.id == "BaseModel" for base in class_node.bases)


def _iter_live_nodes(stmts: Sequence[ast.stmt]) -> Sequence[ast.AST]:
    """Walk statements while skipping trivially dead constant-false branches."""
    collected: list[ast.AST] = []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.If):
            if isinstance(node.test, ast.Constant) and not node.test.value:
                for sub in node.orelse:
                    _walk(sub)
                return
            if isinstance(node.test, ast.Constant) and node.test.value:
                for sub in node.body:
                    _walk(sub)
                return
        if (
            isinstance(node, ast.While)
            and isinstance(node.test, ast.Constant)
            and not node.test.value
        ):
            for sub in node.orelse:
                _walk(sub)
            return
        collected.append(node)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for stmt in stmts:
        _walk(stmt)
    return collected


def _collect_class_self_attrs(class_node: ast.ClassDef) -> frozenset[str]:
    """Return safe single-underscore attributes written on ``self`` inside a ``BaseModel`` class."""
    if not _is_basemodel_subclass(class_node):
        return frozenset()
    assigned: set[str] = set()
    for item in class_node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not item.args.args or item.args.args[0].arg != "self":
            continue
        if _method_rebinds_self(item):
            continue
        for sub in _iter_live_nodes(item.body):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.ctx, ast.Store)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "self"
                and sub.attr.startswith("_")
                and not sub.attr.startswith("__")
                and sub.attr not in _PROHIBITED_PRIVATE_ATTRS
            ):
                assigned.add(sub.attr)
    return frozenset(assigned)


class _SandboxAstVisitor(ast.NodeVisitor):
    """Scoped AST security validator blocking disallowed imports, I/O, and ``_*`` access."""

    def __init__(self) -> None:
        self.violations: list[str] = []
        self.node_count: int = 0
        self._class_self_attrs: list[frozenset[str]] = []
        self._class_is_basemodel: list[bool] = []
        self._in_self_method: list[bool] = []

    def generic_visit(self, node: ast.AST) -> None:
        self.node_count += 1
        if self.node_count > _MAX_AST_NODES:
            self.violations.append(f"AST node count exceeds maximum limit ({_MAX_AST_NODES}).")
            return
        super().generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.keywords:
            self.violations.append("Prohibited class keyword arguments or metaclass in sandbox.")
        is_bm = _is_basemodel_subclass(node)
        self._class_is_basemodel.append(is_bm)
        self._class_self_attrs.append(_collect_class_self_attrs(node))
        self._in_self_method.append(False)
        try:
            self.generic_visit(node)
        finally:
            self._in_self_method.pop()
            self._class_self_attrs.pop()
            self._class_is_basemodel.pop()

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        in_class = bool(self._class_self_attrs) and (
            not self._in_self_method or not self._in_self_method[-1]
        )
        is_bm = bool(self._class_is_basemodel) and self._class_is_basemodel[-1]
        is_self_method = (
            in_class
            and is_bm
            and bool(node.args.args)
            and node.args.args[0].arg == "self"
            and not _method_rebinds_self(node)
        )
        self._in_self_method.append(is_self_method)
        try:
            self.generic_visit(node)
        finally:
            self._in_self_method.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_fn(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            _validate_module_path(alias.name, self.violations, allow_sf_module=False)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            self.violations.append("Prohibited relative import inside candidate sandbox.")
        mod_name = node.module or ""
        if mod_name:
            _validate_module_path(mod_name, self.violations, allow_sf_module=True)
        allowed_sf = _ALLOWED_SF_SYMBOLS.get(mod_name)
        allowed_stdlib = _ALLOWED_STDLIB_SYMBOLS.get(mod_name)
        for alias in node.names:
            sym = alias.name
            if sym == "*":
                self.violations.append("Prohibited wildcard import inside candidate sandbox.")
            elif sym.startswith("_"):
                self.violations.append(f"Prohibited private symbol import '{sym}'.")
            elif (
                sym in PROHIBITED_MODULES
                or sym in PROHIBITED_CALLS
                or sym in _PROHIBITED_IO_METHODS
                or sym in _PROHIBITED_SUBMODULE_ATTRS
            ):
                self.violations.append(f"Prohibited symbol import '{sym}'.")
            elif allowed_sf is not None and sym not in allowed_sf:
                self.violations.append(
                    f"Prohibited symbol '{sym}' from scale_forecasting contract '{mod_name}'."
                )
            elif allowed_stdlib is not None and sym not in allowed_stdlib:
                self.violations.append(
                    f"Prohibited symbol '{sym}' from stdlib module '{mod_name}'."
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in PROHIBITED_CALLS:
            self.violations.append(f"Prohibited function call '{node.func.id}()'.")
        elif isinstance(node.func, ast.Attribute):
            attr_name = node.func.attr
            if attr_name in PROHIBITED_CALLS:
                self.violations.append(f"Prohibited method call '.{attr_name}()'.")
            if attr_name in _PROHIBITED_IO_METHODS:
                self.violations.append(f"Prohibited file/network I/O method call '.{attr_name}()'.")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr = node.attr
        if (
            attr in _PROHIBITED_DUNDER_ATTRS
            or attr in _PROHIBITED_IO_METHODS
            or attr in _PROHIBITED_SUBMODULE_ATTRS
            or attr in PROHIBITED_CALLS
        ):
            self.violations.append(f"Prohibited attribute access '.{attr}'.")
        elif attr.startswith("_"):
            in_self = bool(self._in_self_method) and self._in_self_method[-1]
            is_super_init = (
                in_self
                and attr in _ALLOWED_DUNDER_ATTRS
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "super"
            )
            class_attrs = self._class_self_attrs[-1] if self._class_self_attrs else frozenset()
            is_safe_self_attr = (
                in_self
                and not attr.startswith("__")
                and attr not in _PROHIBITED_PRIVATE_ATTRS
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and (attr in _ALLOWED_BASEMODEL_PROTECTED_ATTRS or attr in class_attrs)
            )
            if not (is_super_init or is_safe_self_attr):
                self.violations.append(f"Prohibited attribute access '.{attr}'.")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in _PROHIBITED_IDENTIFIERS:
            self.violations.append(f"Prohibited identifier '{node.id}'.")
        self.generic_visit(node)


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

    visitor = _SandboxAstVisitor()
    visitor.visit(tree)
    return SandboxValidationResult(
        valid=(len(visitor.violations) == 0),
        violations=tuple(dict.fromkeys(visitor.violations)),
        ast_node_count=visitor.node_count,
    )


def _safe_import(
    name: str,
    globals_dict: Mapping[str, Any] | None = None,
    locals_dict: Mapping[str, Any] | None = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    """Restricted ``__import__`` hook permitting only ``_ALLOWED_EXACT_MODULES``."""
    if level > 0:
        raise ImportError("Sandbox blocked relative import.")
    root = name.split(".", 1)[0]
    if root in PROHIBITED_MODULES or name not in _ALLOWED_EXACT_MODULES:
        raise ImportError(f"Sandbox blocked import of disallowed module '{name}'.")
    allowed_sf = _ALLOWED_SF_SYMBOLS.get(name)
    allowed_stdlib = _ALLOWED_STDLIB_SYMBOLS.get(name)
    if root == "scale_forecasting" and (allowed_sf is None or not fromlist):
        raise ImportError(f"Sandbox blocked import of disallowed submodule '{name}'.")
    for sym in fromlist or ():
        if (
            sym == "*"
            or sym.startswith("_")
            or sym in PROHIBITED_MODULES
            or sym in PROHIBITED_CALLS
            or sym in _PROHIBITED_IO_METHODS
            or sym in _PROHIBITED_SUBMODULE_ATTRS
            or (allowed_sf is not None and sym not in allowed_sf)
            or (allowed_stdlib is not None and sym not in allowed_stdlib)
        ):
            raise ImportError(f"Sandbox blocked import of disallowed symbol '{sym}' from '{name}'.")
    mod = builtins.__import__(name, globals_dict, locals_dict, fromlist, level)
    if allowed_stdlib is not None:
        safe_ns = {sym: getattr(mod, sym) for sym in allowed_stdlib if hasattr(mod, sym)}
        return types.SimpleNamespace(**safe_ns)
    return mod


def _safe_build_class(func: Any, name: str, *bases: Any, **kwds: Any) -> Any:
    """Create a candidate class and guard instance methods against foreign receivers."""
    if kwds:
        raise PermissionError("Sandbox blocked custom class keyword arguments or metaclasses.")
    cls = builtins.__build_class__(func, name, *bases)
    for attr_name, raw_attr in list(cls.__dict__.items()):
        if isinstance(raw_attr, types.FunctionType):

            def _make_guarded(target_fn: types.FunctionType, owner_cls: type[Any]) -> Any:
                @functools.wraps(target_fn)
                def _guarded(*args: Any, **kwargs: Any) -> Any:
                    if not args or not isinstance(args[0], owner_cls):
                        raise PermissionError(
                            "Sandbox blocked unbound method call on "
                            f"non-{owner_cls.__name__} receiver."
                        )
                    return target_fn(*args, **kwargs)

                return _guarded

            setattr(cls, attr_name, _make_guarded(raw_attr, cls))
    return cls


def _safe_type(obj: Any) -> type[Any]:
    """Single-argument ``type(obj)`` inspection only (blocks 3-arg dynamic class creation)."""
    return type(obj)


SAFE_BUILTINS: Mapping[str, Any] = MappingProxyType(
    {
        "__build_class__": _safe_build_class,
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
        "type": _safe_type,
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
