"""Immutable static security policy tables for evolutionary code synthesis.

Defines the exact allowlists of scientific modules, ``scale_forecasting``
contracts, and curated stdlib symbols, alongside the prohibited module,
call, I/O method, reflection dunder, and private-attribute deny lists.
"""

from __future__ import annotations

import dataclasses as _dataclasses
import functools as _functools
import sys as _sys
import types as _types
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

__all__ = [
    "ALLOWED_BASEMODEL_METHOD_DECORATORS",
    "ALLOWED_BASEMODEL_PROTECTED_ATTRS",
    "ALLOWED_DUNDER_ATTRS",
    "ALLOWED_DUNDER_DEFS",
    "ALLOWED_EXACT_MODULES",
    "ALLOWED_MODULES",
    "ALLOWED_SF_SYMBOLS",
    "ALLOWED_STDLIB_SYMBOLS",
    "BLOCKED_MODULE_ATTRS",
    "MAX_AST_NODES",
    "PROHIBITED_CALLS",
    "PROHIBITED_DUNDER_ATTRS",
    "PROHIBITED_IDENTIFIERS",
    "PROHIBITED_IO_METHODS",
    "PROHIBITED_MODULES",
    "PROHIBITED_PRIVATE_ATTRS",
    "PROHIBITED_SUBMODULE_ATTRS",
    "PROTECTED_CONTRACT_NAMES",
    "SAFE_BUILTIN_BASES",
    "SAFE_CLASS_META_DUNDERS",
    "SAFE_SCIENTIFIC_ROOTS",
    "SANDBOX_MODULE_NAME",
    "SafeModuleProxyBase",
    "contains_unguarded_callable",
    "guarded_instance_getattribute",
    "is_dataclass_codegen_active",
    "make_classmethod_guard",
    "make_instance_guard",
    "make_staticmethod_guard",
    "safe_dataclass",
    "safe_type",
]

SANDBOX_MODULE_NAME: str = "scale_forecasting_evolve_sandbox"
ALLOWED_BASEMODEL_METHOD_DECORATORS: frozenset[str] = frozenset(
    {"property", "staticmethod", "classmethod"}
)
SAFE_CLASS_META_DUNDERS: frozenset[str] = frozenset(
    {
        "__module__",
        "__qualname__",
        "__doc__",
        "__annotations__",
        "__dict__",
        "__weakref__",
        "__firstlineno__",
        "__static_attributes__",
        "__slots__",
        "__abstractmethods__",
        "__orig_bases__",
        "__parameters__",
    }
)
SAFE_BUILTIN_BASES: tuple[type[Any], ...] = (
    object,
    Exception,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    RuntimeError,
    ZeroDivisionError,
    ArithmeticError,
)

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
        "patsy",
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

ALLOWED_EXACT_MODULES: frozenset[str] = frozenset(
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

ALLOWED_SF_SYMBOLS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "scale_forecasting.models.base_model": frozenset(
            {"BaseModel", "ModelContext", "DEFAULT_QUANTILES"}
        ),
        "scale_forecasting.evolve.policy_weights": frozenset({"AutoPolicyWeights"}),
        "scale_forecasting.evolve.targets": frozenset({"AutoPolicyWeights"}),
    }
)

ALLOWED_STDLIB_SYMBOLS: Mapping[str, frozenset[str]] = MappingProxyType(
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

PROHIBITED_PRIVATE_ATTRS: frozenset[str] = frozenset(
    {
        "_abc_impl",
        "_builtins",
        "_class",
        "_code",
        "_config",
        "_ctypes",
        "_current_frames",
        "_dict",
        "_file",
        "_frame",
        "_frozen_importlib",
        "_frozen_importlib_external",
        "_func",
        "_getframe",
        "_globals",
        "_imp",
        "_io",
        "_libs",
        "_loader",
        "_locals",
        "_module",
        "_modules",
        "_origin",
        "_os",
        "_package",
        "_path",
        "_posixsubprocess",
        "_self",
        "_spec",
        "_sys",
        "_thread",
    }
)

PROTECTED_CONTRACT_NAMES: frozenset[str] = frozenset(
    {
        "BaseModel",
        "ModelContext",
        "DEFAULT_QUANTILES",
        "AutoPolicyWeights",
        "property",
        "staticmethod",
        "classmethod",
        "super",
    }
)

SAFE_SCIENTIFIC_ROOTS: frozenset[str] = frozenset(
    {"numpy", "pandas", "scipy", "statsmodels", "sklearn", "math", "statistics"}
)

ALLOWED_BASEMODEL_PROTECTED_ATTRS: frozenset[str] = frozenset(
    {
        "_assemble_frame",
        "_forecast_exog",
        "_forecast_index",
        "_forecast_steps",
        "_future_index",
        "_gap_exog",
        "_last_date",
        "_origin_offset",
        "_residuals",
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

PROHIBITED_IO_METHODS: frozenset[str] = frozenset(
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
        "load_pickle",
        "load_npz",
        "load_svmlight_file",
        "dump",
        "dumps",
        "dump_svmlight_file",
        "save",
        "saves",
        "save_pickle",
        "save_npz",
        "save_results",
        "savez",
        "savez_compressed",
        "pickle",
        "unpickle",
        "HDFStore",
        "ExcelFile",
        "ExcelWriter",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "recfromcsv",
        "recfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "fromregex",
        "urlopen",
        "urlretrieve",
        "fetch_openml",
        "load_library",
        "as_ctypes",
        "ndpointer",
        "get_handle",
        "TextFileReader",
        "DataSource",
        "open_memmap",
        "from_formula",
        "dmatrices",
        "dmatrix",
        "build_design_matrices",
        "get_rdataset",
        "show_versions",
        "webdoc",
        "safe_eval",
        "eval",
        "query",
    }
)

PROHIBITED_SUBMODULE_ATTRS: frozenset[str] = frozenset(
    {
        "ctypeslib",
        "f2py",
        "distutils",
        "testing",
        "io",
        "iolib",
        "datasets",
        "formula",
        "patsy",
        "webdoc",
        "externals",
        "compat",
        "lib",
        "core",
        "util",
        "utils",
        "_abc_impl",
        "_config",
        "dataclasses",
        "pyarrow",
        "joblib",
        "cloudpickle",
        "dill",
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

PROHIBITED_DUNDER_ATTRS: frozenset[str] = frozenset(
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
        "fget",
        "fset",
        "fdel",
        "os",
        "sys",
        "subprocess",
        "urllib",
        "socket",
        "pathlib",
    }
)

PROHIBITED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__file__",
        "__sf_assert_basemodel__",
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

ALLOWED_DUNDER_ATTRS: frozenset[str] = frozenset({"__init__"})
ALLOWED_DUNDER_DEFS: frozenset[str] = frozenset(
    {
        "__init__",
        "__repr__",
        "__str__",
        "__len__",
        "__call__",
        "__eq__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
    }
)
MAX_AST_NODES: int = 2500

BLOCKED_MODULE_ATTRS: frozenset[str] = (
    PROHIBITED_CALLS
    | PROHIBITED_IO_METHODS
    | PROHIBITED_SUBMODULE_ATTRS
    | PROHIBITED_DUNDER_ATTRS
    | PROHIBITED_PRIVATE_ATTRS
)

_ALLOWED_DATACLASS_KWARGS: frozenset[str] = frozenset(
    {
        "init",
        "repr",
        "eq",
        "order",
        "unsafe_hash",
        "frozen",
        "match_args",
        "kw_only",
        "slots",
        "weakref_slot",
    }
)
_dataclass_codegen_depth: int = 0


def is_dataclass_codegen_active() -> bool:
    """Return True only while :func:`safe_dataclass` is executing stdlib dataclass generation."""
    return _dataclass_codegen_depth > 0


def safe_dataclass(cls: Any = None, /, **kwargs: Any) -> Any:
    """Sandboxed wrapper around :func:`dataclasses.dataclass` for candidate helper classes."""
    unknown_keys = sorted(set(kwargs) - _ALLOWED_DATACLASS_KWARGS)
    if unknown_keys:
        raise TypeError(f"Unsupported dataclass keyword arguments: {', '.join(unknown_keys)}")

    def _apply(target: Any) -> Any:
        global _dataclass_codegen_depth
        if not isinstance(target, type) or (
            getattr(target, "__module__", "") != SANDBOX_MODULE_NAME
        ):
            raise PermissionError("Sandbox blocked @dataclass on non-sandbox class.")
        added_mod = False
        if SANDBOX_MODULE_NAME not in _sys.modules:
            _sys.modules[SANDBOX_MODULE_NAME] = _types.ModuleType(SANDBOX_MODULE_NAME)
            added_mod = True
        _dataclass_codegen_depth += 1
        try:
            return _dataclasses.dataclass(target, **kwargs)
        finally:
            _dataclass_codegen_depth -= 1
            if added_mod:
                _sys.modules.pop(SANDBOX_MODULE_NAME, None)

    return _apply if cls is None else _apply(cls)


class SafeModuleProxyBase:
    """Marker base for read-only curated module proxies inside the sandbox."""

    __slots__ = ()


def contains_unguarded_callable(val: Any, *, depth: int = 0) -> bool:
    """Return True if a container class attribute conceals an unguarded callable or descriptor."""
    if depth > 8:
        return True
    if isinstance(val, (_types.FunctionType, property, classmethod, staticmethod)):
        return True
    if isinstance(val, dict):
        return any(
            contains_unguarded_callable(k, depth=depth + 1)
            or contains_unguarded_callable(v, depth=depth + 1)
            for k, v in val.items()
        )
    if isinstance(val, (list, tuple, set, frozenset)):
        return any(contains_unguarded_callable(item, depth=depth + 1) for item in val)
    return any(hasattr(type(val), d) for d in ("__get__", "__set__", "__delete__"))


def make_instance_guard(target_fn: Any, owner_cls: type[Any]) -> Any:
    """Wrap an instance callable so its receiver must be an instance of ``owner_cls``."""

    @_functools.wraps(target_fn)
    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if not args or not isinstance(args[0], owner_cls):
            raise PermissionError(
                f"Sandbox blocked unbound method call on non-{owner_cls.__name__} receiver."
            )
        return target_fn(*args, **kwargs)

    return _guarded


def make_classmethod_guard(target_fn: Any, owner_cls: type[Any]) -> Any:
    """Wrap a classmethod callable so its receiver must be ``owner_cls`` or a subclass."""

    @_functools.wraps(target_fn)
    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if not args or not isinstance(args[0], type) or not issubclass(args[0], owner_cls):
            raise PermissionError(
                f"Sandbox blocked classmethod call on non-{owner_cls.__name__} receiver."
            )
        return target_fn(*args, **kwargs)

    return _guarded


def make_staticmethod_guard(target_fn: Any, owner_cls: type[Any]) -> Any:
    """Wrap a staticmethod callable to block module receivers and foreign ``self`` arguments."""
    code_obj = getattr(target_fn, "__code__", None)
    varnames: tuple[str, ...] = tuple(getattr(code_obj, "co_varnames", ()))
    first_is_self = bool(varnames) and varnames[0] == "self"

    @_functools.wraps(target_fn)
    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if first_is_self and (not args or not isinstance(args[0], owner_cls)):
            raise PermissionError(
                f"Sandbox blocked staticmethod call on non-{owner_cls.__name__} receiver."
            )
        for arg in (*args, *kwargs.values()):
            if isinstance(arg, (_types.ModuleType, SafeModuleProxyBase)):
                raise PermissionError("Sandbox blocked module argument in staticmethod.")
        return target_fn(*args, **kwargs)

    return _guarded


def guarded_instance_getattribute(self: Any, name: str) -> Any:
    """Block runtime access to inherited foreign private ``_*`` attributes on sandbox instances."""
    if name.startswith("_") and not name.startswith("__"):
        if name in PROHIBITED_PRIVATE_ATTRS:
            raise PermissionError(f"Sandbox blocked private attribute '{name}'.")
        if name not in ALLOWED_BASEMODEL_PROTECTED_ATTRS:
            inst_dict = object.__getattribute__(self, "__dict__")
            if name not in inst_dict:
                own_defined = any(
                    getattr(cls_entry, "__module__", "") == SANDBOX_MODULE_NAME
                    and name in cls_entry.__dict__
                    for cls_entry in type(self).__mro__
                )
                if not own_defined:
                    raise PermissionError(f"Sandbox blocked inherited private attribute '{name}'.")
    return object.__getattribute__(self, name)


def safe_type(obj: Any) -> type[Any]:
    """Single-argument ``type(obj)`` inspection only (blocks 3-arg dynamic class creation)."""
    return type(obj)
