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

from .sandbox_policy import (
    ALLOWED_BASEMODEL_PROTECTED_ATTRS,
    ALLOWED_DUNDER_ATTRS,
    ALLOWED_DUNDER_DEFS,
    ALLOWED_EXACT_MODULES,
    ALLOWED_MODULES,
    ALLOWED_SF_SYMBOLS,
    ALLOWED_STDLIB_SYMBOLS,
    BLOCKED_MODULE_ATTRS,
    MAX_AST_NODES,
    PROHIBITED_CALLS,
    PROHIBITED_DUNDER_ATTRS,
    PROHIBITED_IDENTIFIERS,
    PROHIBITED_IO_METHODS,
    PROHIBITED_MODULES,
    PROHIBITED_PRIVATE_ATTRS,
    PROHIBITED_SUBMODULE_ATTRS,
    PROTECTED_CONTRACT_NAMES,
    SAFE_SCIENTIFIC_ROOTS,
)

__all__ = [
    "ALLOWED_MODULES",
    "PROHIBITED_CALLS",
    "PROHIBITED_MODULES",
    "SAFE_BUILTINS",
    "SandboxValidationResult",
    "validate_candidate_ast",
    "wrap_safe_module",
]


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
        not allow_sf_module or mod_name not in ALLOWED_SF_SYMBOLS
    ):
        violations.append(
            f"Import '{mod_name}' is not an allowed scale_forecasting sandbox contract."
        )
    elif mod_name and mod_name not in ALLOWED_EXACT_MODULES:
        violations.append(f"Import '{mod_name}' is not in the allowed scientific module whitelist.")


_SAFE_CLASS_META_DUNDERS: frozenset[str] = frozenset(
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
_SAFE_BUILTIN_BASES: tuple[type[Any], ...] = (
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


def _iter_bound_names(node: ast.AST) -> tuple[str, ...]:
    """Return every identifier bound directly by ``node`` (including PEP 634 & lambdas)."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return (node.id,)
    if isinstance(node, ast.arg):
        return (node.arg,)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return (node.name,)
    if isinstance(node, ast.ExceptHandler):
        return (node.name,) if node.name else ()
    if isinstance(node, ast.alias):
        if node.asname:
            return (node.asname,)
        return (node.name.split(".", 1)[0],) if node.name else ()
    if isinstance(node, ast.MatchAs):
        return (node.name,) if node.name else ()
    if isinstance(node, ast.MatchStar):
        return (node.name,) if node.name else ()
    if isinstance(node, ast.MatchMapping):
        return (node.rest,) if node.rest else ()
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return tuple(node.names)
    return ()


def _method_rebinds_self(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if ``self`` is bound, shadowed, or deleted anywhere in ``fn_node.body``."""
    for stmt in fn_node.body:
        for sub in ast.walk(stmt):
            if "self" in _iter_bound_names(sub):
                return True
    return False


def _is_basemodel_subclass(class_node: ast.ClassDef) -> bool:
    """Return True only when ``class_node`` inherits strictly from ``BaseModel`` alone."""
    if class_node.keywords or len(class_node.bases) != 1:
        return False
    base = class_node.bases[0]
    return isinstance(base, ast.Name) and base.id == "BaseModel"


def _is_bare_property_decorator(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True only when ``fn_node`` has a single bare ``@property`` decorator."""
    return (
        len(fn_node.decorator_list) == 1
        and isinstance(fn_node.decorator_list[0], ast.Name)
        and fn_node.decorator_list[0].id == "property"
    )


def _collect_class_self_attrs(class_node: ast.ClassDef) -> frozenset[str]:
    """Return safe ``self._*`` attrs written inside plain ``BaseModel`` methods."""
    if not _is_basemodel_subclass(class_node):
        return frozenset()
    assigned: set[str] = set()
    for item in class_node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if item.decorator_list:
            continue
        if not item.args.args or item.args.args[0].arg != "self":
            continue
        if _method_rebinds_self(item):
            continue
        for sub in ast.walk(item):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.ctx, ast.Store)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "self"
                and sub.attr.startswith("_")
                and not sub.attr.startswith("__")
                and sub.attr not in PROHIBITED_PRIVATE_ATTRS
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
        if self.node_count > MAX_AST_NODES:
            self.violations.append(f"AST node count exceeds maximum limit ({MAX_AST_NODES}).")
            return
        super().generic_visit(node)

    def _check_bound_name(self, name: str | None, context: str) -> None:
        if not name:
            return
        if name in PROHIBITED_IDENTIFIERS:
            self.violations.append(f"Prohibited identifier '{name}' in {context}.")
        if name in PROTECTED_CONTRACT_NAMES:
            self.violations.append(
                f"Prohibited shadowing of sandbox contract '{name}' via {context}."
            )
        if name.startswith("__") and name.endswith("__") and name not in ALLOWED_DUNDER_DEFS:
            self.violations.append(f"Prohibited dunder binding '{name}' via {context}.")

    def _check_args(self, args_node: ast.arguments, context: str) -> None:
        all_params = [
            *args_node.posonlyargs,
            *args_node.args,
            *args_node.kwonlyargs,
            *(a for a in (args_node.vararg, args_node.kwarg) if a is not None),
        ]
        for param in all_params:
            self._check_bound_name(param.arg, context)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._check_bound_name(node.name, "class definition")
        if node.keywords:
            self.violations.append("Prohibited class keyword arguments or metaclass in sandbox.")
        if len(node.bases) > 1 and any(
            isinstance(base, ast.Name) and base.id == "BaseModel" for base in node.bases
        ):
            self.violations.append(
                "Prohibited multiple inheritance combining BaseModel with other bases in sandbox."
            )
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
        self._check_bound_name(node.name, "function definition")
        if (
            node.name.startswith("__")
            and node.name.endswith("__")
            and node.name not in ALLOWED_DUNDER_DEFS
        ):
            self.violations.append(
                f"Prohibited dunder method definition '{node.name}' inside candidate sandbox."
            )
        self._check_args(node.args, "parameter")
        in_class = bool(self._class_self_attrs) and (
            not self._in_self_method or not self._in_self_method[-1]
        )
        is_bm = bool(self._class_is_basemodel) and self._class_is_basemodel[-1]
        has_safe_decorator = (not node.decorator_list) or _is_bare_property_decorator(node)
        is_self_method = (
            in_class
            and is_bm
            and has_safe_decorator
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

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._check_args(node.args, "lambda parameter")
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self._check_bound_name(node.name, "match/case pattern")
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self._check_bound_name(node.name, "match/case star pattern")
        self.generic_visit(node)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self._check_bound_name(node.rest, "match/case mapping pattern")
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self._check_bound_name(name, "global statement")
        self.generic_visit(node)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        for name in node.names:
            self._check_bound_name(name, "nonlocal statement")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._check_bound_name(node.name, "except clause")
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            _validate_module_path(alias.name, self.violations, allow_sf_module=False)
            if alias.asname in PROTECTED_CONTRACT_NAMES:
                self.violations.append(
                    f"Prohibited shadowing of sandbox contract '{alias.asname}' via import alias."
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            self.violations.append("Prohibited relative import inside candidate sandbox.")
        mod_name = node.module or ""
        if mod_name:
            _validate_module_path(mod_name, self.violations, allow_sf_module=True)
        allowed_sf = ALLOWED_SF_SYMBOLS.get(mod_name)
        allowed_stdlib = ALLOWED_STDLIB_SYMBOLS.get(mod_name)
        for alias in node.names:
            sym = alias.name
            if alias.asname in PROTECTED_CONTRACT_NAMES:
                self.violations.append(
                    f"Prohibited shadowing of sandbox contract '{alias.asname}' via import alias."
                )
            elif sym in PROTECTED_CONTRACT_NAMES and (allowed_sf is None or sym not in allowed_sf):
                self.violations.append(
                    f"Prohibited shadowing of sandbox contract '{sym}' from '{mod_name}'."
                )
            if sym == "*":
                self.violations.append("Prohibited wildcard import inside candidate sandbox.")
            elif sym.startswith("_"):
                self.violations.append(f"Prohibited private symbol import '{sym}'.")
            elif (
                sym in PROHIBITED_MODULES
                or sym in PROHIBITED_CALLS
                or sym in PROHIBITED_IO_METHODS
                or sym in PROHIBITED_SUBMODULE_ATTRS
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
            if attr_name in PROHIBITED_IO_METHODS:
                self.violations.append(f"Prohibited file/network I/O method call '.{attr_name}()'.")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr = node.attr
        if (
            attr in PROHIBITED_DUNDER_ATTRS
            or attr in PROHIBITED_IO_METHODS
            or attr in PROHIBITED_SUBMODULE_ATTRS
            or attr in PROHIBITED_CALLS
        ):
            self.violations.append(f"Prohibited attribute access '.{attr}'.")
        elif attr.startswith("_"):
            in_self = bool(self._in_self_method) and self._in_self_method[-1]
            is_super_init = (
                in_self
                and attr in ALLOWED_DUNDER_ATTRS
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "super"
            )
            class_attrs = self._class_self_attrs[-1] if self._class_self_attrs else frozenset()
            is_safe_self_attr = (
                in_self
                and not attr.startswith("__")
                and attr not in PROHIBITED_PRIVATE_ATTRS
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and (attr in ALLOWED_BASEMODEL_PROTECTED_ATTRS or attr in class_attrs)
            )
            if not (is_super_init or is_safe_self_attr):
                self.violations.append(f"Prohibited attribute access '.{attr}'.")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in PROHIBITED_IDENTIFIERS:
            self.violations.append(f"Prohibited identifier '{node.id}'.")
        elif isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id in PROTECTED_CONTRACT_NAMES:
                self.violations.append(f"Prohibited rebinding of sandbox contract '{node.id}'.")
            if (
                node.id.startswith("__")
                and node.id.endswith("__")
                and node.id not in ALLOWED_DUNDER_DEFS
            ):
                self.violations.append(
                    f"Prohibited dunder binding '{node.id}' inside candidate sandbox."
                )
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


class _SafeModuleProxyBase:
    """Marker base for read-only curated module proxies inside the sandbox."""

    __slots__ = ()


def _wrap_child_module(child_mod: types.ModuleType, *, parent_name: str, attr: str) -> Any:
    """Validate and wrap a submodule accessed transitively through a scientific module."""
    child_name = getattr(child_mod, "__name__", "")
    parts = child_name.split(".") if child_name else []
    child_root = parts[0] if parts else ""
    if child_name in ALLOWED_EXACT_MODULES and child_root in SAFE_SCIENTIFIC_ROOTS:
        return wrap_safe_module(child_mod)
    if (
        not child_root
        or child_root in PROHIBITED_MODULES
        or child_root not in SAFE_SCIENTIFIC_ROOTS
        or any(
            part.startswith("_") or part in PROHIBITED_SUBMODULE_ATTRS or part in PROHIBITED_MODULES
            for part in parts
        )
    ):
        raise PermissionError(
            f"Sandbox blocked transitive module '{child_name or attr}' via '{parent_name}.{attr}'."
        )
    return wrap_safe_module(child_mod)


def wrap_safe_module(
    mod: types.ModuleType,
    *,
    allowed_symbols: frozenset[str] | None = None,
) -> Any:
    """Return a closure-isolated, read-only curated namespace proxy around ``mod``."""
    mod_name = getattr(mod, "__name__", "")

    class _SafeModuleProxy(_SafeModuleProxyBase):
        __slots__ = ()

        def __getattr__(self, attr: str) -> Any:
            full_attr_path = f"{mod_name}.{attr}" if mod_name else attr
            if attr.startswith("_") or attr in BLOCKED_MODULE_ATTRS:
                raise PermissionError(f"Sandbox blocked attribute '{attr}' on module '{mod_name}'.")
            if attr in PROHIBITED_MODULES and full_attr_path not in ALLOWED_EXACT_MODULES:
                raise PermissionError(f"Sandbox blocked attribute '{attr}' on module '{mod_name}'.")
            if allowed_symbols is not None and attr not in allowed_symbols:
                raise PermissionError(f"Sandbox blocked symbol '{attr}' from module '{mod_name}'.")
            val = getattr(mod, attr)
            if isinstance(val, types.ModuleType):
                return _wrap_child_module(val, parent_name=mod_name, attr=attr)
            return val

        def __setattr__(self, attr: str, value: Any) -> None:
            raise PermissionError(f"Sandbox module '{mod_name}' is read-only.")

        def __delattr__(self, attr: str) -> None:
            raise PermissionError(f"Sandbox module '{mod_name}' is read-only.")

        def __dir__(self) -> list[str]:
            names = allowed_symbols if allowed_symbols is not None else dir(mod)
            return sorted(
                n
                for n in names
                if not n.startswith("_")
                and n not in BLOCKED_MODULE_ATTRS
                and (n not in PROHIBITED_MODULES or f"{mod_name}.{n}" in ALLOWED_EXACT_MODULES)
            )

        def __repr__(self) -> str:
            return f"<safe-module '{mod_name}'>"

    return _SafeModuleProxy()


def _safe_import(
    name: str,
    globals_dict: Mapping[str, Any] | None = None,
    locals_dict: Mapping[str, Any] | None = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    """Restricted ``__import__`` hook permitting only ``ALLOWED_EXACT_MODULES``."""
    if level > 0:
        raise ImportError("Sandbox blocked relative import.")
    root = name.split(".", 1)[0]
    if root in PROHIBITED_MODULES or name not in ALLOWED_EXACT_MODULES:
        raise ImportError(f"Sandbox blocked import of disallowed module '{name}'.")
    allowed_sf = ALLOWED_SF_SYMBOLS.get(name)
    allowed_stdlib = ALLOWED_STDLIB_SYMBOLS.get(name)
    if root == "scale_forecasting" and (allowed_sf is None or not fromlist):
        raise ImportError(f"Sandbox blocked import of disallowed submodule '{name}'.")
    for sym in fromlist or ():
        if (
            sym == "*"
            or sym.startswith("_")
            or sym in PROHIBITED_MODULES
            or sym in PROHIBITED_CALLS
            or sym in PROHIBITED_IO_METHODS
            or sym in PROHIBITED_SUBMODULE_ATTRS
            or (allowed_sf is not None and sym not in allowed_sf)
            or (allowed_stdlib is not None and sym not in allowed_stdlib)
        ):
            raise ImportError(f"Sandbox blocked import of disallowed symbol '{sym}' from '{name}'.")
    mod = builtins.__import__(name, globals_dict, locals_dict, fromlist, level)
    if allowed_sf is not None:
        return wrap_safe_module(mod, allowed_symbols=allowed_sf)
    if allowed_stdlib is not None:
        return wrap_safe_module(mod, allowed_symbols=allowed_stdlib)
    return wrap_safe_module(mod)


def _make_instance_guard(target_fn: Any, owner_cls: type[Any]) -> Any:
    """Wrap an instance callable so its receiver must be an instance of ``owner_cls``."""

    @functools.wraps(target_fn)
    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if not args or not isinstance(args[0], owner_cls):
            raise PermissionError(
                f"Sandbox blocked unbound method call on non-{owner_cls.__name__} receiver."
            )
        return target_fn(*args, **kwargs)

    return _guarded


def _make_classmethod_guard(target_fn: Any, owner_cls: type[Any]) -> Any:
    """Wrap a classmethod callable so its receiver must be ``owner_cls`` or a subclass."""

    @functools.wraps(target_fn)
    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if not args or not isinstance(args[0], type) or not issubclass(args[0], owner_cls):
            raise PermissionError(
                f"Sandbox blocked classmethod call on non-{owner_cls.__name__} receiver."
            )
        return target_fn(*args, **kwargs)

    return _guarded


def _make_staticmethod_guard(target_fn: Any, owner_cls: type[Any]) -> Any:
    """Wrap a staticmethod callable to block module receivers and foreign ``self`` arguments."""
    code_obj = getattr(target_fn, "__code__", None)
    varnames: tuple[str, ...] = tuple(getattr(code_obj, "co_varnames", ()))
    first_is_self = bool(varnames) and varnames[0] == "self"

    @functools.wraps(target_fn)
    def _guarded(*args: Any, **kwargs: Any) -> Any:
        if first_is_self and (not args or not isinstance(args[0], owner_cls)):
            raise PermissionError(
                f"Sandbox blocked staticmethod call on non-{owner_cls.__name__} receiver."
            )
        for arg in (*args, *kwargs.values()):
            if isinstance(arg, (types.ModuleType, _SafeModuleProxyBase)):
                raise PermissionError("Sandbox blocked module argument in staticmethod.")
        return target_fn(*args, **kwargs)

    return _guarded


def _guarded_instance_getattribute(self: Any, name: str) -> Any:
    """Block runtime access to inherited foreign private ``_*`` attributes on sandbox instances."""
    if name.startswith("_") and not name.startswith("__"):
        if name in PROHIBITED_PRIVATE_ATTRS:
            raise PermissionError(f"Sandbox blocked private attribute '{name}'.")
        if name not in ALLOWED_BASEMODEL_PROTECTED_ATTRS:
            inst_dict = object.__getattribute__(self, "__dict__")
            if name not in inst_dict:
                own_defined = any(
                    getattr(cls_entry, "__module__", "") == "scale_forecasting_evolve_sandbox"
                    and name in cls_entry.__dict__
                    for cls_entry in type(self).__mro__
                )
                if not own_defined:
                    raise PermissionError(f"Sandbox blocked inherited private attribute '{name}'.")
    return object.__getattribute__(self, name)


def _safe_build_class(func: Any, name: str, *bases: Any, **kwds: Any) -> Any:
    """Create a candidate class and guard bases, dunders, methods, and private attributes."""
    from ..models.base_model import BaseModel

    if kwds:
        raise PermissionError("Sandbox blocked custom class keyword arguments or metaclasses.")
    for base in bases:
        is_sandbox_cls = (
            isinstance(base, type)
            and getattr(base, "__module__", "") == "scale_forecasting_evolve_sandbox"
        )
        if base is not BaseModel and base not in _SAFE_BUILTIN_BASES and not is_sandbox_cls:
            base_label = getattr(base, "__name__", base)
            raise PermissionError(
                f"Sandbox blocked inheritance from disallowed base class '{base_label}'."
            )
    if any(isinstance(b, type) and issubclass(b, BaseModel) for b in bases) and len(bases) > 1:
        raise PermissionError(
            "Sandbox blocked multiple inheritance combining BaseModel with other base classes."
        )
    cls = builtins.__build_class__(func, name, *bases)
    for attr_name, raw_attr in list(cls.__dict__.items()):
        if attr_name in ("__dict__", "__weakref__") and isinstance(
            raw_attr, types.GetSetDescriptorType
        ):
            continue
        if attr_name == "_abc_impl":
            continue
        if (
            attr_name.startswith("__")
            and attr_name.endswith("__")
            and attr_name not in ALLOWED_DUNDER_DEFS
            and attr_name not in _SAFE_CLASS_META_DUNDERS
        ):
            raise PermissionError(
                f"Sandbox blocked dunder attribute '{attr_name}' on candidate class."
            )
        if isinstance(raw_attr, types.FunctionType):
            setattr(cls, attr_name, _make_instance_guard(raw_attr, cls))
        elif isinstance(raw_attr, property):
            fget = _make_instance_guard(raw_attr.fget, cls) if raw_attr.fget is not None else None
            fset = _make_instance_guard(raw_attr.fset, cls) if raw_attr.fset is not None else None
            fdel = _make_instance_guard(raw_attr.fdel, cls) if raw_attr.fdel is not None else None
            setattr(cls, attr_name, property(fget, fset, fdel, raw_attr.__doc__))
        elif isinstance(raw_attr, classmethod):
            setattr(cls, attr_name, classmethod(_make_classmethod_guard(raw_attr.__func__, cls)))
        elif isinstance(raw_attr, staticmethod):
            setattr(cls, attr_name, staticmethod(_make_staticmethod_guard(raw_attr.__func__, cls)))
        elif any(hasattr(type(raw_attr), d) for d in ("__get__", "__set__", "__delete__")):
            raise PermissionError(
                f"Sandbox blocked custom descriptor '{attr_name}' on candidate class."
            )
    cls.__getattribute__ = _guarded_instance_getattribute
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
