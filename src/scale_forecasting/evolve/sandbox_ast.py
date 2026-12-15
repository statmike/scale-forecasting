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
    "compile_sandbox_code",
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


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    """Return True if ``stmt`` is a bare string-literal docstring expression."""
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _node_references_any(node: ast.AST | None, names: frozenset[str]) -> str | None:
    """Return the first ``ast.Name.id`` in ``names`` found anywhere under ``node``."""
    if node is None or not names:
        return None
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in names:
            return sub.id
    return None


def _iter_direct_method_nodes(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.AST]:
    """Yield AST nodes in ``fn_node.body`` without descending into nested defs or classes."""
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        nodes.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return nodes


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
        for sub in _iter_direct_method_nodes(item):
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


def _validate_basemodel_class_body(class_node: ast.ClassDef, violations: list[str]) -> None:
    """Block class-body side effects and raw method captures inside ``BaseModel`` subclasses."""
    method_names = frozenset(
        stmt.name
        for stmt in class_node.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    for stmt in class_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig_exprs: list[ast.AST | None] = [
                *stmt.decorator_list,
                *stmt.args.defaults,
                *stmt.args.kw_defaults,
                stmt.returns,
                *(
                    a.annotation
                    for a in (
                        *stmt.args.posonlyargs,
                        *stmt.args.args,
                        *stmt.args.kwonlyargs,
                        *(x for x in (stmt.args.vararg, stmt.args.kwarg) if x is not None),
                    )
                ),
            ]
            for expr in sig_exprs:
                ref = _node_references_any(expr, method_names)
                if ref is not None:
                    violations.append(
                        f"Prohibited class-body reference to method '{ref}' in BaseModel subclass."
                    )
            continue
        if isinstance(stmt, ast.Pass) or _is_docstring_stmt(stmt):
            continue
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            ref = _node_references_any(stmt.value, method_names)
            if ref is not None:
                violations.append(
                    f"Prohibited class-body reference to method '{ref}' in BaseModel subclass."
                )
            continue
        if isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            ref = _node_references_any(stmt.value, method_names)
            if ref is not None:
                violations.append(
                    f"Prohibited class-body reference to method '{ref}' in BaseModel subclass."
                )
            continue
        violations.append(
            f"Prohibited executable statement '{type(stmt).__name__}' in BaseModel subclass body."
        )


class _SandboxAstVisitor(ast.NodeVisitor):
    """Scoped AST security validator blocking disallowed imports, I/O, and ``_*`` access."""

    def __init__(self) -> None:
        self.violations: list[str] = []
        self.node_count: int = 0
        self._scope_stack: list[str] = ["module"]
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
        if is_bm:
            _validate_basemodel_class_body(node, self.violations)
        self._scope_stack.append("class")
        self._class_is_basemodel.append(is_bm)
        self._class_self_attrs.append(_collect_class_self_attrs(node))
        self._in_self_method.append(False)
        try:
            self.generic_visit(node)
        finally:
            self._in_self_method.pop()
            self._class_self_attrs.pop()
            self._class_is_basemodel.pop()
            self._scope_stack.pop()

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
        in_direct_class = bool(self._scope_stack) and self._scope_stack[-1] == "class"
        is_bm = bool(self._class_is_basemodel) and self._class_is_basemodel[-1]
        has_safe_decorator = (not node.decorator_list) or _is_bare_property_decorator(node)
        is_self_method = (
            in_direct_class
            and is_bm
            and has_safe_decorator
            and bool(node.args.args)
            and node.args.args[0].arg == "self"
            and not _method_rebinds_self(node)
        )
        self._scope_stack.append("function")
        self._in_self_method.append(is_self_method)
        try:
            self.generic_visit(node)
        finally:
            self._in_self_method.pop()
            self._scope_stack.pop()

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
            if alias.asname:
                if alias.asname.startswith("__") and alias.asname.endswith("__"):
                    self.violations.append(
                        f"Prohibited dunder binding '{alias.asname}' via import alias."
                    )
                self._check_bound_name(alias.asname, "import alias")
            elif alias.name:
                top_name = alias.name.split(".", 1)[0]
                if top_name != "__future__":
                    self._check_bound_name(top_name, "import")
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
            if alias.asname:
                if alias.asname.startswith("__") and alias.asname.endswith("__"):
                    self.violations.append(
                        f"Prohibited dunder binding '{alias.asname}' via import alias."
                    )
                self._check_bound_name(alias.asname, "import alias")
            elif sym in PROTECTED_CONTRACT_NAMES and (allowed_sf is None or sym not in allowed_sf):
                self.violations.append(
                    f"Prohibited shadowing of sandbox contract '{sym}' from '{mod_name}'."
                )
            elif sym in PROHIBITED_IDENTIFIERS:
                self.violations.append(f"Prohibited identifier '{sym}' in import.")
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


class _SandboxSelfGuardTransformer(ast.NodeTransformer):
    """Inject a runtime ``__sf_assert_basemodel__(self)`` entry check into ``BaseModel`` methods."""

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        if not _is_basemodel_subclass(node):
            return node
        for stmt in node.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            has_safe_decorator = (not stmt.decorator_list) or _is_bare_property_decorator(stmt)
            if not (has_safe_decorator and stmt.args.args and stmt.args.args[0].arg == "self"):
                continue
            guard_stmt = ast.Expr(
                value=ast.Call(
                    func=ast.Name(id="__sf_assert_basemodel__", ctx=ast.Load()),
                    args=[ast.Name(id="self", ctx=ast.Load())],
                    keywords=[],
                )
            )
            insert_at = 1 if stmt.body and _is_docstring_stmt(stmt.body[0]) else 0
            stmt.body.insert(insert_at, guard_stmt)
        return node


def compile_sandbox_code(code: str) -> tuple[SandboxValidationResult, types.CodeType | None]:
    """Validate ``code``, instrument ``BaseModel`` methods with runtime guards, and compile."""
    if not isinstance(code, str) or not code.strip():
        return (
            SandboxValidationResult(
                valid=False,
                violations=("Candidate code is empty.",),
                ast_node_count=0,
            ),
            None,
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return (
            SandboxValidationResult(
                valid=False,
                violations=(f"SyntaxError at line {exc.lineno}: {exc.msg}",),
                ast_node_count=0,
            ),
            None,
        )

    visitor = _SandboxAstVisitor()
    visitor.visit(tree)
    result = SandboxValidationResult(
        valid=(len(visitor.violations) == 0),
        violations=tuple(dict.fromkeys(visitor.violations)),
        ast_node_count=visitor.node_count,
    )
    if not result.valid:
        return result, None

    instrumented = _SandboxSelfGuardTransformer().visit(tree)
    ast.fix_missing_locations(instrumented)
    compiled = compile(instrumented, filename="<evolve_candidate>", mode="exec")
    return result, compiled


class _SafeModuleProxyBase:
    """Marker base for read-only curated module proxies inside the sandbox."""

    __slots__ = ()


def _wrap_child_module(child_mod: types.ModuleType, *, parent_name: str, attr: str) -> Any:
    """Validate and wrap a submodule accessed transitively through a scientific module."""
    child_name = getattr(child_mod, "__name__", "")
    parts = child_name.split(".") if child_name else []
    child_root = parts[0] if parts else ""
    if child_name in ALLOWED_EXACT_MODULES:
        child_allowed_sf = ALLOWED_SF_SYMBOLS.get(child_name)
        child_allowed_stdlib = ALLOWED_STDLIB_SYMBOLS.get(child_name)
        if child_allowed_sf is not None:
            return wrap_safe_module(child_mod, allowed_symbols=child_allowed_sf)
        if child_allowed_stdlib is not None:
            return wrap_safe_module(child_mod, allowed_symbols=child_allowed_stdlib)
        if child_root in SAFE_SCIENTIFIC_ROOTS:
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
            if (
                allowed_symbols is not None
                and attr not in allowed_symbols
                and full_attr_path not in ALLOWED_EXACT_MODULES
            ):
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
    actual_name = getattr(mod, "__name__", name)
    actual_allowed_sf = ALLOWED_SF_SYMBOLS.get(actual_name)
    actual_allowed_stdlib = ALLOWED_STDLIB_SYMBOLS.get(actual_name)
    if actual_allowed_sf is not None:
        return wrap_safe_module(mod, allowed_symbols=actual_allowed_sf)
    if actual_allowed_stdlib is not None:
        return wrap_safe_module(mod, allowed_symbols=actual_allowed_stdlib)
    return wrap_safe_module(mod)


def _assert_sandbox_basemodel(obj: Any) -> None:
    """Enforce at method entry that ``self`` is a genuine sandbox ``BaseModel`` instance."""
    from ..models.base_model import BaseModel

    if not isinstance(obj, BaseModel) or (
        getattr(type(obj), "__module__", "") != "scale_forecasting_evolve_sandbox"
    ):
        raise PermissionError(
            "Sandbox blocked private-attribute method call on non-BaseModel receiver."
        )


def _contains_unguarded_callable(val: Any, *, depth: int = 0) -> bool:
    """Return True if a container class attribute conceals an unguarded callable or descriptor."""
    if depth > 8:
        return True
    if isinstance(val, (types.FunctionType, property, classmethod, staticmethod)):
        return True
    if isinstance(val, dict):
        return any(
            _contains_unguarded_callable(k, depth=depth + 1)
            or _contains_unguarded_callable(v, depth=depth + 1)
            for k, v in val.items()
        )
    if isinstance(val, (list, tuple, set, frozenset)):
        return any(_contains_unguarded_callable(item, depth=depth + 1) for item in val)
    return any(hasattr(type(val), d) for d in ("__get__", "__set__", "__delete__"))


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
        elif isinstance(raw_attr, (list, tuple, set, frozenset, dict)):
            if _contains_unguarded_callable(raw_attr):
                raise PermissionError(
                    f"Sandbox blocked unguarded callable inside class container '{attr_name}'."
                )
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
        "__sf_assert_basemodel__": _assert_sandbox_basemodel,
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
