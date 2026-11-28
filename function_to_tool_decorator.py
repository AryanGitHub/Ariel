"""Standalone decorator module converting Python functions into LLM `Tool` objects.

Typical usage:
    from typing import Annotated, Literal
    from agent import Agent
    from function_to_tool_decorator import function_to_tool, tool
    from tool_registry import ToolRegistry

    registry = ToolRegistry()

    @function_to_tool(registry=registry, strict=True)
    def calculate_discount(
        price: Annotated[float, "Original unit price before discount."],
        tier: Literal["standard", "vip"] = "standard",
    ) -> float:
        '''Compute discounted price for a customer tier.'''
        return price * (0.8 if tier == "vip" else 0.95)

    # Normal Python calls still work directly:
    discounted = calculate_discount(100.0, tier="vip")  # -> 80.0

    # Registered automatically as a `Tool` (or pass `[calculate_discount]` to `ToolRegistry`):
    agent = Agent(model="gpt-4o", tools=registry)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
import copy
import dataclasses
import enum
import functools
import inspect
import json
import math
import re
import types
import typing
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
    overload,
)

from tool_registry import ToolRegistry
from tools import Tool


_TYPING_REQUIRED = getattr(typing, "Required", None)
_TYPING_NOT_REQUIRED = getattr(typing, "NotRequired", None)


_DOC_SECTION_HEADERS = frozenset(
    {
        "args",
        "arguments",
        "parameters",
        "params",
        "returns",
        "return",
        "raises",
        "yields",
        "note",
        "notes",
        "example",
        "examples",
        "why it exists",
        "what it does",
        "used in",
        "attributes",
    }
)
_ARG_LINE_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\([^)]*\))?\s*:\s*(.*)$"
)
_PRIMITIVE_SCHEMA: Dict[Any, Dict[str, Any]] = {
    str: {"type": "string"},
    int: {"type": "integer"},
    float: {"type": "number"},
    bool: {"type": "boolean"},
    type(None): {"type": "null"},
}


class DecoratedTool(Tool):
    """Callable `Tool` subclass returned by `@function_to_tool` / `@tool`.

    Why it exists:
        Preserves `isinstance(fn, Tool)` so `ToolRegistry([fn])`,
        `registry.register(fn)`, and `agent.register_tool(fn)` work with zero
        changes to core modules, while implementing `__call__()` so normal
        Python callers can still invoke `fn(...)` directly.

    Attributes:
        _direct_func: Original wrapped Python callable invoked by `__call__()`.
    """

    def __init__(self, *, _direct_func: Callable[..., Any], **tool_kwargs: Any) -> None:
        """Initialize the underlying `Tool` fields and attach callable metadata.

        Args:
            _direct_func: Underlying Python function invoked on direct `fn(...)` calls.
            **tool_kwargs: Standard `Tool` fields validated by `Tool.__post_init__()`.
        """
        super().__init__(**tool_kwargs)
        self._direct_func = _direct_func
        functools.update_wrapper(self, _direct_func)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke the underlying Python function directly with Python arguments."""
        return self._direct_func(*args, **kwargs)


@overload
def function_to_tool(
    func: Callable[..., Any],
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    strict: Optional[bool] = None,
    max_output_chars: Optional[int] = None,
    registry: Optional[ToolRegistry] = None,
    overwrite: bool = False,
) -> DecoratedTool: ...


@overload
def function_to_tool(
    func: None = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    strict: Optional[bool] = None,
    max_output_chars: Optional[int] = None,
    registry: Optional[ToolRegistry] = None,
    overwrite: bool = False,
) -> Callable[[Callable[..., Any]], DecoratedTool]: ...


def function_to_tool(
    func: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    strict: Optional[bool] = None,
    max_output_chars: Optional[int] = None,
    registry: Optional[ToolRegistry] = None,
    overwrite: bool = False,
) -> Union[DecoratedTool, Callable[[Callable[..., Any]], DecoratedTool]]:
    """Convert a typed Python function into a callable `DecoratedTool(Tool)`.

    Why it exists:
        Eliminates manual JSON Schema authoring when exposing Python functions to
        an LLM: reflects function signature, type hints, `Annotated[T, "..."]`
        metadata, and docstring summaries/`Args:` into a validated `Tool`
        (including OpenAI `strict=True` handling), while keeping the decorated
        symbol directly callable in normal Python code.

    What it does:
    1. Validates optional `registry` is a `ToolRegistry` instance up front.
    2. Works both as bare `@function_to_tool` / `@tool` and parameterized
       `@function_to_tool(...)` / `@tool(...)`.
    3. Rejects async functions, `*args`/`**kwargs`, unannotated parameters,
       unsupported types, and missing names/descriptions.
    4. Builds an OpenAI JSON Schema `parameters` object (`strict=True` compliant
       when `strict=True`), builds a runtime wrapper handling defaults and
       `Enum`/dataclass argument coercion, and wraps both in `DecoratedTool`.
    5. Registers the tool immediately into `registry` if `registry` is provided.

    Args:
        func: Target Python function when used without parentheses (`@tool`).
        name: Optional override for the tool name (defaults to `func.__name__`).
        description: Optional override for the tool description (defaults to
            docstring summary before sections like `Args:`).
        strict: Optional OpenAI structured-tool `strict` flag (`True`/`False`).
            When `True`, emits `additionalProperties: false`, includes all
            parameters in `required`, models defaulted parameters as nullable
            (`anyOf: [..., {"type": "null"}]`), and restores Python defaults when
            the model passes `null`.
        max_output_chars: Optional character limit passed through to `Tool`.
        registry: Optional `ToolRegistry` to auto-register the decorated tool into.
        overwrite: Passed to `registry.register(..., overwrite=overwrite)` when
            `registry` is provided.

    Returns:
        A `DecoratedTool` (callable `Tool` subclass) when `func` is passed, or a
        single-argument decorator returning `DecoratedTool`.

    Raises:
        TypeError: If `func` is not callable (or is async), `registry` is not a
            `ToolRegistry`, variadic `*args`/`**kwargs` exist, or parameter type
            hints are missing/unsupported.
        ValueError: If `name` (or `<lambda>`) or `description` is missing/blank,
            or `Tool` / `ToolRegistry.register` validation fails.

    Example:
        ```python
        @function_to_tool(strict=True)
        def greet(name: str, formal: bool = False) -> str:
            '''Return a friendly greeting.'''
            return f"Good day, {name}." if formal else f"Hi, {name}!"

        greet("Ada")                        # -> "Hi, Ada!"
        greet.execute({"name": "Ada"})      # -> "Hi, Ada!"
        ```
    """
    if registry is not None and not isinstance(registry, ToolRegistry):
        raise TypeError(
            f"registry must be a ToolRegistry instance or None, got {type(registry).__name__}."
        )

    def _decorate(target: Callable[..., Any]) -> DecoratedTool:
        built = _build_decorated_tool(
            target,
            name=name,
            description=description,
            strict=strict,
            max_output_chars=max_output_chars,
        )
        if registry is not None:
            registry.register(built, overwrite=overwrite)
        return built

    if func is not None:
        if not callable(func):
            raise TypeError(
                f"@function_to_tool expects a callable function, got {type(func).__name__}. "
                "Pass options as keyword arguments, e.g. @tool(name='...')."
            )
        return _decorate(func)

    return _decorate


tool = function_to_tool


# ---------------------------------------------------------------------------
# Internal reflection, schema conversion & call wrapper helpers
# ---------------------------------------------------------------------------


def _build_decorated_tool(
    func: Callable[..., Any],
    *,
    name: Optional[str],
    description: Optional[str],
    strict: Optional[bool],
    max_output_chars: Optional[int],
) -> DecoratedTool:
    """Inspect `func`, derive its JSON Schema `parameters`, and return `DecoratedTool`."""
    if inspect.iscoroutinefunction(func) or inspect.isasyncgenfunction(func):
        raise TypeError(
            f"Async function '{getattr(func, '__name__', func)}' is not supported "
            "because Tool.execute() and AgentRuntime are synchronous."
        )
    if inspect.isgeneratorfunction(func):
        raise TypeError(
            f"Generator function '{getattr(func, '__name__', func)}' is not supported as a tool."
        )

    raw_name = getattr(func, "__name__", "")
    if name is None:
        if raw_name == "<lambda>":
            raise ValueError("Lambda functions require an explicit name= argument in @function_to_tool.")
        resolved_name = raw_name
    else:
        if not isinstance(name, str):
            raise TypeError(f"Tool name must be a string, got {type(name).__name__}.")
        resolved_name = name

    if not isinstance(resolved_name, str) or not resolved_name.strip():
        raise ValueError("Tool name must be a non-empty string.")

    doc_summary, arg_docs = _extract_doc_info(func)
    if description is None:
        resolved_description = doc_summary
    elif not isinstance(description, str):
        raise TypeError(f"Tool description must be a string, got {type(description).__name__}.")
    else:
        resolved_description = description

    if not resolved_description or not resolved_description.strip():
        raise ValueError(
            f"Tool '{resolved_name}' requires a non-empty 'description' argument or function docstring."
        )

    if strict is not None and not isinstance(strict, bool):
        raise TypeError(f"Tool '{resolved_name}' strict flag must be a bool or None, got {type(strict).__name__}.")

    strict_enabled = strict is True
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception as err:
        raise TypeError(
            f"Could not resolve type annotations for tool '{resolved_name}': {err}"
        ) from err

    properties: Dict[str, Any] = {}
    required: List[str] = []
    param_specs: List[Tuple[inspect.Parameter, Any, bool]] = []

    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(
                f"Tool '{resolved_name}' parameter '{param_name}' uses *{param_name}/**{param_name}, "
                "which cannot be represented as fixed JSON Schema properties."
            )
        if param_name not in hints:
            raise TypeError(
                f"Parameter '{param_name}' of tool '{resolved_name}' must have a type annotation."
            )

        raw_annotation = hints[param_name]
        base_type, meta_desc = _unwrap_annotated(raw_annotation)
        prop_schema = _type_to_json_schema(
            base_type,
            tool_name=resolved_name,
            param_path=param_name,
            strict=strict_enabled,
            active_types=frozenset(),
        )

        has_default = param.default is not inspect.Parameter.empty
        allows_none = _type_allows_none(base_type)

        if strict_enabled:
            if has_default and not allows_none:
                prop_schema = _make_nullable_schema(prop_schema)
            required.append(param_name)
        else:
            if not has_default:
                required.append(param_name)
            else:
                json_default = _json_safe_default(param.default)
                if json_default is not _NO_JSON_DEFAULT:
                    prop_schema["default"] = json_default

        param_desc = meta_desc or arg_docs.get(param_name)
        if param_desc:
            prop_schema["description"] = param_desc

        properties[param_name] = prop_schema
        param_specs.append((param, base_type, allows_none))

    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required or strict_enabled:
        parameters["required"] = required
    if strict_enabled:
        parameters["additionalProperties"] = False

    handler_wrapper = _make_runtime_wrapper(
        func,
        tool_name=resolved_name,
        sig=sig,
        param_specs=param_specs,
        strict_enabled=strict_enabled,
    )

    return DecoratedTool(
        _direct_func=func,
        name=resolved_name,
        description=resolved_description,
        parameters=parameters,
        strict=strict,
        handler=handler_wrapper,
        max_output_chars=max_output_chars,
    )


def _extract_doc_info(func: Callable[..., Any]) -> Tuple[str, Dict[str, str]]:
    """Extract summary text and `Args:` parameter descriptions from a Google-style docstring."""
    doc = inspect.getdoc(func)
    if not doc:
        return "", {}

    lines = doc.splitlines()
    summary_lines: List[str] = []
    arg_docs: Dict[str, str] = {}

    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.endswith(":") and stripped[:-1].strip().lower() in _DOC_SECTION_HEADERS:
            break
        summary_lines.append(lines[idx])
        idx += 1

    while idx < len(lines):
        header_line = lines[idx].strip()
        if header_line.endswith(":") and header_line[:-1].strip().lower() in (
            "args",
            "arguments",
            "parameters",
            "params",
        ):
            base_indent = len(lines[idx]) - len(lines[idx].lstrip())
            idx += 1
            current_param: Optional[str] = None
            current_parts: List[str] = []
            entry_indent: Optional[int] = None

            while idx < len(lines):
                raw_line = lines[idx]
                stripped_line = raw_line.strip()
                indent = len(raw_line) - len(raw_line.lstrip())

                if stripped_line and indent <= base_indent and stripped_line.endswith(":"):
                    if stripped_line[:-1].strip().lower() in _DOC_SECTION_HEADERS:
                        break

                if not stripped_line:
                    idx += 1
                    continue

                if entry_indent is None or indent <= entry_indent:
                    match = _ARG_LINE_RE.match(stripped_line)
                    if match:
                        if current_param is not None:
                            arg_docs[current_param] = " ".join(current_parts).strip()
                        entry_indent = indent
                        current_param = match.group(1)
                        first_text = match.group(2).strip()
                        current_parts = [first_text] if first_text else []
                        idx += 1
                        continue

                if current_param is not None:
                    current_parts.append(stripped_line)
                idx += 1

            if current_param is not None:
                arg_docs[current_param] = " ".join(current_parts).strip()
        else:
            idx += 1

    summary = "\n".join(summary_lines).strip()
    return summary, {k: v for k, v in arg_docs.items() if v}


def _unwrap_annotated(tp: Any) -> Tuple[Any, Optional[str]]:
    """Strip outer `Annotated`, `Required`, and `NotRequired` wrappers, keeping metadata description."""
    desc_parts: List[str] = []
    current = tp
    while True:
        origin = get_origin(current)
        if origin is Annotated:
            args = get_args(current)
            current = args[0]
            for meta in args[1:]:
                if isinstance(meta, str) and meta.strip():
                    desc_parts.append(meta.strip())
        elif origin is not None and origin in (
            x for x in (_TYPING_REQUIRED, _TYPING_NOT_REQUIRED) if x is not None
        ):
            args = get_args(current)
            current = args[0] if args else current
        else:
            break
    return current, (" ".join(desc_parts) if desc_parts else None)


def _type_allows_none(tp: Any) -> bool:
    """Return `True` when `tp` is `None`/`NoneType` or a union containing `NoneType`."""
    base, _ = _unwrap_annotated(tp)
    if base is type(None) or base is None:
        return True
    origin = get_origin(base)
    if origin in (Union, types.UnionType):
        return any(_type_allows_none(arg) for arg in get_args(base))
    return False


def _make_nullable_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of `schema` allowing `null` via `anyOf` without duplicating `null`."""
    null_schema = {"type": "null"}
    if schema == null_schema:
        return copy.deepcopy(schema)
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        branches = [copy.deepcopy(b) for b in schema["anyOf"]]
        if null_schema not in branches:
            branches.append(null_schema)
        updated = copy.deepcopy(schema)
        updated["anyOf"] = branches
        return updated
    return {"anyOf": [copy.deepcopy(schema), null_schema]}


class _MissingJsonDefault:
    pass


_NO_JSON_DEFAULT = _MissingJsonDefault()


def _json_safe_default(value: Any) -> Any:
    """Return a JSON-serializable default copy, or `_NO_JSON_DEFAULT` for runtime sentinels."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _NO_JSON_DEFAULT
    if isinstance(value, enum.Enum):
        return _json_safe_default(value.value)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        return _NO_JSON_DEFAULT


def _infer_enum_schema(
    values: Sequence[Any], *, tool_name: str, param_path: str
) -> Dict[str, Any]:
    """Build a JSON Schema `enum` dict (with `type` when all values share a primitive type)."""
    if not values:
        raise TypeError(f"Empty Literal/Enum annotation at '{param_path}' in tool '{tool_name}'.")

    normalized: List[Any] = []
    value_types: List[str] = []
    for val in values:
        if isinstance(val, bool):
            normalized.append(val)
            value_types.append("boolean")
        elif isinstance(val, int):
            normalized.append(val)
            value_types.append("integer")
        elif isinstance(val, float):
            if not math.isfinite(val):
                raise TypeError(
                    f"Non-finite float {val!r} in Literal/Enum at '{param_path}' in tool '{tool_name}'."
                )
            normalized.append(val)
            value_types.append("number")
        elif isinstance(val, str):
            normalized.append(val)
            value_types.append("string")
        elif val is None:
            normalized.append(None)
            value_types.append("null")
        else:
            raise TypeError(
                f"Unsupported Literal/Enum value {val!r} ({type(val).__name__}) "
                f"at '{param_path}' in tool '{tool_name}'."
            )

    unique_types = set(value_types)
    if len(unique_types) == 1:
        return {"type": next(iter(unique_types)), "enum": normalized}
    return {"enum": normalized}


def _type_to_json_schema(
    tp: Any,
    *,
    tool_name: str,
    param_path: str,
    strict: bool,
    active_types: frozenset[Any],
) -> Dict[str, Any]:
    """Recursively convert a Python type annotation into a JSON Schema dict."""
    base, annotated_desc = _unwrap_annotated(tp)

    if base in _PRIMITIVE_SCHEMA:
        schema = dict(_PRIMITIVE_SCHEMA[base])
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if base is Any:
        if strict:
            raise TypeError(
                f"Type 'Any' at '{param_path}' in tool '{tool_name}' is not allowed when strict=True."
            )
        schema = {}
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    origin = get_origin(base)
    args = get_args(base)

    if origin is Literal:
        schema = _infer_enum_schema(args, tool_name=tool_name, param_path=param_path)
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if isinstance(base, type) and issubclass(base, enum.Enum):
        schema = _infer_enum_schema(
            [member.value for member in base],
            tool_name=tool_name,
            param_path=param_path,
        )
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if origin in (Union, types.UnionType):
        branches: List[Dict[str, Any]] = []
        for idx, branch_type in enumerate(args):
            branch_schema = _type_to_json_schema(
                branch_type,
                tool_name=tool_name,
                param_path=f"{param_path}.anyOf[{idx}]",
                strict=strict,
                active_types=active_types,
            )
            if branch_schema not in branches:
                branches.append(branch_schema)
        schema = {"anyOf": branches}
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if origin in (list, set, frozenset, Sequence, AbstractSet) or base in (list, set, frozenset):
        if args:
            item_schema = _type_to_json_schema(
                args[0],
                tool_name=tool_name,
                param_path=f"{param_path}[]",
                strict=strict,
                active_types=active_types,
            )
            schema = {"type": "array", "items": item_schema}
        elif strict:
            raise TypeError(
                f"Unparameterized container '{base}' at '{param_path}' in tool '{tool_name}' "
                "requires an item type (e.g. list[str]) when strict=True."
            )
        else:
            schema = {"type": "array"}
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if origin is tuple or base is tuple:
        if args:
            if len(args) == 2 and args[1] is Ellipsis:
                item_schema = _type_to_json_schema(
                    args[0],
                    tool_name=tool_name,
                    param_path=f"{param_path}[]",
                    strict=strict,
                    active_types=active_types,
                )
                schema = {"type": "array", "items": item_schema}
            elif args == ((),):
                schema = {"type": "array", "prefixItems": []}
            else:
                prefix = [
                    _type_to_json_schema(
                        elem,
                        tool_name=tool_name,
                        param_path=f"{param_path}[{idx}]",
                        strict=strict,
                        active_types=active_types,
                    )
                    for idx, elem in enumerate(args)
                ]
                schema = {"type": "array", "prefixItems": prefix}
        elif strict:
            raise TypeError(
                f"Unparameterized 'tuple' at '{param_path}' in tool '{tool_name}' "
                "requires element types when strict=True."
            )
        else:
            schema = {"type": "array"}
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if origin in (dict, Mapping) or base is dict:
        if strict:
            raise TypeError(
                f"Mapping/dict type at '{param_path}' in tool '{tool_name}' is incompatible with "
                "strict=True (arbitrary keys cannot satisfy fixed properties + additionalProperties: false). "
                "Use a TypedDict or dataclass instead."
            )
        if args:
            key_type, val_type = args[0], args[1]
            if key_type is not str:
                raise TypeError(
                    f"JSON object keys at '{param_path}' in tool '{tool_name}' must be 'str', "
                    f"got {key_type!r}."
                )
            val_schema = _type_to_json_schema(
                val_type,
                tool_name=tool_name,
                param_path=f"{param_path}.*",
                strict=strict,
                active_types=active_types,
            )
            schema = {"type": "object", "additionalProperties": val_schema}
        else:
            schema = {"type": "object"}
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if dataclasses.is_dataclass(base) and isinstance(base, type):
        if base in active_types:
            raise TypeError(
                f"Recursive dataclass '{base.__name__}' at '{param_path}' in tool '{tool_name}' "
                "is not supported."
            )
        schema = _dataclass_to_schema(
            base,
            tool_name=tool_name,
            param_path=param_path,
            strict=strict,
            active_types=active_types | {base},
        )
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if is_typeddict(base):
        if base in active_types:
            raise TypeError(
                f"Recursive TypedDict '{base.__name__}' at '{param_path}' in tool '{tool_name}' "
                "is not supported."
            )
        schema = _typeddict_to_schema(
            base,
            tool_name=tool_name,
            param_path=param_path,
            strict=strict,
            active_types=active_types | {base},
        )
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    raise TypeError(
        f"Unsupported type annotation {base!r} for '{param_path}' in tool '{tool_name}'."
    )


def _dataclass_to_schema(
    dc_cls: type,
    *,
    tool_name: str,
    param_path: str,
    strict: bool,
    active_types: frozenset[Any],
) -> Dict[str, Any]:
    """Build an object JSON Schema from a `@dataclass` type."""
    hints = get_type_hints(dc_cls, include_extras=True)
    props: Dict[str, Any] = {}
    req: List[str] = []

    for dc_field in dataclasses.fields(dc_cls):
        if not dc_field.init:
            continue
        field_name = dc_field.name
        field_raw = hints.get(field_name, dc_field.type)
        base_type, meta_desc = _unwrap_annotated(field_raw)
        field_schema = _type_to_json_schema(
            base_type,
            tool_name=tool_name,
            param_path=f"{param_path}.{field_name}",
            strict=strict,
            active_types=active_types,
        )
        has_default = (
            dc_field.default is not dataclasses.MISSING
            or dc_field.default_factory is not dataclasses.MISSING
        )
        if strict:
            if has_default and not _type_allows_none(base_type):
                field_schema = _make_nullable_schema(field_schema)
            req.append(field_name)
        elif not has_default:
            req.append(field_name)
        elif dc_field.default is not dataclasses.MISSING:
            json_default = _json_safe_default(dc_field.default)
            if json_default is not _NO_JSON_DEFAULT:
                field_schema["default"] = json_default

        if meta_desc:
            field_schema["description"] = meta_desc
        props[field_name] = field_schema

    schema: Dict[str, Any] = {"type": "object", "properties": props}
    if req or strict:
        schema["required"] = req
    if strict:
        schema["additionalProperties"] = False
    return schema


def _is_typeddict_field_required(td_cls: Any, field_name: str, field_raw: Any) -> bool:
    """Return `True` if a `TypedDict` field is required (even with postponed annotations)."""
    current = field_raw
    while get_origin(current) is Annotated:
        current = get_args(current)[0]
    origin = get_origin(current)
    if _TYPING_NOT_REQUIRED is not None and origin is _TYPING_NOT_REQUIRED:
        return False
    if _TYPING_REQUIRED is not None and origin is _TYPING_REQUIRED:
        return True
    required_keys = getattr(td_cls, "__required_keys__", None)
    if required_keys is not None:
        return field_name in required_keys
    return bool(getattr(td_cls, "__total__", True))


def _typeddict_to_schema(
    td_cls: Any,
    *,
    tool_name: str,
    param_path: str,
    strict: bool,
    active_types: frozenset[Any],
) -> Dict[str, Any]:
    """Build an object JSON Schema from a `TypedDict` type."""
    hints = get_type_hints(td_cls, include_extras=True)
    props: Dict[str, Any] = {}
    req: List[str] = []

    for field_name, field_raw in hints.items():
        base_type, meta_desc = _unwrap_annotated(field_raw)
        field_schema = _type_to_json_schema(
            base_type,
            tool_name=tool_name,
            param_path=f"{param_path}.{field_name}",
            strict=strict,
            active_types=active_types,
        )
        is_req = _is_typeddict_field_required(td_cls, field_name, field_raw)
        if strict:
            if not is_req and not _type_allows_none(base_type):
                field_schema = _make_nullable_schema(field_schema)
            req.append(field_name)
        elif is_req:
            req.append(field_name)

        if meta_desc:
            field_schema["description"] = meta_desc
        props[field_name] = field_schema

    schema: Dict[str, Any] = {"type": "object", "properties": props}
    if req or strict:
        schema["required"] = req
    if strict:
        schema["additionalProperties"] = False
    return schema


def _coerce_arg_value(value: Any, target_type: Any) -> Any:
    """Recursively convert decoded JSON inputs into matching `Enum` or `dataclass` values."""
    base, _ = _unwrap_annotated(target_type)

    if value is None:
        return None

    origin = get_origin(base)
    args = get_args(base)

    if origin in (Union, types.UnionType):
        for branch in args:
            branch_base, _ = _unwrap_annotated(branch)
            if branch_base is type(None):
                continue
            try:
                coerced = _coerce_arg_value(value, branch_base)
            except (TypeError, ValueError):
                continue
            if _matches_simple_type(coerced, branch_base):
                return coerced
        return value

    if isinstance(base, type) and issubclass(base, enum.Enum):
        if isinstance(value, base):
            return value
        return base(value)

    if dataclasses.is_dataclass(base) and isinstance(base, type):
        if isinstance(value, base):
            return value
        if isinstance(value, Mapping):
            hints = get_type_hints(base, include_extras=True)
            converted: Dict[str, Any] = {}
            for dc_field in dataclasses.fields(base):
                if not dc_field.init:
                    continue
                if dc_field.name in value:
                    raw_val = value[dc_field.name]
                    field_type = hints.get(dc_field.name, dc_field.type)
                    if raw_val is None and not _type_allows_none(field_type):
                        if (
                            dc_field.default is not dataclasses.MISSING
                            or dc_field.default_factory is not dataclasses.MISSING
                        ):
                            continue
                    converted[dc_field.name] = _coerce_arg_value(raw_val, field_type)
            return base(**converted)
        return value

    if origin in (list, Sequence) and isinstance(value, list) and args:
        return [_coerce_arg_value(item, args[0]) for item in value]

    if origin in (set, AbstractSet) and isinstance(value, list) and args:
        return {_coerce_arg_value(item, args[0]) for item in value}

    if origin is frozenset and isinstance(value, list) and args:
        return frozenset(_coerce_arg_value(item, args[0]) for item in value)

    if origin is tuple and isinstance(value, list) and args:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce_arg_value(item, args[0]) for item in value)
        if args != ((),) and len(value) == len(args):
            return tuple(_coerce_arg_value(item, elem_t) for item, elem_t in zip(value, args))

    if origin in (dict, Mapping) and isinstance(value, Mapping) and len(args) == 2:
        return {k: _coerce_arg_value(v, args[1]) for k, v in value.items()}

    if is_typeddict(base) and isinstance(value, Mapping):
        hints = get_type_hints(base, include_extras=True)
        out: Dict[str, Any] = {}
        for k, v in value.items():
            if k in hints:
                field_raw = hints[k]
                if (
                    v is None
                    and not _is_typeddict_field_required(base, k, field_raw)
                    and not _type_allows_none(field_raw)
                ):
                    continue
                out[k] = _coerce_arg_value(v, field_raw)
            else:
                out[k] = v
        return out

    return value


def _matches_simple_type(value: Any, target_type: Any) -> bool:
    """Lightweight type match helper used when selecting `Union` coercion branches."""
    if target_type is bool:
        return isinstance(value, bool)
    if target_type is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if target_type is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(target_type, type):
        return isinstance(value, target_type)
    return True


def _make_runtime_wrapper(
    func: Callable[..., Any],
    *,
    tool_name: str,
    sig: inspect.Signature,
    param_specs: List[Tuple[inspect.Parameter, Any, bool]],
    strict_enabled: bool,
) -> Callable[..., Any]:
    """Build the runtime execution wrapper passed to `Tool.handler`."""
    pos_only_names = {
        param.name
        for param, _, _ in param_specs
        if param.kind == inspect.Parameter.POSITIONAL_ONLY
    }
    known_names = {param.name for param, _, _ in param_specs}

    @functools.wraps(func)
    def _wrapper(**kwargs: Any) -> Any:
        unknown = sorted(set(kwargs.keys()) - known_names)
        if unknown:
            raise TypeError(f"Tool '{tool_name}' got unexpected keyword arguments: {unknown}.")

        pos_args: List[Any] = []
        kw_args: Dict[str, Any] = {}

        for param, base_type, allows_none in param_specs:
            p_name = param.name
            if p_name not in kwargs:
                if param.default is inspect.Parameter.empty:
                    raise TypeError(
                        f"Tool '{tool_name}' missing required argument '{p_name}'."
                    )
                if p_name in pos_only_names:
                    pos_args.append(param.default)
                continue

            val = kwargs[p_name]
            # Under strict=True, defaulted non-nullable parameters are exposed as
            # nullable; passing None maps back to the Python default cleanly.
            if (
                strict_enabled
                and val is None
                and not allows_none
                and param.default is not inspect.Parameter.empty
            ):
                if p_name in pos_only_names:
                    pos_args.append(param.default)
                continue

            coerced = _coerce_arg_value(val, base_type)
            if p_name in pos_only_names:
                pos_args.append(coerced)
            else:
                kw_args[p_name] = coerced

        return func(*pos_args, **kw_args)

    return _wrapper
