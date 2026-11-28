# Function-to-Tool Decorator (`function_to_tool_decorator.py`)

[`function_to_tool_decorator.py`](../function_to_tool_decorator.py) converts typed Python functions into callable [`DecoratedTool`](../function_to_tool_decorator.py#L96) (`Tool`) instances with automatic JSON Schema generation — without adding any reverse dependency onto [`tools.py`](../tools.py), [`tool_registry.py`](../tool_registry.py), [`runtime.py`](../runtime.py), or [`agent.py`](../agent.py).

---

## 1. Use Cases: When to Use `@function_to_tool` vs. YAML Tools

| Approach | Best Fit | Why |
| --- | --- | --- |
| **`@function_to_tool` / `@tool`** | Pure-Python functions you already maintain in code | Derives JSON Schema directly from Python type hints, `Annotated`, and docstrings — no duplicate schema maintenance; decorated functions remain directly callable (`add(2, 3)`) |
| **YAML / JSON catalogs ([Tools Schema](tools_yaml_schema.md))** | External CLI commands (`command`), config-driven schemas, or decoupling schemas (`tools.yaml`) from Python bindings | Keeps tool definitions declarative outside Python code and supports subprocess execution (`timeout`, `working_dir`, `max_output_chars`) |

You can mix both freely in a single [`ToolRegistry`](../tool_registry.py):

```python
from function_to_tool_decorator import function_to_tool, tool
from tool_registry import ToolRegistry

registry = ToolRegistry.from_file("tools.yaml")  # YAML tools (handlers or CLI commands)

@function_to_tool(registry=registry, strict=True)
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b
```

---

## 2. How to Use

### Basic Decoration (`@function_to_tool` or `@tool`)

`tool` is an alias for `function_to_tool`. Decorated functions still work normally when called in Python:

```python
from typing import Annotated
from function_to_tool_decorator import tool
from tool_registry import ToolRegistry

@tool
def add(
    a: Annotated[int, "First integer."],
    b: int = 0,
) -> int:
    """Add two integers.

    Args:
        b: Second integer to add.
    """
    return a + b

# 1. Direct Python invocation
assert add(2, 3) == 5

# 2. Standalone Tool API (OpenAI schema + keyword execution)
schema = add.to_openai_schema()
assert add.execute({"a": 2, "b": 3}) == 5

# 3. Pass directly to ToolRegistry / Agent (since isinstance(add, Tool) is True)
registry = ToolRegistry([add])
```

- **Name resolution:** defaults to `func.__name__` (or pass `name="..."`; `<lambda>` requires an explicit `name=`).
- **Tool description:** extracted from the docstring summary above sections like `Args:` / `Returns:` (or pass `description="..."`).
- **Parameter descriptions:** read from `Annotated[T, "description"]` first, falling back to Google-style `Args:` lines (`param: ...` or `param (type): ...`).

### Auto-Registration & Options

```python
from tool_registry import ToolRegistry
from function_to_tool_decorator import function_to_tool

registry = ToolRegistry()

@function_to_tool(
    name="format_preview",
    description="Format preview text bounded to 200 characters.",
    strict=True,
    max_output_chars=200,
    registry=registry,
    overwrite=True,
)
def _preview(text: str, uppercase: bool = False) -> str:
    return text.upper() if uppercase else text
```

| Option | Default | Purpose |
| --- | --- | --- |
| `name` | `func.__name__` | Custom tool name sent to the LLM |
| `description` | Docstring summary | Custom tool description sent to the LLM |
| `strict` | `None` | Enables OpenAI strict schema constraints when `True` |
| `max_output_chars` | `None` | Truncates returned `str` output when executed as a tool |
| `registry` | `None` | Automatically registers the created tool into a `ToolRegistry` |
| `overwrite` | `False` | Passed to `registry.register(..., overwrite=overwrite)` |

---

## 3. Supported Python Types & JSON Schema Mapping

| Python Type | JSON Schema Output | Notes |
| --- | --- | --- |
| `str`, `int`, `float`, `bool`, `None` | `"string"`, `"integer"`, `"number"`, `"boolean"`, `"null"` | Checked with `bool` handled separately from `int` |
| `Literal[...]` | `{"type": ..., "enum": [...]}` | Infers `"type"` when all choices share one primitive type |
| `enum.Enum` subclass | `{"type": ..., "enum": [...]}` | Runtime values from the LLM are coerced back into `Enum` members |
| `Optional[T]`, `Union[A, B]`, `A \| B` | `{"anyOf": [...]}` | Deduplicates repeated branches |
| `list[T]`, `Sequence[T]`, `set[T]`, `frozenset[T]`, `tuple[T, ...]` | `{"type": "array", "items": ...}` | Runtime lists are coerced to `set` / `frozenset` / `tuple` when typed |
| Fixed `tuple[A, B]` | `{"type": "array", "prefixItems": [...]}` | Passes `Tool(strict=True)` validation recursively |
| `dict[str, V]` | `{"type": "object", "additionalProperties": ...}` | Allowed in non-strict mode; rejected when `strict=True` (use `TypedDict` or `@dataclass` instead) |
| `@dataclass` | `{"type": "object", "properties": ..., "required": ...}` | Runtime `dict` payloads are instantiated into the dataclass recursively |
| `TypedDict` (with `Required` / `NotRequired`) | `{"type": "object", "properties": ..., "required": ...}` | Non-required fields are handled cleanly with or without `from __future__ import annotations` |
| `Any` | `{}` | Allowed in non-strict mode; rejected when `strict=True` |

---

## 4. How `strict=True` Mode Works

When `strict=True` is enabled, [`Tool`](../tools.py) requires every object schema to set `additionalProperties: false` and include every property key in `required`. To preserve optional Python defaults smoothly:

1. Every object node (root parameters plus nested `dataclass` and `TypedDict` objects) gets `"additionalProperties": False` and every property in `"required"`.
2. Any parameter (or dataclass/`TypedDict` field) that has a default / `NotRequired[T]` and isn't already nullable is emitted as `{"anyOf": [<schema>, {"type": "null"}]}` so the model can pass `null` when omitting it.
3. At runtime (`execute()`), if the model passes `None` for a defaulted non-nullable parameter/field, the wrapper restores the Python default (or omits non-nullable `NotRequired` keys from `TypedDict` dicts). Explicitly nullable parameters like `note: Optional[str] = None` preserve `None` directly.

---

## 5. Intentional Guardrails (Rejected at Decoration Time)

`@function_to_tool` fails fast with `TypeError` or `ValueError` when a function cannot form a valid OpenAI schema:

- Unannotated parameters (every parameter needs a type hint).
- Variadic `*args` or `**kwargs`.
- `async def` or generator functions (`AgentRuntime` and `Tool.execute()` are synchronous).
- Missing docstring/description, blank names, or `<lambda>` without `name=...`.
- Unparameterized containers (`list`, `tuple`), `Any`, or open `dict[str, V]` when `strict=True`.

Runnable code samples: [`examples/example_function_to_tool_decorator.py`](../examples/example_function_to_tool_decorator.py) and [`examples/example_agent_and_tools.py`](../examples/example_agent_and_tools.py).
