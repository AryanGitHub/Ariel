"""Unit tests for `function_to_tool_decorator` (`@function_to_tool` / `@tool`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import enum
import inspect
from types import SimpleNamespace
from typing import Annotated, Any, Literal, NotRequired, Optional, Required, TypedDict, Union
import unittest
from unittest.mock import patch

from agent import Agent
from function_to_tool_decorator import DecoratedTool, function_to_tool, tool
from tool_registry import ToolRegistry
from tools import Tool


class _Priority(enum.Enum):
    LOW = "low"
    HIGH = "high"


@dataclass
class _Item:
    sku: Annotated[str, "Stock keeping unit."]
    qty: int = 1


@dataclass
class _Order:
    customer: str
    items: list[_Item]
    note: Optional[str] = None


class _SearchFilter(TypedDict):
    query: Required[str]
    tag: NotRequired[str]


class TestFunctionToToolDecorator(unittest.TestCase):
    """Comprehensive tests for `@function_to_tool` and `@tool`."""

    def test_bare_decorator_alias_callable_and_registry_interop(self) -> None:
        @tool
        def add(a: int, b: int) -> int:
            """Add two integers.

            Args:
                a: First addend.
                b (int): Second addend,
                    wrapped across two lines.

            Returns:
                Sum of both integers.
            """
            return a + b

        self.assertIs(tool, function_to_tool)
        self.assertIsInstance(add, Tool)
        self.assertIsInstance(add, DecoratedTool)

        # Direct Python call works positionally and preserves function metadata
        self.assertEqual(add(2, 5), 7)
        self.assertEqual(add.__name__, "add")
        self.assertEqual(list(inspect.signature(add).parameters.keys()), ["a", "b"])

        # Summary stops cleanly before Args:/Returns:, while Args populate property descriptions
        self.assertEqual(add.description, "Add two integers.")
        self.assertEqual(
            add.parameters,
            {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "First addend."},
                    "b": {"type": "integer", "description": "Second addend, wrapped across two lines."},
                },
                "required": ["a", "b"],
            },
        )
        self.assertEqual(add.execute({"a": 3, "b": 4}), 7)

        # Works seamlessly inside ToolRegistry and Agent without touching core modules
        reg = ToolRegistry([add])
        self.assertEqual(reg.execute("add", {"a": 10, "b": 1}), 11)

        agent = Agent(model="gpt-4o", tools=reg)
        responses = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="c1",
                                    type="function",
                                    function=SimpleNamespace(name="add", arguments='{"a": 6, "b": 9}'),
                                )
                            ],
                        )
                    )
                ]
            ),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(role="assistant", content="15"))]),
        ]
        with patch("runtime.run_llm_call", side_effect=responses):
            self.assertEqual(agent.run("6 + 9?"), "15")

    def test_parameterized_registry_registration_overrides_and_truncation(self) -> None:
        reg = ToolRegistry()

        @function_to_tool(
            name="repeat_word",
            description="Repeat a word n times.",
            max_output_chars=5,
            registry=reg,
        )
        def _impl(word: Annotated[str, "Word to repeat."], count: int = 2) -> str:
            """Ignored docstring."""
            return word * count

        self.assertIn("repeat_word", reg)
        self.assertEqual(_impl.name, "repeat_word")
        self.assertEqual(_impl.parameters["properties"]["count"], {"type": "integer", "default": 2})
        self.assertEqual(_impl.parameters["required"], ["word"])
        self.assertEqual(_impl("ab", 4), "abababab")
        self.assertTrue(_impl.execute({"word": "abcdefgh", "count": 1}).startswith("abcde"))

        # Duplicate registration without overwrite=True fails; overwrite=True replaces
        with self.assertRaises(ValueError):
            @tool(name="repeat_word", registry=reg)
            def _dup(x: str) -> str:
                """Duplicate."""
                return x

        @tool(name="repeat_word", registry=reg, overwrite=True)
        def _replacement(x: str) -> str:
            """Replaced."""
            return x.upper()

        self.assertEqual(reg.execute("repeat_word", {"x": "hi"}), "HI")

    def test_strict_mode_defaults_nested_dataclass_typeddict_enum_and_unions(self) -> None:
        @function_to_tool(strict=True)
        def submit_order(
            order: _Order,
            search: _SearchFilter,
            priority: _Priority = _Priority.LOW,
            mode: Literal["fast", "safe"] = "fast",
            limits: tuple[int, int] = (1, 10),
            tags: Sequence[str] = (),
            extra_id: Union[int, str, None] = None,
        ) -> dict[str, Any]:
            """Submit a structured order payload."""
            return {
                "customer": order.customer,
                "first_sku": order.items[0].sku,
                "first_qty": order.items[0].qty,
                "order_note": order.note,
                "query": search["query"],
                "search_tag": search.get("tag"),
                "priority": priority.value,
                "mode": mode,
                "limits": limits,
                "tags": list(tags),
                "extra_id": extra_id,
            }

        schema = submit_order.to_openai_schema()["function"]
        self.assertTrue(schema["strict"])
        params = schema["parameters"]
        self.assertFalse(params["additionalProperties"])
        self.assertEqual(
            params["required"],
            ["order", "search", "priority", "mode", "limits", "tags", "extra_id"],
        )

        # Defaulted non-nullable params are modeled as nullable anyOf without duplicating null
        self.assertEqual(
            params["properties"]["priority"],
            {"anyOf": [{"type": "string", "enum": ["low", "high"]}, {"type": "null"}]},
        )
        self.assertEqual(
            params["properties"]["extra_id"],
            {"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}]},
        )
        self.assertEqual(
            params["properties"]["limits"]["anyOf"][0],
            {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "integer"}]},
        )

        # Nested dataclass and TypedDict also carry additionalProperties: false and full required
        order_schema = params["properties"]["order"]
        self.assertFalse(order_schema["additionalProperties"])
        self.assertEqual(order_schema["required"], ["customer", "items", "note"])
        item_schema = order_schema["properties"]["items"]["items"]
        self.assertFalse(item_schema["additionalProperties"])
        self.assertEqual(item_schema["required"], ["sku", "qty"])
        self.assertEqual(item_schema["properties"]["sku"]["description"], "Stock keeping unit.")

        search_schema = params["properties"]["search"]
        self.assertFalse(search_schema["additionalProperties"])
        self.assertEqual(search_schema["required"], ["query", "tag"])
        self.assertEqual(search_schema["properties"]["tag"], {"anyOf": [{"type": "string"}, {"type": "null"}]})

        # Execution with model passing null for defaulted fields restores Python defaults & coerces dataclass/Enum
        out = submit_order.execute(
            {
                "order": {
                    "customer": "Ada",
                    "items": [{"sku": "BK-1", "qty": None}],
                    "note": None,
                },
                "search": {"query": "books", "tag": None},
                "priority": None,
                "mode": "safe",
                "limits": [2, 5],
                "tags": ["vip"],
                "extra_id": 42,
            }
        )
        self.assertEqual(
            out,
            {
                "customer": "Ada",
                "first_sku": "BK-1",
                "first_qty": 1,
                "order_note": None,
                "query": "books",
                "search_tag": None,
                "priority": "low",
                "mode": "safe",
                "limits": (2, 5),
                "tags": ["vip"],
                "extra_id": 42,
            },
        )

    def test_positional_only_non_strict_dicts_and_zero_arg_function(self) -> None:
        @tool
        def ping() -> str:
            """Check service health."""
            return "pong"

        self.assertEqual(ping.parameters, {"type": "object", "properties": {}})
        self.assertEqual(ping.execute({}), "pong")

        @tool
        def merge_meta(base: str, /, labels: dict[str, int], anything: Any = None) -> dict[str, Any]:
            """Merge label counts under base key."""
            return {"base": base, "labels": labels, "anything": anything}

        self.assertEqual(
            merge_meta.parameters["properties"]["labels"],
            {"type": "object", "additionalProperties": {"type": "integer"}},
        )
        self.assertEqual(
            merge_meta.execute({"base": "root", "labels": {"a": 1}, "anything": True}),
            {"base": "root", "labels": {"a": 1}, "anything": True},
        )

    def test_validation_and_rejection_errors(self) -> None:
        # Missing annotations
        with self.assertRaises(TypeError):
            @tool
            def bad_no_hint(x) -> int:
                """No hint."""
                return int(x)

        # *args / **kwargs rejected
        with self.assertRaises(TypeError):
            @tool
            def bad_varargs(*args: int) -> int:
                """Varargs."""
                return sum(args)

        with self.assertRaises(TypeError):
            @tool
            def bad_kwargs(**kwargs: str) -> str:
                """Kwargs."""
                return str(kwargs)

        # Async & generator functions rejected
        with self.assertRaises(TypeError):
            @tool
            async def bad_async(x: int) -> int:
                """Async fn."""
                return x

        with self.assertRaises(TypeError):
            @tool
            def bad_gen(x: int):
                """Generator fn."""
                yield x

        # Missing docstring & description, lambda without name, bad decorator usage
        with self.assertRaises(ValueError):
            @tool
            def bad_no_doc(x: int) -> int:
                return x

        with self.assertRaises(ValueError):
            function_to_tool(lambda x: x)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            tool("not-a-function")  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            tool(registry="not-a-registry")  # type: ignore[arg-type]

        # Strict mode rejects Any, dict[str, int], bare list, custom class
        class _CustomObj:
            pass

        with self.assertRaises(TypeError):
            @tool(strict=True)
            def strict_dict(cfg: dict[str, int]) -> int:
                """Dict rejected in strict mode."""
                return len(cfg)

        with self.assertRaises(TypeError):
            @tool(strict=True)
            def strict_any(x: Any) -> Any:
                """Any rejected in strict mode."""
                return x

        with self.assertRaises(TypeError):
            @tool(strict=True)
            def strict_bare_list(items: list) -> int:
                """Bare list rejected in strict mode."""
                return len(items)

        with self.assertRaises(TypeError):
            @tool
            def bad_custom(obj: _CustomObj) -> str:
                """Custom class rejected."""
                return str(obj)


if __name__ == "__main__":
    unittest.main()
