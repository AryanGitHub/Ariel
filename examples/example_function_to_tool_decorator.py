"""Examples demonstrating `@function_to_tool` / `@tool` for turning Python functions into LLM tools.

Covers:
1. Bare `@tool` on a function with Google-style `Args:` docstrings (callable directly + `ToolRegistry`).
2. Auto-registration into `ToolRegistry` with `strict=True`, `Annotated`, `Enum`, `Literal`,
   nested `@dataclass` / `TypedDict` (`NotRequired`), and default-to-null handling.
3. Non-strict flexible schemas (`dict[str, int]`, positional-only params, and `max_output_chars`).
4. Wiring decorated tools into `Agent` (offline simulated tool call by default, or live with
   `RUN_LIVE_LLM_CALLS=1`).
"""

from __future__ import annotations

from dataclasses import dataclass
import enum
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict
from unittest.mock import patch

# Ensure project root is importable when executed directly:
# `python examples/example_function_to_tool_decorator.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from function_to_tool_decorator import function_to_tool, tool
from tool_registry import ToolRegistry


class Priority(enum.Enum):
    LOW = "low"
    NORMAL = "normal"
    URGENT = "urgent"


@dataclass
class TicketLineItem:
    sku: Annotated[str, "Product SKU identifier."]
    quantity: int = 1


class TicketMeta(TypedDict):
    source: str
    tag: NotRequired[str]


def main() -> None:
    # -------------------------------------------------------------------------
    # 1. Bare `@tool` with docstring + direct Python call + OpenAI schema
    # -------------------------------------------------------------------------
    @tool
    def calculate_total(price: Annotated[float, "Unit price in USD."], count: int) -> float:
        """Compute total cost before tax.

        Args:
            count: Number of units ordered.
        """
        return round(price * count, 2)

    print("=== 1. Bare @tool ===")
    print("Direct Python call       :", calculate_total(12.5, 3))
    print("Tool.execute(...) call   :", calculate_total.execute({"price": 12.5, "count": 3}))
    print("OpenAI tool schema:")
    print(json.dumps(calculate_total.to_openai_schema(), indent=2))

    # -------------------------------------------------------------------------
    # 2. Strict-mode structured tool auto-registered in `ToolRegistry`
    # -------------------------------------------------------------------------
    registry = ToolRegistry()

    @function_to_tool(registry=registry, strict=True)
    def create_ticket(
        customer: str,
        items: list[TicketLineItem],
        meta: TicketMeta,
        priority: Priority = Priority.NORMAL,
        channel: Literal["email", "chat"] = "email",
        note: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create a support ticket from structured order items."""
        return {
            "customer": customer,
            "items": [{"sku": item.sku, "qty": item.quantity} for item in items],
            "source": meta["source"],
            "tag": meta.get("tag"),
            "priority": priority.value,
            "channel": channel,
            "note": note,
        }

    print("\n=== 2. strict=True Schema + Coercion + Defaults ===")
    print("Registered tools:", registry.names())
    print(json.dumps(create_ticket.to_openai_schema()["function"]["parameters"], indent=2))

    # Simulate an LLM calling `create_ticket` with `null` for optional strict fields
    ticket_result = registry.execute(
        "create_ticket",
        {
            "customer": "Ada Lovelace",
            "items": [{"sku": "BOOK-42", "quantity": None}],
            "meta": {"source": "web", "tag": None},
            "priority": None,
            "channel": "chat",
            "note": None,
        },
    )
    print("Executed with None->default restoration:", ticket_result)

    # -------------------------------------------------------------------------
    # 3. Non-strict dict[str, int], positional-only params & output truncation
    # -------------------------------------------------------------------------
    @function_to_tool(max_output_chars=40, registry=registry)
    def summarize_scores(title: str, /, weights: dict[str, int]) -> str:
        """Format a labeled score breakdown."""
        parts = [f"{k}={v}" for k, v in weights.items()]
        return f"{title}: " + ", ".join(parts)

    print("\n=== 3. Non-strict & max_output_chars ===")
    print("Direct Python:", summarize_scores("Metrics", weights={"latency": 12, "accuracy": 99}))
    print("Truncated tool output:", registry.execute(
        "summarize_scores",
        {"title": "Metrics", "weights": {"latency": 12, "accuracy": 99, "throughput": 500}},
    ))

    # -------------------------------------------------------------------------
    # 4. Wiring decorated tools into `Agent`
    # -------------------------------------------------------------------------
    # Add `calculate_total` right alongside the auto-registered tools:
    registry.register(calculate_total)
    agent = Agent(
        model="gpt-4o",
        system_prompt="Be concise and use tools for math and ticket actions.",
        tools=registry,
        temperature=0.2,
    )

    prompt = "What does 4 units at $19.99 each cost?"
    print("\n=== 4. Running Agent with @function_to_tool ===")
    if os.getenv("RUN_LIVE_LLM_CALLS") == "1":
        print("Live reply:", agent.run(prompt))
    else:
        simulated_responses = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_math_1",
                                    type="function",
                                    function=SimpleNamespace(
                                        name="calculate_total",
                                        arguments='{"price": 19.99, "count": 4}',
                                    ),
                                )
                            ],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            role="assistant",
                            content="4 units at $19.99 each cost $79.96.",
                            tool_calls=None,
                        )
                    )
                ]
            ),
        ]
        with patch("runtime.run_llm_call", side_effect=simulated_responses):
            print("Simulated reply:", agent.run(prompt))
        print("Recorded turns:", len(agent.history))


if __name__ == "__main__":
    main()
