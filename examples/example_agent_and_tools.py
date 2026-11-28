"""End-to-end example combining `ModelRegistry`, `ToolRegistry` (YAML + CLI + decorator), and `Agent`.

Demonstrates realistic project wiring:
1. Loading `models.yaml` into `ModelRegistry`.
2. Loading `tools.yaml` (one Python-bound schema + one external CLI `command` tool) into `ToolRegistry`.
3. Adding an inline `@tool` Python function to the same registry.
4. Initializing `Agent.from_file("agent.yaml", ...)` and binding the YAML Python tool.
5. Spawning a scoped child agent (`agent.spawn(...)`) with restricted tools, saving/reloading
   conversation history, and running an agent turn (offline simulated by default, or live via
   `RUN_LIVE_LLM_CALLS=1`).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

# Ensure project root is importable when executed directly:
# `python examples/example_agent_and_tools.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from function_to_tool_decorator import tool
from model_registry import ModelRegistry
from tool_registry import ToolRegistry


def main() -> None:
    models_yaml = """
version: "1.0"
models:
  - name: gpt-4o
    sdk_type: openai
    api_key_env_name: OPENAI_API_KEY
    input_token_max_size: 128000
    output_token_max_size: 16384
    supports_function_calling: true
"""

    tools_yaml = f"""
version: "1.0"
tools:
  - name: add
    description: Add two integers.
    parameters:
      type: object
      properties:
        a: {{ type: integer }}
        b: {{ type: integer }}
      required: [a, b]
      additionalProperties: false
    strict: true

  - name: python_version
    description: Print the active Python version using an external CLI command.
    parameters:
      type: object
      properties: {{}}
      required: []
      additionalProperties: false
    strict: true
    command: [{sys.executable!r}, "--version"]
    timeout: 5
"""

    agent_yaml = """
version: "1.0"
name: workspace_assistant
description: Assistant with math, Python tool decorator, and CLI inspection tools.
model: gpt-4o
system_prompt: Be concise and verify answers using available tools.
temperature: 0.2
max_iterations: 6
tools:
  - add
  - python_version
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "models.yaml").write_text(models_yaml, encoding="utf-8")
        (tmp / "tools.yaml").write_text(tools_yaml, encoding="utf-8")
        (tmp / "agent.yaml").write_text(agent_yaml, encoding="utf-8")

        model_registry = ModelRegistry.from_file(tmp / "models.yaml")
        tool_registry = ToolRegistry.from_file(tmp / "tools.yaml")

        # Load agent from agent.yaml + bind YAML-defined Python tool (`add`)
        agent = Agent.from_file(
            tmp / "agent.yaml",
            model_registry=model_registry,
            tool_registry=tool_registry,
        ).bind_many({"add": lambda a, b: a + b})

        # Also register a `@tool`-decorated Python function onto the same agent
        @tool
        def shout(text: str) -> str:
            """Convert text to uppercase."""
            return text.upper()

        agent.register_tool(shout)
        print("=== 1. Configured Agent ===")
        print("Agent repr        :", repr(agent))
        print("CLI command tool  :", agent.tools.execute("python_version", {}).strip())
        print("Decorated tool    :", shout("hello from python"))

        # Run a multi-step agent turn
        prompt = "Add 14 and 28, and report the sum."
        print("\n=== 2. Running Agent Turn ===")
        if os.getenv("RUN_LIVE_LLM_CALLS") == "1":
            print("Live reply:", agent.run(prompt))
        else:
            simulated = [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                role="assistant",
                                content=None,
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_add",
                                        type="function",
                                        function=SimpleNamespace(name="add", arguments='{"a": 14, "b": 28}'),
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
                                content="14 + 28 = 42.",
                                tool_calls=None,
                            )
                        )
                    ]
                ),
            ]
            with patch("runtime.run_llm_call", side_effect=simulated):
                print("Simulated reply:", agent.run(prompt))

        # Persist and reload validated conversation history
        history_file = tmp / "session.json"
        agent.save_history(history_file)
        restored = Agent(model=model_registry["gpt-4o"])
        restored.load_history(history_file)
        print("Saved/loaded msgs :", len(restored.history))

        # Spawn a read-only / scoped child agent with only `python_version`
        inspector = agent.spawn(
            name="env-inspector",
            system_prompt="Only report runtime details.",
            tool_names=["python_version"],
            max_iterations=3,
        )
        print("\n=== 3. Spawned Child Agent ===")
        print("Child repr        :", repr(inspector))
        print("Child history len :", len(inspector.history))


if __name__ == "__main__":
    main()
