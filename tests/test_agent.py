"""Unit tests for the high-level `Agent` facade."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent import Agent
from standard_docker_environment import ExecutionEnvironment
from llm_model import LLMModel, SDKType
from message_history import MessageHistory, MessageValidationError
from model_registry import ModelRegistry
from tool_registry import ToolRegistry
from tools import Tool


def _make_response(content=None, tool_calls=None, role="assistant"):
    message = SimpleNamespace(role=role, content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _make_tool_call(tc_id, name, arguments):
    return SimpleNamespace(
        id=tc_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class TestAgent(unittest.TestCase):
    """Tests construction, tool execution, history persistence, spawn, and YAML/JSON/file loading."""

    def setUp(self) -> None:
        self.model = LLMModel(
            name="gpt-4o",
            api_key_env_name="TEST_OPENAI_KEY",
            sdk_type=SDKType.OPENAI,
        )
        self.model_registry = ModelRegistry([self.model])
        self.tool_registry = ToolRegistry.from_yaml(
            """
version: "1.0"
tools:
  - name: add
    description: Add two integers.
    parameters:
      type: object
      properties:
        a: { type: integer }
        b: { type: integer }
      required: [a, b]
  - name: echo
    description: Echo text back.
    parameters:
      type: object
      properties:
        text: { type: string }
      required: [text]
"""
        )

    def test_init_bind_and_run_loop(self) -> None:
        agent = Agent(
            model="gpt-4o",
            name="math-helper",
            system_prompt="Be concise.",
            tools=self.tool_registry.subset(["add"]),
            temperature=0.25,
            tool_choice="auto",
            max_iterations=5,
            model_registry=self.model_registry,
        ).bind_many({"add": lambda a, b: a + b})

        self.assertIs(agent.model, self.model)
        self.assertEqual(agent.system_prompt, "Be concise.")
        self.assertEqual(agent.temperature, 0.25)
        self.assertIn("math-helper", repr(agent))

        responses = [
            _make_response(content=None, tool_calls=[_make_tool_call("c1", "add", '{"a": 3, "b": 4}')]),
            _make_response(content="7"),
        ]
        with patch("runtime.run_llm_call", side_effect=responses) as mock_call:
            reply = agent.run("What is 3 + 4?")

        self.assertEqual(reply, "7")
        self.assertEqual(mock_call.call_count, 2)
        self.assertEqual(mock_call.call_args_list[0].kwargs["tool_choice"], "auto")
        self.assertEqual(len(agent.history), 5)

        # String model without ModelRegistry falls back to LLMModel(name=...)
        quick = Agent("deepseek/deepseek-chat", system_prompt="Quick.", system_role="developer")
        self.assertEqual(quick.model.name, "deepseek/deepseek-chat")
        self.assertEqual(quick.history.to_list(), [{"role": "developer", "content": "Quick."}])

    def test_history_management_save_load_and_spawn(self) -> None:
        agent = Agent(
            model=self.model,
            name="coordinator",
            system_prompt="Coordinator instructions.",
            system_role="developer",
            tools=self.tool_registry,
            temperature=0.3,
            max_iterations=6,
        ).bind_many({"add": lambda a, b: a + b, "echo": lambda text: text})

        with patch("runtime.run_llm_call", return_value=_make_response(content="Hello!")):
            self.assertEqual(agent.run("Hi"), "Hello!")
        self.assertEqual(len(agent.history), 3)

        # Save and restore history into a fresh agent
        with tempfile.TemporaryDirectory() as tmpdir:
            hist_path = Path(tmpdir) / "history.json"
            agent.save_history(hist_path)

            reloaded = Agent(model=self.model)
            reloaded.load_history(hist_path)
            self.assertEqual(reloaded.history.to_list(), agent.history.to_list())
            self.assertEqual(reloaded.system_prompt, "Coordinator instructions.")

            # Corrupted history leaves client.context_memory untouched
            bad_path = Path(tmpdir) / "bad.json"
            bad_path.write_text('[{"role": "tool", "tool_call_id": "x", "content": "orphan"}]', encoding="utf-8")
            with self.assertRaises(MessageValidationError):
                reloaded.load_history(bad_path)

        # Spawn scopes tools and isolates history while preserving developer prompt
        child = agent.spawn(name="reader", tool_names=["echo"], max_iterations=3)
        self.assertEqual(child.name, "reader")
        self.assertEqual(child.tools.names(), ["echo"])
        self.assertEqual(child.max_iterations, 3)
        self.assertEqual(child.temperature, 0.3)
        self.assertEqual(
            child.history.to_list(),
            [{"role": "developer", "content": "Coordinator instructions."}],
        )

        # Registering extra tool + updating system prompt + reset
        agent.register_tool(Tool(name="ping", description="Ping.").bind(lambda: "pong"))
        self.assertIn("ping", agent.tools)
        agent.set_system_prompt("Updated prompt.")
        self.assertEqual(agent.system_prompt, "Updated prompt.")
        agent.reset(keep_system=True)
        self.assertEqual(agent.history.to_list(), [{"role": "system", "content": "Updated prompt."}])
        agent.reset(keep_system=False)
        self.assertIsNone(agent.system_prompt)
        self.assertEqual(agent.history.to_list(), [])

    def test_from_yaml_json_dict_roundtrip_and_from_file(self) -> None:
        yaml_cfg = """
name: researcher
description: Researches topics cleanly.
model: gpt-4o
system_prompt: Cite verified facts.
temperature: 0.1
max_iterations: 4
tools:
  - echo
  - name: ping
    description: Ping check.
"""
        agent = Agent.from_yaml(
            yaml_cfg,
            model_registry=self.model_registry,
            tool_registry=self.tool_registry,
        )
        self.assertEqual(agent.name, "researcher")
        self.assertEqual(agent.description, "Researches topics cleanly.")
        self.assertIs(agent.model, self.model)
        self.assertEqual(agent.tools.names(), ["echo", "ping"])
        self.assertEqual(agent.system_prompt, "Cite verified facts.")

        # Roundtrip through to_json / from_json and to_yaml / from_yaml
        from_json_agent = Agent.from_json(agent.to_json())
        self.assertEqual(from_json_agent.name, "researcher")
        self.assertEqual(from_json_agent.tools.names(), ["echo", "ping"])
        self.assertEqual(from_json_agent.model.name, "gpt-4o")

        from_yaml_rt = Agent.from_yaml(agent.to_yaml())
        self.assertEqual(from_yaml_rt.system_prompt, "Cite verified facts.")

        # File loading with relative catalog path in "tools"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "tools.yaml").write_text(
                self.tool_registry.to_yaml(),
                encoding="utf-8",
            )
            agent_yaml_path = tmp / "agent.yaml"
            agent_yaml_path.write_text(
                """
version: "1.0"
name: file-agent
model:
  name: claude-3-5-sonnet
  sdk_type: anthropic
system_prompt: Loaded from file.
tools: tools.yaml
""",
                encoding="utf-8",
            )
            file_agent = Agent.from_file(agent_yaml_path)
            self.assertEqual(file_agent.name, "file-agent")
            self.assertEqual(file_agent.model.sdk_type, SDKType.ANTHROPIC)
            self.assertEqual(file_agent.tools.names(), ["add", "echo"])

            agent_json_path = tmp / "agent.json"
            agent_json_path.write_text(file_agent.to_json(), encoding="utf-8")
            json_file_agent = Agent.from_file(agent_json_path)
            self.assertEqual(json_file_agent.tools.names(), ["add", "echo"])

            # File without required "version" fails cleanly
            no_ver = tmp / "no_version.yaml"
            no_ver.write_text("model: gpt-4o\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                Agent.from_file(no_ver)

            # Relative missing tools file points at config directory and raises FileNotFoundError
            bad_tools_ref = tmp / "bad_tools.yaml"
            bad_tools_ref.write_text('version: "1.0"\nmodel: gpt-4o\ntools: missing.yaml\n', encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                Agent.from_file(bad_tools_ref)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            Agent(model=self.model, name="   ")
        with self.assertRaises(ValueError):
            Agent(model="   ")
        with self.assertRaises(TypeError):
            Agent(model=123)  # type: ignore[arg-type]
        with self.assertRaises(KeyError):
            Agent(model="unknown-model", model_registry=self.model_registry)
        with self.assertRaises(TypeError):
            Agent(model=self.model, tools=["raw"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Agent(model=self.model, temperature=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Agent(model=self.model, system_prompt="Sys", context_memory=MessageHistory("Other"))
        with self.assertRaises(TypeError):
            Agent(model=self.model, context_memory=[])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Agent(model=self.model, max_iterations=0)

        for bad_cfg in (
            {"unknown_key": 1, "model": "gpt-4o"},
            {"name": "no_model"},
            {"version": "2.0", "model": "gpt-4o"},
            {"model": "gpt-4o", "tools": ["add"]},  # missing tool_registry
            {"model": "gpt-4o", "tools": [{"name": "a", "description": "b"}, {"name": "a", "description": "c"}]},
        ):
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(ValueError):
                    Agent.from_dict(bad_cfg)

        with self.assertRaises(KeyError):
            Agent.from_dict({"model": "gpt-4o", "tools": ["missing"]}, tool_registry=self.tool_registry)
        with self.assertRaises(ValueError):
            Agent.from_yaml("")
        with self.assertRaises(ValueError):
            Agent.from_json("[]")

    def test_docker_environment_preserved_across_tools_and_context_manager(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared_reg = ToolRegistry.from_yaml(
                """
version: "1.0"
execution_environments:
  - name: sandbox
    type: standard-docker
    shared: true
    default: true
tools:
  - name: run_cmd
    description: Run isolated command.
    command: ["echo", "hi"]
""",
                workspace_dir=tmp,
            )
            agent = Agent.from_dict(
                {"model": "gpt-4o", "tools": ["run_cmd"]},
                model_registry=self.model_registry,
                tool_registry=shared_reg,
            )
            self.assertEqual(agent.tools.workspace_dir, tmp)
            self.assertEqual(agent.tools.default_execution_environment, "sandbox")
            self.assertEqual(
                agent.tools.execution_environments["sandbox"],
                ExecutionEnvironment(name="sandbox", type="standard-docker", shared=True, default=True),
            )

            with patch.object(agent.tools, "close") as mock_close:
                with agent as entered:
                    self.assertIs(entered, agent)
                mock_close.assert_called_once()

            child = agent.spawn(name="helper", tool_names=["run_cmd"])
            self.assertEqual(child.tools.workspace_dir, tmp)
            self.assertEqual(child.tools.default_execution_environment, "sandbox")


if __name__ == "__main__":
    unittest.main()
