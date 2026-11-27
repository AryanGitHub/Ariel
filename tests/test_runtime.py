"""Unit tests for the minimal AgentRuntime and run_agent_loop."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from llm_client import LLMClient
from llm_model import LLMModel, SDKType
from message_history import MessageHistory, MessageValidationError
from runtime import AgentRuntime, run_agent_loop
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


class TestAgentRuntime(unittest.TestCase):

    def setUp(self):
        self.model = LLMModel(
            name="gpt-4o",
            api_key_env_name="TEST_OPENAI_KEY",
            sdk_type=SDKType.OPENAI,
        )
        self.tools = ToolRegistry.from_dicts(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "Add two integers.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                }
            ]
        )

    def test_single_turn_without_tool_calls(self):
        client = LLMClient(
            model=self.model,
            context_memory=MessageHistory("Be concise."),
        )
        runtime = AgentRuntime(client=client)

        with patch("runtime.run_llm_call", return_value=_make_response("Hello!")) as mock_call:
            reply = runtime.run("Hi")

        self.assertEqual(reply, "Hello!")
        mock_call.assert_called_once_with(
            client, prompt="Hi", tools=None, tool_choice=None
        )
        self.assertEqual(
            client.context_memory.to_list(),
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        )

    def test_while_true_tool_calling_loop_with_bound_handler(self):
        client = LLMClient(model=self.model)

        def add(a: int, b: int) -> int:
            return a + b

        tools = self.tools.subset(["add"])
        tools.bind_many({"add": add})

        responses = [
            _make_response(
                content=None,
                tool_calls=[
                    _make_tool_call("call_1", "add", '{"a": 2, "b": 3}'),
                    _make_tool_call("call_2", "add", '{"a": 10, "b": 5}'),
                ],
            ),
            _make_response(content="The sums are 5 and 15."),
        ]

        with patch("runtime.run_llm_call", side_effect=responses) as mock_call:
            reply = run_agent_loop(
                client=client,
                prompt="Add (2,3) and (10,5)",
                tools=tools,
                tool_choice="auto",
            )

        expected_schemas = tools.to_openai_tools()
        self.assertEqual(reply, "The sums are 5 and 15.")
        self.assertEqual(mock_call.call_count, 2)
        self.assertEqual(
            mock_call.call_args_list[0].kwargs,
            {"prompt": "Add (2,3) and (10,5)", "tools": expected_schemas, "tool_choice": "auto"},
        )
        self.assertEqual(
            mock_call.call_args_list[1].kwargs,
            {"prompt": None, "tools": expected_schemas, "tool_choice": "auto"},
        )
        self.assertEqual(
            client.context_memory.to_list(),
            [
                {"role": "user", "content": "Add (2,3) and (10,5)"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a": 10, "b": 5}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "5"},
                {"role": "tool", "tool_call_id": "call_2", "content": "15"},
                {"role": "assistant", "content": "The sums are 5 and 15."},
            ],
        )

    def test_tool_output_serialization_dict_responses_and_refusal(self):
        client = LLMClient(model=self.model)

        class CustomObj:
            def __str__(self) -> str:
                return "custom-object"

        tools = ToolRegistry.from_dicts(
            [
                {"name": "json_obj", "description": "Return dict."},
                {"name": "nothing", "description": "Return None."},
                {"name": "raw_obj", "description": "Return custom object."},
            ]
        )
        tools.bind_many(
            {
                "json_obj": lambda: {"ok": True, "sum": 10},
                "nothing": lambda: None,
                "raw_obj": lambda: CustomObj(),
            }
        )

        # Exercise dict-shaped response envelopes as well as None / dict / non-JSON outputs
        responses = [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "json_obj", "arguments": "{}"}},
                                {"id": "c2", "type": "function", "function": {"name": "nothing", "arguments": "{}"}},
                                {"id": "c3", "type": "function", "function": {"name": "raw_obj", "arguments": "{}"}},
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"role": "assistant", "content": None, "refusal": "Policy refusal."}}]},
        ]

        with patch("runtime.run_llm_call", side_effect=responses):
            reply = AgentRuntime(client=client, tools=tools).run("Run serializers")

        self.assertEqual(reply, "Policy refusal.")
        tool_msgs = [m for m in client.context_memory.to_list() if m["role"] == "tool"]
        self.assertEqual(
            tool_msgs,
            [
                {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true, "sum": 10}'},
                {"role": "tool", "tool_call_id": "c2", "content": ""},
                {"role": "tool", "tool_call_id": "c3", "content": "custom-object"},
            ],
        )

    def test_tool_error_feedback_allows_recovery(self):
        client = LLMClient(model=self.model)

        def fail_tool(**_kwargs):
            raise RuntimeError("boom")

        tools = ToolRegistry([Tool(name="fail_tool", description="Always raises.").bind(fail_tool)])
        responses = [
            _make_response(
                content=None,
                tool_calls=[
                    _make_tool_call("c_missing", "missing_tool", "{}"),
                    _make_tool_call("c_bad_json", "fail_tool", "{bad json"),
                    _make_tool_call("c_non_obj", "fail_tool", "[1, 2]"),
                    _make_tool_call("c_boom", "fail_tool", "{}"),
                ],
            ),
            _make_response(content="Recovered after tool errors."),
        ]

        with patch("runtime.run_llm_call", side_effect=responses):
            reply = AgentRuntime(client=client, tools=tools).run("Try tools")

        self.assertEqual(reply, "Recovered after tool errors.")
        tool_msgs = [m for m in client.context_memory.to_list() if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 4)
        self.assertIn("unknown tool 'missing_tool'", tool_msgs[0]["content"])
        self.assertIn("invalid arguments for tool 'fail_tool'", tool_msgs[1]["content"])
        self.assertIn("invalid arguments for tool 'fail_tool'", tool_msgs[2]["content"])
        self.assertIn("Error executing tool 'fail_tool': boom", tool_msgs[3]["content"])

    def test_validation_errors(self):
        client = LLMClient(model=self.model)

        with self.assertRaises(ValueError):
            AgentRuntime(client=client, max_iterations=0)

        with self.assertRaises(ValueError):
            AgentRuntime(client=client, max_iterations=True)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            AgentRuntime(client=client).run("   ")

        with patch("runtime.run_llm_call", return_value={"choices": []}):
            with self.assertRaises(ValueError):
                AgentRuntime(client=client).run("Empty choices")

        with patch("runtime.run_llm_call", return_value={"choices": [{"message": None}]}):
            with self.assertRaises(ValueError):
                AgentRuntime(client=client).run("Missing message")

    def test_turn_rollback_on_missing_executor_max_iterations_and_mid_turn_failure(self):
        base_memory = [{"role": "system", "content": "System"}]
        client = LLMClient(model=self.model, context_memory=MessageHistory("System"))

        with patch(
            "runtime.run_llm_call",
            return_value=_make_response(
                content=None,
                tool_calls=[_make_tool_call("c1", "add", '{"a": 1, "b": 2}')],
            ),
        ):
            with self.assertRaises(ValueError):
                AgentRuntime(client=client).run("Call tool with empty registry")
        self.assertEqual(client.context_memory.to_list(), base_memory)

        # Exceeding max_iterations=2 stops after 2 calls without invoking tools on the 2nd response
        tool_calls_made = []

        def add_tracked(a: int, b: int) -> int:
            tool_calls_made.append((a, b))
            return a + b

        tracked_tools = self.tools.subset(["add"])
        tracked_tools.bind("add", add_tracked)

        loop_responses = [
            _make_response(content=None, tool_calls=[_make_tool_call("c1", "add", '{"a": 1, "b": 2}')]),
            _make_response(content=None, tool_calls=[_make_tool_call("c2", "add", '{"a": 3, "b": 4}')]),
        ]
        with patch("runtime.run_llm_call", side_effect=loop_responses):
            with self.assertRaises(RuntimeError):
                run_agent_loop(
                    client=client,
                    prompt="Loop forever",
                    tools=tracked_tools,
                    max_iterations=2,
                )
        self.assertEqual(tool_calls_made, [(1, 2)])
        self.assertEqual(client.context_memory.to_list(), base_memory)

        # Mid-turn LLM failure after a tool call still rolls back the entire turn
        with patch(
            "runtime.run_llm_call",
            side_effect=[
                _make_response(content=None, tool_calls=[_make_tool_call("c1", "add", '{"a": 2, "b": 2}')]),
                RuntimeError("network failure"),
            ],
        ):
            with self.assertRaises(RuntimeError):
                AgentRuntime(
                    client=client,
                    tools=tracked_tools,
                    max_iterations=5,
                ).run("Fail on second call")
        self.assertEqual(client.context_memory.to_list(), base_memory)

        # Malformed assistant tool calls (duplicate IDs) fail validation and roll back the user prompt
        with patch(
            "runtime.run_llm_call",
            return_value=_make_response(
                content=None,
                tool_calls=[
                    _make_tool_call("dup_id", "add", '{"a": 1, "b": 2}'),
                    _make_tool_call("dup_id", "add", '{"a": 3, "b": 4}'),
                ],
            ),
        ):
            with self.assertRaises(MessageValidationError):
                AgentRuntime(
                    client=client,
                    tools=tracked_tools,
                ).run("Duplicate IDs")
        self.assertEqual(client.context_memory.to_list(), base_memory)

    def test_tool_registry_from_yaml_and_tool_list_integration(self):
        registry = ToolRegistry.from_yaml(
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
"""
        )
        registry.bind("add", lambda a, b: a + b)

        client = LLMClient(model=self.model)
        responses = [
            _make_response(
                content=None,
                tool_calls=[
                    _make_tool_call("c1", "add", '{"a": 7, "b": 8}'),
                    _make_tool_call("c2", "missing", "{}"),
                ],
            ),
            _make_response(content="7 + 8 = 15 (missing tool ignored)."),
        ]
        with patch("runtime.run_llm_call", side_effect=responses) as mock_call:
            reply = run_agent_loop(client=client, prompt="Add 7 and 8", tools=registry)

        self.assertEqual(reply, "7 + 8 = 15 (missing tool ignored).")
        expected_schemas = registry.to_openai_tools()
        self.assertEqual(mock_call.call_args_list[0].kwargs["tools"], expected_schemas)
        msgs = client.context_memory.to_list()
        self.assertEqual(msgs[2], {"role": "tool", "tool_call_id": "c1", "content": "15"})
        self.assertIn("unknown tool 'missing'", msgs[3]["content"])

        # Single-item ToolRegistry works directly
        ping_tool = Tool.from_yaml("name: ping\ndescription: Health check.\n").bind(lambda: "pong")
        ping_registry = ToolRegistry([ping_tool])
        client2 = LLMClient(model=self.model)
        with patch(
            "runtime.run_llm_call",
            side_effect=[
                _make_response(content=None, tool_calls=[_make_tool_call("p1", "ping", "{}")]),
                _make_response(content="pong!"),
            ],
        ) as mock_call2:
            reply2 = AgentRuntime(client=client2, tools=ping_registry).run("Ping")
        self.assertEqual(reply2, "pong!")
        self.assertEqual(mock_call2.call_args_list[0].kwargs["tools"], [ping_tool.to_openai_schema()])

        # Schema-only ToolRegistry without bound handlers or commands raises ValueError and rolls back
        unbound_registry = ToolRegistry.from_yaml("name: add\ndescription: Add two integers.\n")
        client3 = LLMClient(model=self.model, context_memory=MessageHistory("Sys"))
        with patch(
            "runtime.run_llm_call",
            return_value=_make_response(content=None, tool_calls=[_make_tool_call("c1", "add", "{}")]),
        ):
            with self.assertRaises(ValueError):
                AgentRuntime(client=client3, tools=unbound_registry).run("Call unbound")
        self.assertEqual(client3.context_memory.to_list(), [{"role": "system", "content": "Sys"}])

        # Strict ToolRegistry enforcement rejects lists, strings, or None on AgentRuntime
        for bad_tools in ("not-tools", [ping_tool], [{"name": "a", "description": "b"}], None):
            with self.subTest(bad_tools=bad_tools):
                with self.assertRaises(TypeError):
                    AgentRuntime(client=client, tools=bad_tools)  # type: ignore[arg-type]

        # YAML command tool runs inside AgentRuntime and feeds non-zero exit errors back for recovery
        cmd_registry = ToolRegistry.from_yaml(
            f"""
version: "1.0"
tools:
  - name: run_check
    description: Run a check script on input text.
    parameters:
      type: object
      properties:
        mode: {{ type: string }}
      required: [mode]
    command:
      - {sys.executable!r}
      - -c
      - "import sys; m = sys.argv[1]; (print('passed', end='') if m == 'ok' else (sys.stderr.write('bad mode'), sys.exit(1)))"
      - "{{mode}}"
"""
        )
        client4 = LLMClient(model=self.model)
        with patch(
            "runtime.run_llm_call",
            side_effect=[
                _make_response(content=None, tool_calls=[_make_tool_call("c1", "run_check", '{"mode": "fail"}')]),
                _make_response(content=None, tool_calls=[_make_tool_call("c2", "run_check", '{"mode": "ok"}')]),
                _make_response(content="Recovered and passed."),
            ],
        ) as mock_call4:
            reply4 = AgentRuntime(client=client4, tools=cmd_registry).run("Run check")
        self.assertEqual(reply4, "Recovered and passed.")
        self.assertNotIn("command", mock_call4.call_args_list[0].kwargs["tools"][0]["function"])
        cmd_msgs = client4.context_memory.to_list()
        self.assertIn("Command exited with code 1: bad mode", cmd_msgs[2]["content"])
        self.assertEqual(cmd_msgs[4]["content"], "passed")


if __name__ == "__main__":
    unittest.main()
