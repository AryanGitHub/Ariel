"""Unit tests for YAML-driven `Tool` and `ToolRegistry`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import standard_docker_environment
from standard_docker_environment import ExecutionEnvironment
from tool_registry import ToolRegistry
from tools import Tool


def _sample_dotted_add(a: int, b: int) -> int:
    return a + b


class _SampleNamespace:
    @staticmethod
    def multiply(a: int, b: int) -> int:
        return a * b


_SAMPLE_NOT_CALLABLE = 42


class TestTools(unittest.TestCase):
    """Comprehensive tests for `Tool` and `ToolRegistry` YAML loading, binding, and execution."""

    def test_tool_from_yaml_json_dict_and_openai_schema(self) -> None:
        yaml_str = """
name: get_weather
description: Fetch current weather for a city.
parameters:
  type: object
  properties:
    city:
      type: string
      description: City name
    unit:
      anyOf:
        - type: string
          enum: [celsius, fahrenheit]
        - type: "null"
  required: [city, unit]
  additionalProperties: false
strict: true
"""
        t = Tool.from_yaml(yaml_str)
        self.assertEqual(t.name, "get_weather")
        self.assertEqual(t.description, "Fetch current weather for a city.")
        self.assertTrue(t.strict)
        self.assertIsNone(t.handler)

        schema = t.to_openai_schema()
        self.assertEqual(
            schema,
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {
                                "anyOf": [
                                    {"type": "string", "enum": ["celsius", "fahrenheit"]},
                                    {"type": "null"},
                                ]
                            },
                        },
                        "required": ["city", "unit"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
        )

        # Returned schema is deep-copied so external mutations do not alter Tool
        schema["function"]["parameters"]["properties"]["city"]["type"] = "integer"
        self.assertEqual(t.parameters["properties"]["city"]["type"], "string")

        # Zero-arg default parameters & roundtrips (JSON + OpenAI wrapped dict)
        ping = Tool.from_json('{"name": "ping", "description": "Check health."}')
        self.assertEqual(ping.parameters, {"type": "object", "properties": {}})
        wrapped = Tool.from_dict(
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "Echo text.",
                    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
                },
                "handler": f"{__name__}:_sample_dotted_add",
            }
        )
        self.assertEqual(wrapped.name, "echo")
        self.assertEqual(wrapped.handler, f"{__name__}:_sample_dotted_add")
        self.assertEqual(Tool.from_yaml(wrapped.to_yaml()), wrapped)
        self.assertEqual(Tool.from_json(wrapped.to_json()), wrapped)

    def test_tool_bind_and_execute_callable_and_dotted_handler(self) -> None:
        # Unbound tool rejects execution clearly
        unbound = Tool(name="add", description="Add two numbers.")
        with self.assertRaises(ValueError):
            unbound.execute({"a": 1, "b": 2})

        # Python .bind() omits callable from to_dict() while executing cleanly
        bound = unbound.bind(lambda a, b: a + b)
        self.assertIs(bound, unbound)
        self.assertEqual(bound.execute({"a": 4, "b": 6}), 10)
        self.assertNotIn("handler", bound.to_dict())

        # Dotted module:callable and nested class attribute handler strings
        dotted = Tool.from_yaml(
            f"""
name: add_dotted
description: Add via module entrypoint.
parameters:
  type: object
  properties:
    a: {{ type: integer }}
    b: {{ type: integer }}
  required: [a, b]
handler: {__name__}:_sample_dotted_add
"""
        )
        self.assertEqual(dotted.execute({"a": 5, "b": 7}), 12)
        self.assertIn("handler", dotted.to_dict())

        nested = Tool(
            name="mul",
            description="Multiply via staticmethod path.",
            handler=f"{__name__}:_SampleNamespace.multiply",
        )
        self.assertEqual(nested.execute({"a": 3, "b": 9}), 27)

        non_callable_dotted = Tool(
            name="bad",
            description="Points to int constant.",
            handler=f"{__name__}:_SAMPLE_NOT_CALLABLE",
        )
        with self.assertRaises(TypeError):
            non_callable_dotted.execute({})

    def test_tool_command_schema_execution_and_validation(self) -> None:
        cmd_yaml = f"""
name: greet_cli
description: Echo a greeting via Python CLI without shell expansion.
parameters:
  type: object
  properties:
    msg:
      type: string
      description: Message to echo.
  required: [msg]
command:
  - {json.dumps(sys.executable)}
  - -c
  - "import sys; print('hi:' + sys.argv[1], end='')"
  - "{{msg}}"
"""
        t = Tool.from_yaml(cmd_yaml)
        self.assertTrue(t.has_executor)
        self.assertEqual(t.command[-1], "{msg}")

        # OpenAI schema must NOT contain 'command'
        openai_schema = t.to_openai_schema()
        self.assertNotIn("command", openai_schema["function"])
        self.assertNotIn("command", openai_schema)

        # Tool.to_dict() / to_yaml() preserves 'command' cleanly
        self.assertIn("command", t.to_dict())
        self.assertEqual(Tool.from_yaml(t.to_yaml()), t)

        # OpenAI-wrapped dict with outer 'command' works too
        wrapped = Tool.from_dict(
            {
                "type": "function",
                "function": {"name": "ping_cli", "description": "Print ok."},
                "command": [sys.executable, "-c", "print('ok', end='')"],
            }
        )
        self.assertEqual(wrapped.execute(), "ok")

        # Shell metacharacters stay literal arguments (no shell injection)
        out = t.execute({"msg": "hello; echo INJECTED"})
        self.assertEqual(out, "hi:hello; echo INJECTED")

        # Missing placeholder argument raises ValueError
        with self.assertRaises(ValueError):
            t.execute({})

        # Non-zero exit code raises RuntimeError with stderr/exit code
        fail_tool = Tool(
            name="fail_cli",
            description="Exit non-zero.",
            command=[sys.executable, "-c", "import sys; sys.stderr.write('bad arg'); sys.exit(2)"],
        )
        with self.assertRaises(RuntimeError) as ctx:
            fail_tool.execute()
        self.assertIn("code 2", str(ctx.exception))
        self.assertIn("bad arg", str(ctx.exception))

        # Validation: cannot combine handler and command, or use raw shell string / bad placeholders
        with self.assertRaises(ValueError):
            Tool(
                name="both",
                description="Conflict.",
                handler=f"{__name__}:_sample_dotted_add",
                command=[sys.executable, "-V"],
            )
        with self.assertRaises(ValueError):
            t.bind(lambda msg: msg)
        with self.assertRaises(TypeError):
            Tool(name="raw_str", description="Shell string rejected.", command="echo hi")  # type: ignore[arg-type]
        for bad_cmd in (
            [],
            ["   ", "-V"],
            [sys.executable, "{}"],
            [sys.executable, "{bad.attr}"],
            [sys.executable, "{msg!r}"],
        ):
            with self.subTest(bad_cmd=bad_cmd):
                with self.assertRaises(ValueError):
                    Tool(name="bad_cmd", description="Invalid command.", command=bad_cmd)

    def test_command_timeout_truncation_working_dir_and_devnull(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            resolved_tmp = str(Path(tmpdir).resolve())
            tool = Tool.from_dict(
                {
                    "type": "function",
                    "function": {"name": "inspect_env", "description": "Inspect cwd and stdin."},
                    "command": [
                        sys.executable,
                        "-c",
                        "import os, pathlib, sys; print(str(pathlib.Path(os.getcwd()).resolve()) + '|' + str(len(sys.stdin.read())) + '|' + ('X' * 50), end='')",
                    ],
                    "timeout": 5.0,
                    "max_output_chars": 200,
                    "working_dir": tmpdir,
                }
            )
            # Runtime safety fields are preserved in to_dict()/to_yaml() and never leaked to OpenAI schema
            openai_fn = tool.to_openai_schema()["function"]
            for hidden_key in ("command", "timeout", "max_output_chars", "working_dir"):
                self.assertNotIn(hidden_key, openai_fn)
                self.assertIn(hidden_key, tool.to_dict())
            self.assertEqual(Tool.from_yaml(tool.to_yaml()), tool)

            # Working directory + stdin=DEVNULL (EOF immediately) both work
            out = tool.execute()
            self.assertTrue(out.startswith(f"{resolved_tmp}|0|{'X' * 50}"))

        # Missing working_dir fails clearly
        missing_cwd_tool = Tool(
            name="bad_cwd",
            description="Missing dir.",
            command=[sys.executable, "-c", "print('ok')"],
            working_dir=str(Path(tmpdir) / "does_not_exist"),
        )
        with self.assertRaises(FileNotFoundError):
            missing_cwd_tool.execute()

        # Timeout terminates hanging commands cleanly with RuntimeError
        slow_tool = Tool(
            name="slow_cli",
            description="Sleeps past timeout.",
            command=[sys.executable, "-c", "import time; time.sleep(1.0)"],
            timeout=0.05,
        )
        with self.assertRaises(RuntimeError) as ctx:
            slow_tool.execute()
        self.assertIn("timed out after 0.05s", str(ctx.exception))

        # max_output_chars caps both stdout and non-zero stderr details (and Python handler strings)
        verbose_tool = Tool(
            name="verbose_cli",
            description="Prints lots of chars.",
            command=[sys.executable, "-c", "print('A' * 50, end='')"],
            max_output_chars=10,
        )
        self.assertEqual(verbose_tool.execute(), "AAAAAAAAAA\n...[truncated 40 chars]")

        verbose_fail_tool = Tool(
            name="verbose_fail",
            description="Writes lots of stderr.",
            command=[sys.executable, "-c", "import sys; sys.stderr.write('E' * 30); sys.exit(1)"],
            max_output_chars=5,
        )
        with self.assertRaises(RuntimeError) as fail_ctx:
            verbose_fail_tool.execute()
        self.assertIn("EEEEE\n...[truncated 25 chars]", str(fail_ctx.exception))

        py_capped = Tool(
            name="py_capped",
            description="Python handler with max_output_chars.",
            handler=lambda: "Z" * 25,
            max_output_chars=6,
        )
        self.assertEqual(py_capped.execute(), "ZZZZZZ\n...[truncated 19 chars]")

        # Validation of timeout, max_output_chars, and working_dir constraints
        for bad_kwargs in (
            {"command": [sys.executable, "-V"], "timeout": 0},
            {"command": [sys.executable, "-V"], "timeout": -1},
            {"command": [sys.executable, "-V"], "timeout": float("inf")},
            {"command": [sys.executable, "-V"], "timeout": float("nan")},
            {"command": [sys.executable, "-V"], "max_output_chars": 0},
            {"command": [sys.executable, "-V"], "working_dir": "   "},
            {"timeout": 5.0},  # timeout without command rejected
            {"working_dir": "."},  # working_dir without command rejected
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    Tool(name="bad_limits", description="Invalid limits.", **bad_kwargs)

        for bad_type_kwargs in (
            {"command": [sys.executable, "-V"], "timeout": True},
            {"command": [sys.executable, "-V"], "timeout": "5"},
            {"command": [sys.executable, "-V"], "max_output_chars": True},
            {"command": [sys.executable, "-V"], "max_output_chars": 10.5},
            {"command": [sys.executable, "-V"], "working_dir": 123},
        ):
            with self.subTest(bad_type_kwargs=bad_type_kwargs):
                with self.assertRaises(TypeError):
                    Tool(name="bad_types", description="Invalid types.", **bad_type_kwargs)

    def test_strict_mode_schema_validation(self) -> None:
        # Valid strict schema with nested object, array item object, and $defs + $ref
        valid_nested = Tool.from_yaml(
            """
name: create_order
description: Create an order with items and optional note.
parameters:
  type: object
  properties:
    customer:
      type: object
      properties:
        id: { type: string }
      required: [id]
      additionalProperties: false
    items:
      type: array
      items:
        $ref: "#/$defs/OrderItem"
    note:
      anyOf:
        - type: string
        - type: "null"
  required: [customer, items, note]
  additionalProperties: false
  $defs:
    OrderItem:
      type: object
      properties:
        sku: { type: string }
        qty: { type: integer }
      required: [sku, qty]
      additionalProperties: false
strict: true
"""
        )
        self.assertTrue(valid_nested.strict)

        # Valid zero-arg strict tool
        zero_arg_strict = Tool.from_yaml(
            """
name: ping
description: Health check.
parameters:
  type: object
  properties: {}
  required: []
  additionalProperties: false
strict: true
"""
        )
        self.assertTrue(zero_arg_strict.strict)

        # Invalid strict=True cases must fail loudly with ValueError at parse time
        invalid_strict_schemas = [
            # Zero-arg default omitted additionalProperties/required
            {"name": "ping", "description": "Missing strict fields.", "strict": True},
            # Missing additionalProperties: false at root
            {
                "name": "s1",
                "description": "d",
                "strict": True,
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
            },
            # additionalProperties: true rejected
            {
                "name": "s2",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "required": ["a"],
                    "additionalProperties": True,
                },
            },
            # Missing required property
            {
                "name": "s3",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                    "required": ["a"],
                    "additionalProperties": False,
                },
            },
            # Unknown property listed in required
            {
                "name": "s4",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "required": ["a", "ghost"],
                    "additionalProperties": False,
                },
            },
            # Nested object missing additionalProperties: false
            {
                "name": "s5",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "nested": {
                            "type": "object",
                            "properties": {"x": {"type": "integer"}},
                            "required": ["x"],
                        }
                    },
                    "required": ["nested"],
                    "additionalProperties": False,
                },
            },
            # Nested array item object missing required key
            {
                "name": "s6",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rows": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"k": {"type": "string"}},
                                "required": [],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["rows"],
                    "additionalProperties": False,
                },
            },
            # Nested $defs object missing additionalProperties: false
            {
                "name": "s7",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"item": {"$ref": "#/$defs/Item"}},
                    "required": ["item"],
                    "additionalProperties": False,
                    "$defs": {
                        "Item": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                            "required": ["id"],
                        }
                    },
                },
            },
            # Unsupported keywords under strict=True
            {
                "name": "s8",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"oneOf": [{"type": "string"}, {"type": "integer"}]}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "s9",
                "description": "d",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                    "anyOf": [{"type": "object"}],
                },
            },
        ]
        for payload in invalid_strict_schemas:
            with self.subTest(payload=payload["name"]):
                with self.assertRaises(ValueError):
                    Tool.from_dict(payload)

        # strict=False or None leaves non-strict schemas valid
        non_strict = Tool.from_dict(
            {
                "name": "relaxed",
                "description": "Allows omitted required & additionalProperties.",
                "strict": False,
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
            }
        )
        self.assertFalse(non_strict.strict)

    def test_tool_validation_errors(self) -> None:
        bad_cases = [
            {"name": "   ", "description": "Valid"},
            {"name": "ok", "description": "  "},
            {"name": "ok", "description": "Valid", "parameters": "not-a-dict"},
            {"name": "ok", "description": "Valid", "parameters": {"type": "array"}},
            {"name": "ok", "description": "Valid", "parameters": {"type": "object", "properties": []}},
            {"name": "ok", "description": "Valid", "parameters": {"type": "object", "required": [123]}},
            {"name": "ok", "description": "Valid", "parameters": {"type": "object", "required": [""]}},
            {"name": "ok", "description": "Valid", "handler": "missing_colon"},
            {"name": "ok", "description": "Valid", "handler": "mod:"},
            {"name": "ok", "description": "Valid", "extra_field": True},
            {"type": "code_interpreter", "function": {"name": "ok", "description": "Valid"}},
        ]
        for payload in bad_cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    Tool.from_dict(payload)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            Tool(name="ok", description="Valid", strict="yes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Tool(name="ok", description="Valid", handler=123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Tool(name="ok", description="Valid").bind("not-callable")  # type: ignore[arg-type]

        for bad_yaml in ("", "   \n", "- name: list_instead_of_map", "name: [unclosed"):
            with self.assertRaises(ValueError):
                Tool.from_yaml(bad_yaml)

    def test_tool_registry_register_yaml_bind_subset_and_collections(self) -> None:
        catalog_yaml = """
version: "1.0"
tools:
  - name: add
    description: Add two numbers.
    parameters:
      type: object
      properties:
        a: { type: integer }
        b: { type: integer }
      required: [a, b]
  - name: ping
    description: Health check.
"""
        registry = ToolRegistry.from_yaml(catalog_yaml)
        self.assertEqual(len(registry), 2)
        self.assertEqual(registry.names(), ["add", "ping"])
        self.assertIn("add", registry)
        self.assertIn(registry["add"], registry)
        self.assertEqual([t.name for t in registry], ["add", "ping"])

        # Register single tool YAML and list YAML into same registry
        registry.register_yaml("name: read_file\ndescription: Read file contents.\n")
        registry.register_yaml("- name: search\n  description: Search text.\n")
        self.assertEqual(registry.names(), ["add", "ping", "read_file", "search"])

        # Duplicate rejected without overwrite=True; register_many/register_yaml are atomic
        with self.assertRaises(ValueError):
            registry.register_yaml(
                "- name: fresh\n  description: New tool.\n- name: ping\n  description: Dup.\n"
            )
        self.assertNotIn("fresh", registry)

        # Overwrite replaces cleanly
        registry.register_yaml("name: ping\ndescription: Updated health check.\n", overwrite=True)
        self.assertEqual(registry["ping"].description, "Updated health check.")

        # Bind handlers atomically (invalid bind_many makes zero partial updates)
        with self.assertRaises(KeyError):
            registry.bind_many({"add": lambda a, b: a + b, "missing": lambda: None})
        self.assertIsNone(registry["add"].handler)

        registry.bind_many({"add": lambda a, b: a + b, "ping": lambda: "pong"})
        self.assertEqual(registry.execute("add", {"a": 10, "b": 2}), 12)
        self.assertEqual(registry.execute("ping"), "pong")

        # Subset preserves selected tools cleanly for scoping
        scoped = registry.subset(["ping", "add", "ping"])
        self.assertEqual(scoped.names(), ["ping", "add"])
        self.assertEqual(scoped.execute("ping"), "pong")

        with self.assertRaises(KeyError):
            registry.subset(["ping", "nonexistent"])

        # Remove & clear
        removed = registry.remove("search")
        self.assertEqual(removed.name, "search")
        self.assertNotIn("search", registry)
        registry.clear()
        self.assertEqual(len(registry), 0)

    def test_tool_registry_file_roundtrip_and_strict_errors(self) -> None:
        yaml_content = f"""
version: "1.0"
tools:
  - name: add
    description: Add integers.
    parameters:
      type: object
      properties:
        a: {{ type: integer }}
        b: {{ type: integer }}
      required: [a, b]
    handler: {__name__}:_sample_dotted_add
  - name: ping
    description: Return ok.
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            yaml_path = tmp / "tools.yaml"
            yaml_path.write_text(yaml_content, encoding="utf-8")

            reg = ToolRegistry.from_file(yaml_path)
            self.assertEqual(reg.version, "1.0")
            self.assertEqual(reg.names(), ["add", "ping"])
            self.assertEqual(reg.execute("add", {"a": 3, "b": 4}), 7)
            self.assertEqual(len(reg.to_openai_tools()), 2)

            json_path = tmp / "tools.json"
            reg.save_file(json_path)
            reloaded_json = ToolRegistry.from_file(json_path)
            self.assertEqual(reloaded_json.list_tools(), reg.list_tools())

            yml_path = tmp / "tools.yml"
            reg.save_file(yml_path)
            reloaded_yml = ToolRegistry.from_file(yml_path)
            self.assertEqual(reloaded_yml.list_tools(), reg.list_tools())

            # Merge load with overwrite
            extra_path = tmp / "extra.json"
            extra_path.write_text(
                json.dumps(
                    {
                        "version": "1.0",
                        "tools": [{"name": "ping", "description": "New ping"}, {"name": "pong", "description": "Pong"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                reg.load_file(extra_path, overwrite=False)
            reg.load_file(extra_path, overwrite=True)
            self.assertEqual(reg["ping"].description, "New ping")
            self.assertIn("pong", reg)

            # Unsupported extension on save
            with self.assertRaises(ValueError):
                reg.save_file(tmp / "tools.txt")

            # Strict catalog schema errors on files
            bad_file = tmp / "bad.yaml"
            for bad in (
                "",
                "- name: bare_list\n  description: Rejected in catalog files\n",
                'tools:\n  - name: missing_version\n    description: x\n',
                'version: 1.0\ntools:\n  - name: float_ver\n    description: x\n',
                'version: "2.0"\ntools:\n  - name: bad_ver\n    description: x\n',
                'version: "1.0"\ntools: not-a-list\n',
            ):
                bad_file.write_text(bad, encoding="utf-8")
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        ToolRegistry.from_file(bad_file)

    def test_from_json_and_register_json(self):
        # Catalog format
        catalog_json = json.dumps(
            {
                "version": "1.0",
                "tools": [
                    {
                        "name": "ping",
                        "description": "Return pong.",
                        "parameters": {"type": "object", "properties": {}, "required": []},
                    }
                ],
            }
        )
        reg = ToolRegistry.from_json(catalog_json)
        self.assertEqual([t.name for t in reg.list_tools()], ["ping"])
        self.assertEqual(reg.version, "1.0")

        # JSON array of tool objects with overwrite check
        list_json = json.dumps(
            [
                {"name": "ping", "description": "Updated ping."},
                {"name": "pong", "description": "Return ping."},
            ]
        )
        with self.assertRaises(ValueError):
            reg.register_json(list_json, overwrite=False)
        added = reg.register_json(list_json, overwrite=True)
        self.assertEqual([tool.name for tool in added], ["ping", "pong"])
        self.assertEqual(reg["ping"].description, "Updated ping.")

        # Single tool object
        single_reg = ToolRegistry.from_json(
            json.dumps({"name": "echo", "description": "Echo input."})
        )
        self.assertEqual([t.name for t in single_reg.list_tools()], ["echo"])

        # Invalid JSON and unsupported shapes
        for bad in ("", "   ", "{bad json", "42", '"just a string"'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ToolRegistry.from_json(bad)

        with self.assertRaises(TypeError):
            reg.register_json(123)  # type: ignore[arg-type]

    def test_from_dicts(self):
        existing_tool = ToolRegistry.from_json(
            json.dumps({"name": "ping", "description": "Return pong."})
        )["ping"]
        reg = ToolRegistry.from_dicts(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "description": "Return pong.",
                        "parameters": {"type": "object", "properties": {}, "required": []},
                    },
                },
                {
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
            ]
        )
        self.assertEqual([t.name for t in reg.list_tools()], ["ping", "add"])
        self.assertEqual(reg.to_openai_tools()[1]["function"]["name"], "add")

        for bad_items in ("not-a-sequence", 123, ["not-a-dict"], [existing_tool]):
            with self.subTest(bad_items=bad_items):
                with self.assertRaises(TypeError):
                    ToolRegistry.from_dicts(bad_items)  # type: ignore[arg-type]

    def test_execution_environments_catalog_routing_and_validation(self) -> None:
        yaml_catalog = """
version: "1.0"
execution_environments:
  - name: py_sandbox
    type: standard-docker
    shared: true
    default: true
  - name: clean_iso
    type: standard-docker
    shared: false
tools:
  - name: default_cmd
    description: Uses default py_sandbox environment.
    command: ["python", "--version"]
  - name: one_shot_cmd
    description: Uses isolated container per call.
    command: ["echo", "hi"]
    execution_environment: clean_iso
  - name: host_cmd
    description: Runs natively on host.
    command: ["echo", "host"]
    execution_environment: native
"""
        with tempfile.TemporaryDirectory() as tmp:
            registry = ToolRegistry.from_yaml(yaml_catalog, workspace_dir=tmp)
            self.assertEqual(registry.default_execution_environment, "py_sandbox")
            self.assertEqual(
                set(registry.execution_environments.keys()), {"py_sandbox", "clean_iso"}
            )
            self.assertEqual(registry.workspace_dir, tmp)

            # Never leak execution_environment into OpenAI schemas, preserve in to_dict
            for openai_tool in registry.to_openai_tools():
                self.assertNotIn("execution_environment", openai_tool["function"])
                self.assertNotIn("execution_environment", openai_tool)
            exported = registry.to_dict()
            self.assertEqual(len(exported["execution_environments"]), 2)
            self.assertEqual(
                ToolRegistry.from_yaml(
                    json.dumps(exported), workspace_dir=tmp
                ).to_dict(),
                exported,
            )

            # subset preserves environments and workspace_dir
            sub = registry.subset(["default_cmd"])
            self.assertEqual(set(sub.execution_environments.keys()), {"py_sandbox", "clean_iso"})
            self.assertEqual(sub.workspace_dir, tmp)

            # OpenAI wrapped dict preserves outer execution_environment
            wrapped = Tool.from_dict(
                {
                    "type": "function",
                    "function": {"name": "w", "description": "Wrapped."},
                    "execution_environment": "clean_iso",
                }
            )
            self.assertEqual(wrapped.execution_environment, "clean_iso")

            # Native tool executes directly without touching Docker
            with patch.object(standard_docker_environment, "docker", None):
                native_out = registry.execute("host_cmd", {})
            self.assertEqual(native_out.strip(), "host")

            # Docker-bound tools delegate to DockerEnvironmentManager with resolved env
            with patch(
                "standard_docker_environment.DockerEnvironmentManager.execute_tool",
                return_value="docker-ok",
            ) as mock_exec, patch(
                "standard_docker_environment.DockerEnvironmentManager.close"
            ) as mock_close:
                with registry:
                    res = registry.execute("one_shot_cmd", {})
                self.assertEqual(res, "docker-ok")
                mock_exec.assert_called_once()
                _, kwargs = mock_exec.call_args
                self.assertEqual(kwargs["env"].name, "clean_iso")
                self.assertFalse(kwargs["env"].shared)
                mock_close.assert_called_once()

    def test_execution_environment_errors_and_atomicity(self) -> None:
        with self.assertRaises(TypeError):
            Tool(name="bad_type", description="x", execution_environment=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Tool(name="blank_env", description="x", execution_environment="   ")

        # Duplicate env names, multiple defaults, unknown referenced env
        for bad_yaml in (
            """
version: "1.0"
execution_environments:
  - name: dup
    type: native
  - name: dup
    type: standard-docker
tools: []
""",
            """
version: "1.0"
execution_environments:
  - name: a
    type: native
    default: true
  - name: b
    type: standard-docker
    default: true
tools: []
""",
            """
version: "1.0"
execution_environments:
  - name: py
    type: standard-docker
tools:
  - name: broken
    description: Unknown env ref.
    command: ["echo", "hi"]
    execution_environment: nonexistent
""",
            """
version: "1.0"
execution_environments: not-a-list
tools: []
""",
        ):
            with self.subTest(bad_yaml=bad_yaml):
                with self.assertRaises(ValueError):
                    ToolRegistry.from_yaml(bad_yaml)

        # Failed catalog load must leave existing registry state untouched
        reg = ToolRegistry(
            execution_environments=[ExecutionEnvironment(name="host", type="native")]
        )
        reg.register(Tool(name="keep_me", description="Keep.", command=["echo", "ok"]))
        with self.assertRaises(ValueError):
            reg.register_yaml(
                """
version: "1.0"
execution_environments:
  - name: sandbox
    type: standard-docker
tools:
  - name: valid_one
    description: Ok.
    command: ["echo", "1"]
    execution_environment: sandbox
  - name: broken_two
    description: Bad ref.
    command: ["echo", "2"]
    execution_environment: missing_env
"""
            )
        self.assertEqual(reg.names(), ["keep_me"])
        self.assertEqual(list(reg.execution_environments.keys()), ["host"])


if __name__ == "__main__":
    unittest.main()
