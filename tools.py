"""YAML-driven OpenAI tool definitions and execution for Ariel agents.

Typical usage:
    tool = Tool.from_yaml('''
    name: add
    description: Add two integers.
    parameters:
      type: object
      properties:
        a: { type: integer }
        b: { type: integer }
      required: [a, b]
    ''').bind(lambda a, b: a + b)

    openai_schema = tool.to_openai_schema()
    result = tool.execute({"a": 2, "b": 3})  # -> 5
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass, field
import importlib
import json
import math
import os
from pathlib import Path
import string
import subprocess
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import yaml


DEFAULT_COMMAND_TIMEOUT: float = 30.0  #in seconds
DEFAULT_MAX_OUTPUT_CHARS: int = 16_000

_STRICT_UNSUPPORTED_KEYWORDS = (
    "allOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "dependentRequired",
    "dependentSchemas",
)

_TOOL_ALLOWED_KEYS = frozenset(
    {
        "name",
        "description",
        "parameters",
        "strict",
        "handler",
        "command",
        "timeout",
        "max_output_chars",
        "working_dir",
        "execution_environment",
    }
)


@dataclass
class Tool:
    """Stores one OpenAI-compatible tool schema and optional execution target.

    Why it exists:
        Keeps a tool's name, LLM-facing description, JSON Schema `parameters`,
        optional `strict` flag, and optional runtime execution settings
        (`handler` for Python or `command`, `timeout`, `working_dir`, and
        `max_output_chars` for external CLI/scripts) together in one validated
        object loaded cleanly from YAML, JSON, or Python dicts — without leaking
        execution fields to the OpenAI API schema.

    Attributes:
        name: Unique non-empty tool name sent to the LLM (e.g. `"add"`).
        description: Non-empty explanation telling the LLM when/how to call it.
        parameters: JSON Schema `"object"` dict describing expected arguments.
        strict: Optional OpenAI structured-tool strict mode flag (`True`/`False`).
        handler: Optional Python callable attached via `.bind()`, a dotted
            import string (`"pkg.mod:func"`), or `None` when using `command`
            or schema-only registration prior to `.bind()`.
        command: Optional external CLI command argv list template (e.g.
            `[".venv/bin/python", "scripts/check.py", "--", "{target}"]`),
            mutually exclusive with `handler` and never sent to OpenAI.
        timeout: Optional timeout in seconds for external `command` execution
            (defaults to `DEFAULT_COMMAND_TIMEOUT` = `30.0`s when `None`);
            only valid with `command`, never sent to OpenAI.
        max_output_chars: Optional maximum string output length returned to the
            caller/LLM (defaults to `DEFAULT_MAX_OUTPUT_CHARS` = `16_000` for
            `command` tools; also truncates string output from `handler` when
            explicitly set); never sent to OpenAI.
        working_dir: Optional working directory path (`cwd`) for external `command`
            execution; only valid with `command`, never sent to OpenAI.
        execution_environment: Optional execution environment name referencing an
            entry in `ToolRegistry` (`"native"` or `"standard-docker"`), or `None`
            to use the registry's default environment; never sent to OpenAI.
    """

    name: str
    description: str
    parameters: Dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    strict: Optional[bool] = None
    handler: Optional[Union[str, Callable[..., Any]]] = None
    command: Optional[List[str]] = None
    timeout: Optional[float] = None
    max_output_chars: Optional[int] = None
    working_dir: Optional[str] = None
    execution_environment: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate tool fields and normalize `parameters`, `command`, and limits.

        Why it exists:
            Catches missing tool names, empty descriptions, malformed parameter
            schemas, conflicting `handler` + `command`, invalid command/handler
            formats, or bad timeout/size/directory limits right when a `Tool`
            is created instead of failing mid-turn.

        What it does:
        1. Verifies `name` and `description` are non-empty, non-whitespace strings.
        2. Normalizes and validates `parameters` via `_normalize_parameters_schema()`.
        3. Verifies `strict` is either `None` or a `bool`; when `strict is True`,
           validates OpenAI strict-mode JSON Schema rules recursively via
           `_validate_strict_parameters()`.
        4. Rejects specifying both `handler` and `command` on the same tool.
        5. Verifies `handler` is `None`, callable, or a valid `"module:attr"` string.
        6. Normalizes and validates `command` via `_normalize_command()` when provided.
        7. Validates optional `timeout` (finite number `> 0`), `working_dir`
           (non-empty path string), and `max_output_chars` (positive non-bool `int`),
           requiring `command` whenever `timeout` or `working_dir` is set.

        Raises:
            ValueError: If `name` or `description` is empty/non-string, `parameters`
                is not a valid object JSON Schema (or violates `strict=True` rules),
                both `handler` and `command` are set, `handler`/`command` formatting
                is invalid, `timeout` / `max_output_chars` is `<= 0` (or non-finite),
                `working_dir` is blank, or `timeout`/`working_dir` is set without
                `command`.
            TypeError: If `strict`, `handler`, `command`, `timeout`,
                `max_output_chars`, or `working_dir` has an unsupported type.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Tool name must be a non-empty string.")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(f"Tool '{self.name}' description must be a non-empty string.")

        self.parameters = _normalize_parameters_schema(self.parameters)

        if self.strict is not None and not isinstance(self.strict, bool):
            raise TypeError(
                f"Tool '{self.name}' strict flag must be a bool or None, got {type(self.strict).__name__}."
            )
        if self.strict is True:
            _validate_strict_parameters(self.parameters, tool_name=self.name)

        if self.handler is not None and self.command is not None:
            raise ValueError(
                f"Tool '{self.name}' cannot specify both 'handler' and 'command'."
            )

        if self.handler is not None and not callable(self.handler):
            if isinstance(self.handler, str):
                _validate_handler_path(self.handler)
            else:
                raise TypeError(
                    f"Tool '{self.name}' handler must be a callable, 'module:func' string, or None, "
                    f"got {type(self.handler).__name__}."
                )

        if self.command is not None:
            self.command = _normalize_command(self.command, tool_name=self.name)

        if self.timeout is not None:
            if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)):
                raise TypeError(
                    f"Tool '{self.name}' timeout must be a positive number, got {type(self.timeout).__name__}."
                )
            if not math.isfinite(self.timeout) or self.timeout <= 0:
                raise ValueError(
                    f"Tool '{self.name}' timeout must be a finite number > 0, got {self.timeout!r}."
                )
            self.timeout = float(self.timeout)

        if self.max_output_chars is not None:
            if isinstance(self.max_output_chars, bool) or not isinstance(self.max_output_chars, int):
                raise TypeError(
                    f"Tool '{self.name}' max_output_chars must be a positive integer, "
                    f"got {type(self.max_output_chars).__name__}."
                )
            if self.max_output_chars <= 0:
                raise ValueError(
                    f"Tool '{self.name}' max_output_chars must be > 0, got {self.max_output_chars}."
                )

        if self.working_dir is not None:
            if isinstance(self.working_dir, os.PathLike):
                self.working_dir = os.fspath(self.working_dir)
            elif not isinstance(self.working_dir, str):
                raise TypeError(
                    f"Tool '{self.name}' working_dir must be a string path or None, "
                    f"got {type(self.working_dir).__name__}."
                )
            if not self.working_dir.strip():
                raise ValueError(f"Tool '{self.name}' working_dir cannot be empty.")

        if self.command is None and (self.timeout is not None or self.working_dir is not None):
            raise ValueError(
                f"Tool '{self.name}' can only set 'timeout' or 'working_dir' when 'command' is configured."
            )

        if self.execution_environment is not None:
            if not isinstance(self.execution_environment, str):
                raise TypeError(
                    f"Tool '{self.name}' execution_environment must be a string or None, "
                    f"got {type(self.execution_environment).__name__}."
                )
            cleaned_env = self.execution_environment.strip()
            if not cleaned_env:
                raise ValueError(f"Tool '{self.name}' execution_environment cannot be empty.")
            self.execution_environment = cleaned_env

    @property
    def has_executor(self) -> bool:
        """Return `True` when this tool has either a Python `handler` or CLI `command`.

        Why it exists:
            Gives `AgentRuntime` a single check to verify whether a tool has a
            Python `handler` or CLI `command` configured.

        What it does:
        1. Returns `self.handler is not None or self.command is not None`.

        Returns:
            `True` if a handler or command is configured, otherwise `False`.
        """
        return self.handler is not None or self.command is not None

    def bind(self, func: Callable[..., Any]) -> Tool:
        """Attach a Python callable to execute when this tool is called by name.

        Why it exists:
            Lets YAML files hold clean, declarative schemas (`name`, `description`,
            `parameters`) without import strings, while Python code attaches the
            runnable function safely afterward.

        What it does:
        1. Checks `callable(func)` (`TypeError` otherwise) and verifies `self.command`
           is not already set (`ValueError` otherwise).
        2. Stores `func` in `self.handler` without altering `self.parameters`.
        3. Returns `self` so calls can chain cleanly (`Tool.from_yaml(...).bind(fn)`).

        Args:
            func: Callable accepting keyword arguments matching `self.parameters`.

        Returns:
            The same `Tool` instance (`self`) with `handler` set to `func`.

        Raises:
            TypeError: If `func` is not callable.
            ValueError: If `self.command` is already configured on this tool.

        Example:
            ```python
            tool = Tool.from_yaml(yaml_text).bind(lambda a, b: a + b)
            ```
        """
        if not callable(func):
            raise TypeError(f"Bound handler for tool '{self.name}' must be callable.")
        if self.command is not None:
            raise ValueError(
                f"Cannot bind a Python handler to tool '{self.name}' when 'command' is already set."
            )
        self.handler = func
        return self

    def execute(self, args: Optional[Mapping[str, Any]] = None) -> Any:
        """Invoke this tool's `handler` (Python) or `command` (external process) with `args`.

        Why it exists:
            Provides one uniform way to run a `Tool` lazily regardless of whether
            it uses a `.bind()` callable, a `"module:func"` Python `handler`, or
            an external argv `command` list.

        What it does:
        1. Validates `args` is `None` or a `Mapping` (`TypeError` otherwise).
        2. If `self.command` is set, runs `_execute_command(...)` with `timeout`,
           `working_dir`, and `max_output_chars` (defaulting to `30.0`s / `16_000` chars).
        3. Else ensures `self.handler` is configured (`ValueError` if `None`),
           resolves `"module:func"` strings lazily via `_resolve_dotted_handler()`,
           calls `fn(**kwargs)`, and applies `self.max_output_chars` if set on a
           `str` return value.

        Args:
            args: Optional mapping of decoded tool arguments (defaults to `{}`).

        Returns:
            Raw (or truncated string) return value from the Python handler, or
            bounded stdout/stderr text from the executed external command.

        Raises:
            TypeError: If `args` is provided and not a mapping.
            ValueError: If neither `handler` nor `command` is set, a handler
                path is invalid, or a `{param}` placeholder argument is missing.
            ImportError: If a dotted handler module cannot be imported.
            AttributeError: If a dotted handler attribute does not exist.
            FileNotFoundError: If `working_dir` or command executable does not exist.
            RuntimeError: If an external `command` times out or exits non-zero.

        Example:
            ```python
            tool.execute({"a": 2, "b": 3})  # -> 5
            ```
        """
        if args is not None and not isinstance(args, Mapping):
            raise TypeError(f"Tool arguments must be a mapping or None, got {type(args).__name__}.")
        kwargs = dict(args) if args is not None else {}

        if self.command is not None:
            return _execute_command(
                self.command,
                kwargs,
                timeout=self.timeout,
                max_output_chars=self.max_output_chars,
                working_dir=self.working_dir,
            )

        if self.handler is None:
            raise ValueError(
                f"Tool '{self.name}' has no handler or command configured. "
                "Bind a callable with .bind(...) or bind_many(...) first."
            )

        fn = self.handler if callable(self.handler) else _resolve_dotted_handler(self.handler)
        result = fn(**kwargs)
        if self.max_output_chars is not None and isinstance(result, str):
            return _truncate_output(result, limit=self.max_output_chars)
        return result

    def to_openai_schema(self) -> Dict[str, Any]:
        """Convert this tool into an OpenAI Chat Completions tool schema dict.

        Why it exists:
            LLM APIs (`litellm.completion(..., tools=...)`) require a nested
            `{"type": "function", "function": {...}}` dictionary without runtime
            execution fields like `handler` or `command`. Returning a deep copy
            prevents caller edits from mutating stored schemas.

        What it does:
        1. Wraps `name`, `description`, and a deep copy of `parameters` under
           `{"type": "function", "function": ...}`.
        2. Includes `"strict": self.strict` inside `"function"` when set (never
           forwards `handler` or `command`).

        Returns:
            OpenAI-compatible tool definition dictionary ready for `run_llm_call()`.

        Example:
            ```python
            schema = tool.to_openai_schema()
            # {"type": "function", "function": {"name": "add", ...}}
            ```
        """
        function_payload: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
        }
        if self.strict is not None:
            function_payload["strict"] = self.strict
        return {
            "type": "function",
            "function": function_payload,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this tool's declarative configuration to a plain dictionary.

        Why it exists:
            Produces a YAML/JSON-safe dictionary for `to_yaml()`, `to_json()`, and
            `ToolRegistry.to_dict()`, keeping string `handler` paths and `command`
            lists while safely omitting live Python callable objects.

        What it does:
        1. Builds `{"name": ..., "description": ..., "parameters": copy.deepcopy(...)}`.
        2. Includes `"strict"` if not `None`, `"handler"` if it is a `str`,
           `"command"` (copied list) if not `None`, and optional `"timeout"`,
           `"max_output_chars"`, or `"working_dir"` when set.

        Returns:
            Dictionary containing the tool's serializable specification fields.

        Example:
            ```python
            data = tool.to_dict()
            ```
        """
        payload: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
        }
        if self.strict is not None:
            payload["strict"] = self.strict
        if isinstance(self.handler, str):
            payload["handler"] = self.handler
        if self.command is not None:
            payload["command"] = list(self.command)
        if self.timeout is not None:
            payload["timeout"] = self.timeout
        if self.max_output_chars is not None:
            payload["max_output_chars"] = self.max_output_chars
        if self.working_dir is not None:
            payload["working_dir"] = self.working_dir
        if self.execution_environment is not None:
            payload["execution_environment"] = self.execution_environment
        return payload

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize this tool configuration to a JSON string.

        Why it exists:
            Exports a standalone tool definition as portable JSON.

        What it does:
        1. Encodes `self.to_dict()` with `json.dumps(..., indent=indent)`.

        Args:
            indent: Indentation spaces for pretty JSON (`2` by default, or `None`
                for compact JSON).

        Returns:
            JSON string representing the tool specification.

        Example:
            ```python
            raw_json = tool.to_json(indent=2)
            ```
        """
        return json.dumps(self.to_dict(), indent=indent)

    def to_yaml(self) -> str:
        """Serialize this tool configuration to a YAML string.

        Why it exists:
            Exports a standalone tool definition in clean, human-editable YAML
            preserving key order (`sort_keys=False`).

        What it does:
        1. Encodes `self.to_dict()` with `yaml.safe_dump(..., sort_keys=False)`.

        Returns:
            YAML string representing the tool specification.

        Example:
            ```python
            raw_yaml = tool.to_yaml()
            ```
        """
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_dict(cls, data: Union[Dict[str, Any], str]) -> Tool:
        """Create a `Tool` from a dictionary, YAML string, or JSON string.

        Why it exists:
            Gives callers one flexible constructor that accepts flat dicts/YAML/JSON
            or already-wrapped OpenAI `{"type": "function", "function": {...}}`
            tool dictionaries while catching unknown fields early.

        What it does:
        1. If `data` is a `str`, parses it via `_parse_yaml_or_json(data)`.
        2. Verifies the payload is a `dict` (`TypeError`/`ValueError` otherwise).
        3. If it uses OpenAI's `{"type": "function", "function": {...}}` wrapper,
           unwraps the nested `"function"` fields cleanly (preserving outer execution
           fields such as `"handler"`, `"command"`, `"timeout"`, `"max_output_chars"`,
           and `"working_dir"` if present).
        4. Rejects unsupported keys outside `{"name", "description", "parameters", "strict", "handler", "command", "timeout", "max_output_chars", "working_dir"}`.
        5. Constructs and returns `cls(**normalized)`.

        Note:
            This is a `@classmethod` on `Tool` (`cls` is passed automatically).

        Args:
            data: Tool dictionary, YAML object string, or JSON object string.

        Returns:
            Validated `Tool` instance.

        Raises:
            TypeError: If `data` is not a `dict` or `str`, or `strict`/`handler` types
                are invalid.
            ValueError: If string input is empty/invalid YAML/JSON, not a dict,
                contains unknown keys, or fails `Tool` validation.
            json.JSONDecodeError: If string input starts with `{` or `[` and fails
                both JSON and YAML parsing.

        Example:
            ```python
            t = Tool.from_dict({"name": "ping", "description": "Check health."})
            ```
        """
        if isinstance(data, str):
            parsed: Any = _parse_yaml_or_json(data)
        elif isinstance(data, Mapping):
            parsed = dict(data)
        else:
            raise TypeError(
                f"Expected dict/mapping, YAML string, or JSON string, got {type(data).__name__}."
            )

        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"Expected a YAML/JSON object or dictionary, got {type(parsed).__name__}."
            )

        payload = dict(parsed)
        if "function" in payload:
            tool_type = payload.get("type")
            if tool_type is not None and tool_type != "function":
                raise ValueError(
                    f"Unsupported tool type {tool_type!r}; expected 'function'."
                )
            fn_block = payload.get("function")
            if not isinstance(fn_block, Mapping):
                raise ValueError("Tool 'function' field must be a mapping/object.")
            allowed_outer = {
                "type",
                "function",
                "handler",
                "command",
                "timeout",
                "max_output_chars",
                "working_dir",
                "execution_environment",
            }
            unknown_outer = set(payload.keys()) - allowed_outer
            if unknown_outer:
                raise ValueError(f"Unsupported outer tool keys: {sorted(unknown_outer)}.")
            unwrapped = dict(fn_block)
            for extra_key in (
                "handler",
                "command",
                "timeout",
                "max_output_chars",
                "working_dir",
                "execution_environment",
            ):
                if extra_key in payload and extra_key not in unwrapped:
                    unwrapped[extra_key] = payload[extra_key]
            payload = unwrapped

        unknown_keys = set(payload.keys()) - _TOOL_ALLOWED_KEYS
        if unknown_keys:
            raise ValueError(f"Unsupported tool fields: {sorted(unknown_keys)}.")

        return cls(**payload)

    @classmethod
    def from_yaml(cls, yaml_str: str) -> Tool:
        """Create a `Tool` directly from a YAML string.

        Why it exists:
            Makes registering a single tool from an inline YAML block or snippet
            explicit and readable while enforcing YAML parsing.

        What it does:
        1. Validates `yaml_str` is a non-empty string.
        2. Parses YAML safely via `yaml.safe_load()` (raising `ValueError` on syntax errors).
        3. Passes the parsed mapping to `cls.from_dict()`.

        Note:
            This is a `@classmethod` on `Tool` (`cls` is passed automatically).

        Args:
            yaml_str: YAML string describing one tool mapping.

        Returns:
            Validated `Tool` instance.

        Raises:
            TypeError: If `yaml_str` is not a `str`.
            ValueError: If `yaml_str` is blank, invalid YAML, not a mapping, or
                fails `Tool` validation.

        Example:
            ```python
            t = Tool.from_yaml("name: ping\ndescription: Health check.\n")
            ```
        """
        if not isinstance(yaml_str, str):
            raise TypeError(f"yaml_str must be a string, got {type(yaml_str).__name__}.")
        if not yaml_str.strip():
            raise ValueError("YAML tool string cannot be empty.")
        try:
            parsed = yaml.safe_load(yaml_str)
        except yaml.YAMLError as err:
            raise ValueError(f"Invalid YAML for Tool: {err}") from err
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected a YAML mapping for Tool, got {type(parsed).__name__}."
            )
        return cls.from_dict(parsed)

    @classmethod
    def from_json(cls, json_str: str) -> Tool:
        """Create a `Tool` directly from a JSON string.

        Why it exists:
            Provides a strict JSON constructor for tool specs without YAML fallback.

        What it does:
        1. Validates `json_str` is a non-empty string and parses with `json.loads()`.
        2. Passes the parsed dict to `cls.from_dict()`.

        Note:
            This is a `@classmethod` on `Tool` (`cls` is passed automatically).

        Args:
            json_str: Valid JSON string representing one tool mapping.

        Returns:
            Validated `Tool` instance.

        Raises:
            TypeError: If `json_str` is not a `str`.
            json.JSONDecodeError: If `json_str` is invalid JSON.
            ValueError: If `json_str` is blank, not a JSON object, or fails validation.

        Example:
            ```python
            t = Tool.from_json('{"name": "ping", "description": "Health check."}')
            ```
        """
        if not isinstance(json_str, str):
            raise TypeError(f"json_str must be a string, got {type(json_str).__name__}.")
        if not json_str.strip():
            raise ValueError("JSON tool string cannot be empty.")
        parsed = json.loads(json_str)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected a JSON object for Tool, got {type(parsed).__name__}."
            )
        return cls.from_dict(parsed)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_yaml_or_json(raw: str) -> Any:
    """Parse a non-empty JSON or YAML string into Python data.

    Why it exists:
        Keeps string parsing uniform between JSON and YAML while preserving strict
        `JSONDecodeError` reporting when input begins with `{` or `[`.

    What it does:
    1. Rejects blank/whitespace-only strings with `ValueError`.
    2. Tries `json.loads()` first; on failure, falls back to `yaml.safe_load()`.
    3. Re-raises `json.JSONDecodeError` when input looks like JSON (`{` / `[`) and
       YAML also fails, or raises `ValueError` on invalid YAML syntax.

    Used in:
        `Tool.from_dict()` — parses raw string inputs before field normalization.

    Args:
        raw: Non-empty JSON or YAML text string.

    Returns:
        Decoded Python object from JSON or YAML.

    Raises:
        ValueError: If `raw` is blank or invalid YAML.
        json.JSONDecodeError: If JSON-like input (`{`/`[`) fails both parsers.
    """
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Input string cannot be empty.")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as json_err:
        try:
            return yaml.safe_load(stripped)
        except yaml.YAMLError as yaml_err:
            if stripped.startswith(("{", "[")):
                raise json_err
            raise ValueError(f"Invalid JSON or YAML input: {yaml_err}") from yaml_err


def _normalize_parameters_schema(parameters: Any) -> Dict[str, Any]:
    """Validate and normalize a tool's OpenAI JSON Schema `parameters` mapping.

    Why it exists:
        OpenAI tool calls always expect an `"object"` JSON Schema at the root of
        `"parameters"`. Normalizing omitted `"type"` / `"properties"` defaults and
        checking `"required"` early prevents silent schema mistakes later.

    What it does:
    1. If `parameters` is `None`, returns `{"type": "object", "properties": {}}`.
    2. Verifies `parameters` is a `Mapping` and deep-copies it to avoid caller aliasing.
    3. Defaults omitted `"type"` to `"object"` and rejects any non-`"object"` root type.
    4. Defaults omitted `"properties"` to `{}` and verifies `"properties"` is a `dict`.
    5. When `"required"` is present, verifies it is a `list` of non-empty strings.

    Used in:
        `Tool.__post_init__()` — normalizes `self.parameters` upon construction.

    Args:
        parameters: JSON Schema mapping or `None` for zero-argument tools.

    Returns:
        Normalized deep copy of the object JSON Schema dictionary.

    Raises:
        ValueError: If `parameters` is not a mapping/None, `"type"` != `"object"`,
            `"properties"` is not a dict, or `"required"` is not a list of strings.
    """
    if parameters is None:
        return {"type": "object", "properties": {}}
    if not isinstance(parameters, Mapping):
        raise ValueError(
            f"Tool parameters must be a JSON Schema mapping/object, got {type(parameters).__name__}."
        )

    schema = copy.deepcopy(dict(parameters))
    schema_type = schema.setdefault("type", "object")
    if schema_type != "object":
        raise ValueError(
            f"Tool parameters 'type' must be 'object', got {schema_type!r}."
        )

    props = schema.setdefault("properties", {})
    if not isinstance(props, dict):
        raise ValueError(
            f"Tool parameters 'properties' must be a dict, got {type(props).__name__}."
        )

    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or not all(
            isinstance(item, str) and item.strip() for item in required
        ):
            raise ValueError(
                "Tool parameters 'required' must be a list of non-empty strings."
            )
    return schema


def _validate_strict_parameters(
    node: Any,
    *,
    tool_name: str,
    path: str = "parameters",
) -> None:
    """Recursively validate OpenAI `strict: true` JSON Schema constraints.

    Why it exists:
        OpenAI rejects `strict: true` tool schemas with HTTP 400 if any object
        omits `additionalProperties: false`, leaves any property out of
        `required`, or uses unsupported JSON Schema keywords (`allOf`, `oneOf`,
        `not`, `if`/`then`/`else`, dependencies, or root `anyOf`). Checking
        these rules at parse time catches broken schemas immediately on load
        instead of failing mid-conversation.

    What it does:
    1. Verifies `node` is a `Mapping`.
    2. Rejects unsupported strict-mode keywords (`_STRICT_UNSUPPORTED_KEYWORDS`),
       plus root-level `anyOf` at `path == "parameters"`.
    3. Whenever `node` defines an object (`type == "object"`, `"object"` inside
       a `type` list, or `"properties"` present):
       - Requires `node.get("additionalProperties") is False`.
       - Requires `properties` (mapping) and `required` (list of non-empty
         strings) where `required` includes every key in `properties` and
         references no unknown keys.
    4. Recurses into nested schemas inside `properties`, `items`, `prefixItems`,
       `anyOf`, `$defs`, and `definitions`.

    Used in:
        `Tool.__post_init__()` — runs when `self.strict is True`.

    Args:
        node: JSON Schema mapping node being validated.
        tool_name: Tool name included in validation error messages.
        path: Dotted location inside `parameters` for clear error messages.

    Raises:
        ValueError: If any OpenAI strict-mode JSON Schema constraint fails.
    """
    if not isinstance(node, Mapping):
        raise ValueError(
            f"Tool '{tool_name}' strict schema node at '{path}' must be a mapping/object."
        )

    for unsupported in _STRICT_UNSUPPORTED_KEYWORDS:
        if unsupported in node:
            raise ValueError(
                f"Tool '{tool_name}' strict=True does not support JSON Schema keyword "
                f"'{unsupported}' at '{path}'."
            )

    if path == "parameters" and "anyOf" in node:
        raise ValueError(
            f"Tool '{tool_name}' strict=True does not support root-level 'anyOf' at 'parameters'."
        )

    node_type = node.get("type")
    is_object = (
        node_type == "object"
        or (isinstance(node_type, list) and "object" in node_type)
        or "properties" in node
    )

    if is_object:
        if node.get("additionalProperties") is not False:
            raise ValueError(
                f"Tool '{tool_name}' strict=True requires 'additionalProperties: false' at '{path}'."
            )

        props = node.get("properties")
        if not isinstance(props, Mapping):
            raise ValueError(
                f"Tool '{tool_name}' strict=True requires a 'properties' mapping at '{path}'."
            )

        required = node.get("required")
        if not isinstance(required, list) or not all(
            isinstance(item, str) and item.strip() for item in required
        ):
            raise ValueError(
                f"Tool '{tool_name}' strict=True requires a 'required' list at '{path}'."
            )

        prop_keys = set(props.keys())
        req_keys = set(required)
        missing = sorted(prop_keys - req_keys)
        if missing:
            raise ValueError(
                f"Tool '{tool_name}' strict=True requires all properties in 'required' "
                f"at '{path}'; missing {missing}."
            )
        unknown_req = sorted(req_keys - prop_keys)
        if unknown_req:
            raise ValueError(
                f"Tool '{tool_name}' 'required' at '{path}' references unknown properties: {unknown_req}."
            )

        for prop_name, prop_schema in props.items():
            _validate_strict_parameters(
                prop_schema,
                tool_name=tool_name,
                path=f"{path}.properties.{prop_name}",
            )

    if "items" in node:
        items = node["items"]
        if isinstance(items, Mapping):
            _validate_strict_parameters(items, tool_name=tool_name, path=f"{path}.items")
        elif isinstance(items, list):
            for idx, item_schema in enumerate(items):
                _validate_strict_parameters(
                    item_schema, tool_name=tool_name, path=f"{path}.items[{idx}]"
                )
        else:
            raise ValueError(
                f"Tool '{tool_name}' 'items' at '{path}' must be a schema object or list."
            )

    if "prefixItems" in node:
        prefix_items = node["prefixItems"]
        if not isinstance(prefix_items, list):
            raise ValueError(
                f"Tool '{tool_name}' 'prefixItems' at '{path}' must be a list."
            )
        for idx, item_schema in enumerate(prefix_items):
            _validate_strict_parameters(
                item_schema, tool_name=tool_name, path=f"{path}.prefixItems[{idx}]"
            )

    if "anyOf" in node:
        branches = node["anyOf"]
        if not isinstance(branches, list) or not branches:
            raise ValueError(
                f"Tool '{tool_name}' 'anyOf' at '{path}' must be a non-empty list of schemas."
            )
        for idx, branch in enumerate(branches):
            _validate_strict_parameters(
                branch, tool_name=tool_name, path=f"{path}.anyOf[{idx}]"
            )

    for defs_key in ("$defs", "definitions"):
        if defs_key in node:
            defs_map = node[defs_key]
            if not isinstance(defs_map, Mapping):
                raise ValueError(
                    f"Tool '{tool_name}' '{defs_key}' at '{path}' must be a mapping."
                )
            for def_name, def_schema in defs_map.items():
                _validate_strict_parameters(
                    def_schema, tool_name=tool_name, path=f"{path}.{defs_key}.{def_name}"
                )


def _validate_handler_path(handler_path: str) -> Tuple[str, str]:
    """Validate `"module.path:attr_name"` syntax and return `(module_path, attr_path)`.

    Why it exists:
        Checks YAML `handler` entrypoint syntax at load time so typos like missing
        `":"` or blank parts fail immediately without importing modules prematurely.

    What it does:
    1. Strips whitespace and verifies `":"` splits into two non-empty parts.
    2. Verifies neither `module_path` nor any `.`-separated segment in `attr_path`
       is empty.
    3. Returns `(module_path, attr_path)`.

    Used in:
        `Tool.__post_init__()` and `_resolve_dotted_handler()`.

    Args:
        handler_path: String entrypoint such as `"my_pkg.math_tools:add"`.

    Returns:
        2-tuple `(module_path, attr_path)`.

    Raises:
        ValueError: If `handler_path` does not follow `'module.path:callable_name'`.
    """
    cleaned = handler_path.strip()
    if ":" not in cleaned:
        raise ValueError(
            f"Invalid handler path {handler_path!r}; expected 'module.path:callable_name'."
        )
    module_path, attr_path = cleaned.split(":", 1)
    if not module_path or not attr_path or any(not part for part in attr_path.split(".")):
        raise ValueError(
            f"Invalid handler path {handler_path!r}; expected 'module.path:callable_name'."
        )
    return module_path, attr_path


def _resolve_dotted_handler(handler_path: str) -> Callable[..., Any]:
    """Import and return the callable referenced by `'module.path:callable_name'`.

    Why it exists:
        Resolves YAML-declared Python entrypoints lazily at execution time so
        tool schemas can be inspected or exported without importing handler modules
        until a tool is actually run.

    What it does:
    1. Splits and validates `handler_path` via `_validate_handler_path()`.
    2. Imports `module_path` using `importlib.import_module()`.
    3. Walks `.`-separated attributes in `attr_path` via `getattr()`.
    4. Verifies the resolved target is callable (`TypeError` otherwise) and returns it.

    Used in:
        `Tool.execute()` — resolves string `handler` paths before calling them.

    Args:
        handler_path: Dotted Python import path (`"module.path:callable_name"`).

    Returns:
        Imported Python callable ready to invoke.

    Raises:
        ValueError: If `handler_path` syntax is invalid.
        ImportError: If `module_path` cannot be imported.
        AttributeError: If `attr_path` is missing on the imported module.
        TypeError: If the resolved object is not callable.
    """
    module_path, attr_path = _validate_handler_path(handler_path)
    target: Any = importlib.import_module(module_path)
    for part in attr_path.split("."):
        target = getattr(target, part)
    if not callable(target):
        raise TypeError(f"Resolved handler '{handler_path}' is not callable.")
    return target


def _normalize_command(command: Any, *, tool_name: str) -> List[str]:
    """Validate and copy a list-style external command template.

    Why it exists:
        Requiring an argv list (`["python", "script.py", "{arg}"]`) instead of
        a raw shell string avoids shell-injection bugs when arguments from the
        LLM are substituted at runtime, and checks placeholder syntax upfront.

    What it does:
    1. Rejects strings, bytes, and non-sequences (`ValueError`/`TypeError`),
       plus empty lists.
    2. Checks every element is a `str` and that element `0` (the executable) is
       non-empty / non-whitespace.
    3. Parses `{param}` placeholders in every element via `string.Formatter().parse()`,
       rejecting positional `{}` blanks, nested attribute/index syntax (`.`, `[`, `]`),
       conversion flags (`!r`), or format specs.
    4. Returns a fresh `list[str]` copy.

    Used in:
        `Tool.__post_init__()` — validates and copies `self.command` on creation.

    Args:
        command: Sequence of CLI command template strings.
        tool_name: Tool name included in validation error messages.

    Returns:
        Validated list of command template strings.

    Raises:
        TypeError: If `command` is a raw string/bytes or not a sequence, or an
            element is not a `str`.
        ValueError: If `command` is empty, `command[0]` is blank, or any
            `{placeholder}` uses invalid/unsafe formatting syntax.
    """
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence):
        raise TypeError(
            f"Tool '{tool_name}' command must be a list of strings (e.g. ['git', 'status']), "
            f"got {type(command).__name__}."
        )
    parts = list(command)
    if not parts:
        raise ValueError(f"Tool '{tool_name}' command list cannot be empty.")

    formatter = string.Formatter()
    for idx, part in enumerate(parts):
        if not isinstance(part, str):
            raise TypeError(
                f"Tool '{tool_name}' command[{idx}] must be a string, got {type(part).__name__}."
            )
        if idx == 0 and not part.strip():
            raise ValueError(f"Tool '{tool_name}' executable command[0] cannot be empty.")
        try:
            parsed_tokens = list(formatter.parse(part))
        except ValueError as err:
            raise ValueError(
                f"Tool '{tool_name}' command[{idx}] has invalid placeholder syntax: {err}"
            ) from err
        for _, field_name, format_spec, conversion in parsed_tokens:
            if field_name is None:
                continue
            if not field_name.strip() or any(ch in field_name for ch in (".", "[", "]")):
                raise ValueError(
                    f"Tool '{tool_name}' command placeholder {{{field_name}}} must be a simple argument name."
                )
            if format_spec or conversion:
                raise ValueError(
                    f"Tool '{tool_name}' command placeholder {{{field_name}}} cannot use conversions or format specs."
                )
    return parts


def _render_command(command: Sequence[str], args: Mapping[str, Any]) -> List[str]:
    """Substitute `{param}` placeholders in an argv `command` list safely.

    Why it exists:
        Fills LLM-supplied argument values into individual OS argv elements
        without string-splitting or running a shell.

    What it does:
    1. Walks each template token in every `command` item via `string.Formatter().parse()`.
    2. Looks up each `{field_name}` in `args` (raising `ValueError` if missing).
    3. Concatenates literal text and `str(args[field_name])` per item and returns
       the rendered argv list.

    Used in:
        `_execute_command()` — renders the concrete argv list right before `subprocess.run()`.

    Args:
        command: Validated argv template list.
        args: Mapping of tool arguments supplied for this invocation.

    Returns:
        Rendered argv list ready for `subprocess.run(..., shell=False)`.

    Raises:
        ValueError: If a `{field_name}` placeholder is missing from `args`.
    """
    formatter = string.Formatter()
    rendered: List[str] = []
    for part in command:
        chunks: List[str] = []
        for literal_text, field_name, _, _ in formatter.parse(part):
            if literal_text:
                chunks.append(literal_text)
            if field_name is not None:
                if field_name not in args:
                    raise ValueError(
                        f"Missing required argument '{field_name}' for command template."
                    )
                chunks.append(str(args[field_name]))
        rendered.append("".join(chunks))
    return rendered


def _truncate_output(text: str, *, limit: int) -> str:
    """Cap tool output length to protect the LLM's context token budget.

    Why it exists:
        A verbose CLI command or large file read can easily exceed
        `model.input_token_max_size` on the next LLM turn and crash the whole
        loop. Truncating past `limit` keeps output safe while telling the LLM
        how many characters were omitted.

    What it does:
    1. Returns `text` unchanged when `len(text) <= limit`.
    2. Otherwise slices `text[:limit]` and appends `\\n...[truncated N chars]`.

    Used in:
        `_execute_command()` and `Tool.execute()`.

    Args:
        text: Output string returned by a command or handler.
        limit: Maximum number of characters to retain before the notice.

    Returns:
        Original string or truncated string ending with a truncation marker.
    """
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n...[truncated {omitted} chars]"


def _execute_command(
    command: Sequence[str],
    args: Mapping[str, Any],
    *,
    timeout: Optional[float] = None,
    max_output_chars: Optional[int] = None,
    working_dir: Optional[str] = None,
) -> str:
    """Render placeholders and run an external command safely without a shell.

    Why it exists:
        Lets CLI tools and external scripts declared in YAML run lazily with
        `shell=False`, `stdin=DEVNULL` (no interactive hangs), enforced timeout,
        optional `working_dir`, bounded output size, and clear `RuntimeError`
        messages on timeouts or non-zero exit codes so `AgentRuntime` can feed
        failures back to the LLM.

    What it does:
    1. Resolves `effective_timeout` (defaults to `DEFAULT_COMMAND_TIMEOUT`) and
       `effective_limit` (defaults to `DEFAULT_MAX_OUTPUT_CHARS`).
    2. If `working_dir` is provided, verifies it is an existing directory
       (`FileNotFoundError` otherwise).
    3. Renders `argv` from `command` and `args` via `_render_command()`.
    4. Runs `subprocess.run(argv, cwd=working_dir, stdin=subprocess.DEVNULL, capture_output=True, text=True, shell=False, timeout=effective_timeout, check=False)`.
    5. Catches `subprocess.TimeoutExpired` into `RuntimeError`.
    6. If `returncode != 0`, raises `RuntimeError` including exit code and
       truncated stderr/stdout detail.
    7. Returns stdout (or stderr fallback), capped via `_truncate_output()`.

    Used in:
        `Tool.execute()` — runs when `self.command` is configured on a `Tool`.

    Args:
        command: Validated argv template list from `Tool.command`.
        args: Argument mapping supplied for this tool invocation.
        timeout: Optional timeout in seconds (uses `DEFAULT_COMMAND_TIMEOUT` when `None`).
        max_output_chars: Optional output cap (uses `DEFAULT_MAX_OUTPUT_CHARS` when `None`).
        working_dir: Optional working directory path (`cwd`) for the process.

    Returns:
        Captured stdout (or stderr fallback) string truncated to `max_output_chars`.

    Raises:
        ValueError: If a command placeholder argument is missing.
        FileNotFoundError: If `working_dir` or executable does not exist.
        OSError: If the subprocess cannot be launched.
        RuntimeError: If the command times out or exits with a non-zero exit code.
    """
    effective_timeout = float(timeout) if timeout is not None else DEFAULT_COMMAND_TIMEOUT
    effective_limit = (
        max_output_chars if max_output_chars is not None else DEFAULT_MAX_OUTPUT_CHARS
    )

    if working_dir is not None and not Path(working_dir).is_dir():
        raise FileNotFoundError(f"Working directory does not exist: '{working_dir}'.")

    argv = _render_command(command, args)
    try:
        completed = subprocess.run(
            argv,
            cwd=working_dir,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            shell=False,
            timeout=effective_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise RuntimeError(f"Command timed out after {effective_timeout:g}s") from err

    if completed.returncode != 0:
        raw_detail = (completed.stderr or completed.stdout or "").strip()
        detail = _truncate_output(raw_detail, limit=effective_limit) if raw_detail else ""
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"Command exited with code {completed.returncode}{suffix}")

    output = completed.stdout if completed.stdout else completed.stderr
    return _truncate_output(output, limit=effective_limit)
